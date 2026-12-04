#!/usr/bin/env python3
"""Paired T=1 vs T=2 vs T=3 (+ LoopSpec / LoopCD / Adaptive Halting) evaluation harness.

Runs identical held-out verified coding problems across Stock ``T = 1`` and Looped
``T = 2 / 3`` (+ optional ``LoopSpec``, velocity-adaptive ``LoopCD-Hidden``, and
post-hoc ``HaltingHead``) with the exact same weights, measuring:
  - Unit-test pass rate (%) and exact paired ``+wins / -losses / net_gain`` vs ``T = 1``
  - Mean generated token count & token reduction delta (%) vs ``T = 1``
  - LoopSpec acceptance rate / tokens-per-verify and Adaptive Halting T=1 exit rate / avg passes
  - Per-item live progress logging and wall-clock seconds
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from looped_gigachat4.config import GIGACHAT4_DEFAULT_MODEL_BF16, GigaChat4LoopConfig
from looped_gigachat4.data import build_verified_coding_split
from looped_gigachat4.mini_gigachat4 import MiniGigaChat4Config, MiniGigaChat4ForCausalLM
from looped_gigachat4.model import LoopedGigaChat4, load_gigachat4_base
from looped_gigachat4.modules import HaltingHead
from scripts.train_stage2_rlvr import grade_python_completion


def _load_eval_items(
    *,
    eval_pool: Optional[str],
    pool_offset: int,
    n_items: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Load held-out coding evaluation items from ``eval_pool`` JSONL (if provided) or synthetic fallback."""
    if eval_pool:
        pool_p = Path(eval_pool)
        if pool_p.exists():
            rows: List[Dict[str, Any]] = []
            with pool_p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    test_code = obj.get("test_code") or obj.get("tests") or ""
                    if obj.get("prompt") and test_code:
                        row = dict(obj)
                        row["tests"] = str(test_code)
                        rows.append(row)
            start = max(0, int(pool_offset))
            if start >= len(rows):
                start = 0
            selected = rows[start : start + n_items]
            if selected:
                print(
                    f"[eval] Loaded {len(selected)} held-out problems from {pool_p} "
                    f"(offset={start}, pool_total={len(rows)})",
                    flush=True,
                )
                return selected
            print(
                f"[eval][warn] --eval-pool {pool_p} had 0 valid prompt+test rows; falling back to synthetic split.",
                flush=True,
            )
        else:
            print(f"[eval][warn] --eval-pool not found ({pool_p}); falling back to synthetic split.", flush=True)
    return build_verified_coding_split(n=n_items, seed=seed)


def _compute_paired_vs_baseline(
    cur_items: List[Dict[str, Any]],
    base_items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    wins = 0
    losses = 0
    both_pass = 0
    both_fail = 0
    base_toks = 0
    cur_toks = 0
    for c, b in zip(cur_items, base_items):
        cp = bool(c["passed"])
        bp = bool(b["passed"])
        if cp and not bp:
            wins += 1
        elif bp and not cp:
            losses += 1
        elif cp and bp:
            both_pass += 1
        else:
            both_fail += 1
        cur_toks += int(c["tokens"])
        base_toks += int(b["tokens"])
    tok_delta_pct = round(100.0 * (cur_toks - base_toks) / max(1, base_toks), 2)
    return {
        "paired_wins": wins,
        "paired_losses": losses,
        "paired_net_gain": wins - losses,
        "paired_both_pass": both_pass,
        "paired_both_fail": both_fail,
        "tok_delta_pct_vs_T1": tok_delta_pct,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=GIGACHAT4_DEFAULT_MODEL_BF16)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "auto"])
    ap.add_argument("--load-in-4bit", action="store_true", help="Load BF16 base in 4-bit NF4 via bitsandbytes")
    ap.add_argument("--compile-gated-norm", action="store_true", help="Fuse GigaChat4GatedNorm layers via torch.compile")
    ap.add_argument("--adapter", default=None, help="Path to ckpt_final.safetensors")
    ap.add_argument("--passes", default="1,2,3", help="Comma-separated pass counts to compare")
    ap.add_argument("--loop-cd-omega", type=float, default=0.15, help="LoopCD weight applied when T >= 3")
    ap.add_argument(
        "--loop-cd-adaptive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable velocity-adaptive LoopCD-Hidden (default: inherit from adapter loop_config)",
    )
    ap.add_argument("--loopspec", action="store_true", help="Use Self-Speculative LoopSpec (T=1 draft -> T verify)")
    ap.add_argument("--draft-k", type=int, default=4, help="Draft block length K for LoopSpec")
    ap.add_argument("--adaptive-halt", action="store_true", help="Run all T>=2 passes with Priority-5 Adaptive Halting")
    ap.add_argument(
        "--also-adaptive-halt",
        action="store_true",
        help="After evaluating --passes, also run Adaptive Halting on max(passes) in the SAME process (1 model load, 1 T=1 pass!)",
    )
    ap.add_argument(
        "--halting-head",
        default=None,
        help="Path to post-hoc trained halting_head.safetensors (optional; falls back to Router-Entropy gate)",
    )
    ap.add_argument("--halt-threshold", type=float, default=0.70, help="HaltingHead probability threshold for T=1 early exit")
    ap.add_argument("--router-entropy-threshold", type=float, default=0.45, help="Training-free MoE router entropy ceiling for T=1 early exit")
    ap.add_argument("--eval-pool", default=None, help="Optional held-out RLVR JSONL pool (e.g. data/stage1_v3/rlvr_pool.jsonl)")
    ap.add_argument("--pool-offset", type=int, default=64, help="Start index into --eval-pool (skips Stage-2 RLVR training tasks)")
    ap.add_argument("--n-items", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--reasoning", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=999_001)
    ap.add_argument("--out", default="runs/eval/scoreboard.json")
    ap.add_argument("--mini-smoke", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pass_list = [int(x.strip()) for x in args.passes.split(",") if x.strip()]

    if args.mini_smoke:
        torch.manual_seed(args.seed)
        mcfg = MiniGigaChat4Config(
            vocab_size=256,
            hidden_size=48,
            intermediate_size=96,
            moe_intermediate_size=24,
            num_hidden_layers=12,
            num_attention_heads=4,
            num_key_value_heads=4,
            n_routed_experts=6,
            kv_lora_rank=12,
            q_lora_rank=24,
            qk_rope_head_dim=8,
            qk_nope_head_dim=8,
            v_head_dim=8,
            qk_head_dim=16,
            full_attention_layers=[3, 7, 11],
            index_topk=8,
        )
        if args.adapter and Path(args.adapter).with_suffix(".json").exists():
            meta = json.loads(Path(args.adapter).with_suffix(".json").read_text(encoding="utf-8"))
            lcfg = GigaChat4LoopConfig.from_dict(meta["loop_config"])
        else:
            lcfg = GigaChat4LoopConfig(
                core_start=4, core_end=8, num_passes=3, mixer_rank=16, entry_rank=16,
                lora_rank=4, router_lora_rank=4, coda_lora_rank=4, coda_lora_layers=4,
                dflash_tap_layers=(1, 4, 7, 10), think_start_id=250, think_end_id=251,
            )
        eff_cd_adapt = lcfg.loop_cd_adaptive if args.loop_cd_adaptive is None else bool(args.loop_cd_adaptive)
        lcfg.loop_cd_adaptive = eff_cd_adapt
        base = MiniGigaChat4ForCausalLM(mcfg)
        model = LoopedGigaChat4(base, lcfg)
        if args.adapter:
            model.load_adapters(args.adapter, strict=False)
        model.eval()
        h_head = None
        if args.halting_head and Path(args.halting_head).exists():
            h_head = HaltingHead.load_checkpoint(args.halting_head)
        inp = torch.tensor([[1, 12, 250, 44, 55, 66]], dtype=torch.long)
        summary: Dict[str, Any] = {}
        for T in pass_list:
            omega = args.loop_cd_omega if T >= 3 else 0.0
            t0 = time.time()
            if args.adaptive_halt and T >= 2:
                gen, fin, ad_stats = model.generate_tokens_adaptive(
                    inp,
                    max_new_tokens=8,
                    max_passes=T,
                    temperature=0.0,
                    loop_cd_omega=omega,
                    loop_cd_adaptive=eff_cd_adapt,
                    halting_head=h_head,
                    halt_threshold=args.halt_threshold,
                    router_entropy_threshold=args.router_entropy_threshold,
                )
                summary[f"T={T}_adaptive"] = {
                    "new_tokens": int(gen.shape[1] - inp.shape[1]),
                    "finish": fin,
                    "sec": round(time.time() - t0, 3),
                    **ad_stats,
                }
            elif args.loopspec and T >= 2:
                gen, fin, ls_stats = model.generate_tokens_loopspec(
                    inp,
                    max_new_tokens=8,
                    num_passes=T,
                    draft_passes=1,
                    draft_k=args.draft_k,
                    temperature=0.0,
                    loop_cd_omega=omega,
                    loop_cd_adaptive=eff_cd_adapt,
                )
                summary[f"T={T}_loopspec"] = {
                    "new_tokens": int(gen.shape[1] - inp.shape[1]),
                    "finish": fin,
                    "sec": round(time.time() - t0, 3),
                    **ls_stats,
                }
            else:
                gen, fin = model.generate_tokens(
                    inp,
                    max_new_tokens=8,
                    num_passes=T,
                    temperature=0.0,
                    loop_cd_omega=omega,
                    loop_cd_adaptive=eff_cd_adapt,
                )
                summary[f"T={T}"] = {"new_tokens": int(gen.shape[1] - inp.shape[1]), "finish": fin, "sec": round(time.time() - t0, 3)}
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[eval-smoke] PASSED: {json.dumps(summary)}", flush=True)
        return

    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.adapter and Path(args.adapter).with_suffix(".json").exists():
        meta = json.loads(Path(args.adapter).with_suffix(".json").read_text(encoding="utf-8"))
        cfg = GigaChat4LoopConfig.from_dict(meta["loop_config"])
    else:
        cfg = GigaChat4LoopConfig()

    eff_cd_adapt = cfg.loop_cd_adaptive if args.loop_cd_adaptive is None else bool(args.loop_cd_adaptive)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    base = load_gigachat4_base(
        args.model,
        dtype=args.dtype,
        attn_implementation="sdpa",
        device=device,
        load_in_4bit=args.load_in_4bit,
        compile_gated_norm=args.compile_gated_norm,
        core_start=cfg.core_start,
        core_end=cfg.core_end,
        vram_headroom_gb=5.5,
    )

    model = LoopedGigaChat4(base, cfg)
    if args.adapter:
        model.load_adapters(args.adapter, strict=False)
    model.eval()

    h_head: Optional[HaltingHead] = None
    if args.halting_head:
        hh_p = Path(args.halting_head)
        if hh_p.exists():
            h_head = HaltingHead.load_checkpoint(hh_p, device=device)
            print(f"[eval] Loaded HaltingHead -> {hh_p}", flush=True)
        else:
            print(
                f"[eval][warn] --halting-head not found ({hh_p}); "
                f"adaptive halting will use training-free router_entropy_threshold={args.router_entropy_threshold}.",
                flush=True,
            )

    eos_ids = set(LoopedGigaChat4._resolve_eos_ids(None, model.config))
    if getattr(tok, "eos_token_id", None) is not None:
        eos_ids.add(int(tok.eos_token_id))
    if hasattr(tok, "get_added_vocab"):
        added = tok.get_added_vocab()
        for stop_str in ("<|message_sep|>\n\n", "<|message_sep|>", "<|eot_id|>", "<|im_end|>"):
            if stop_str in added:
                eos_ids.add(int(added[stop_str]))
    eos_list = sorted(eos_ids)
    print(f"[eval] Resolved stop_ids={eos_list} | loop_cd_adaptive={eff_cd_adapt}", flush=True)

    items = _load_eval_items(
        eval_pool=args.eval_pool,
        pool_offset=args.pool_offset,
        n_items=args.n_items,
        seed=args.seed,
    )

    # Build ordered list of (T, mode) configurations so 1 model load can run both LoopSpec & HaltingHead!
    configs: List[tuple[int, str]] = []
    for T in pass_list:
        if args.adaptive_halt and T >= 2:
            configs.append((T, "adaptive"))
        elif args.loopspec and T >= 2:
            configs.append((T, "loopspec"))
        else:
            configs.append((T, "standard"))
    if args.also_adaptive_halt and not args.adaptive_halt:
        max_t = max(pass_list)
        if max_t >= 2:
            configs.append((max_t, "adaptive"))

    results: Dict[str, Any] = {}
    t1_per_item: Optional[List[Dict[str, Any]]] = None

    for T, mode in configs:
        omega = args.loop_cd_omega if T >= 3 else 0.0
        use_ad = mode == "adaptive"
        use_ls = mode == "loopspec"
        tag = f"T{T}_cd{omega:.2f}" if omega > 0 else f"T{T}"
        if eff_cd_adapt and omega > 0:
            tag += "_adapt"
        if use_ad:
            tag += "_halting" if h_head is not None else "_rent_halt"
        elif use_ls:
            tag += f"_loopspecK{args.draft_k}"

        passed_n = 0
        total_toks = 0
        caps = 0
        ls_drafted = 0
        ls_accepted = 0
        ls_verifies = 0
        ad_t1_exits = 0
        ad_deep_exits = 0
        t_start = time.time()
        per_item: List[Dict[str, Any]] = []

        for idx, prob in enumerate(items):
            t_item = time.time()
            pids = tok.apply_chat_template(
                [{"role": "user", "content": prob["prompt"]}],
                add_generation_prompt=True,
                tokenize=True,
                reasoning=args.reasoning,
            )
            if hasattr(pids, "input_ids"):
                pids = pids["input_ids"]
            elif isinstance(pids, dict) and "input_ids" in pids:
                pids = pids["input_ids"]
            inp = torch.tensor([list(pids)], dtype=torch.long, device=device)

            if use_ad:
                out_ids, finish, ad_st = model.generate_tokens_adaptive(
                    inp,
                    max_new_tokens=args.max_new_tokens,
                    max_passes=T,
                    temperature=0.0,
                    eos_token_id=eos_list,
                    loop_cd_omega=omega,
                    loop_cd_adaptive=eff_cd_adapt,
                    halting_head=h_head,
                    halt_threshold=args.halt_threshold,
                    router_entropy_threshold=args.router_entropy_threshold,
                )
                ad_t1_exits += ad_st["t1_exits"]
                ad_deep_exits += ad_st["deep_exits"]
            elif use_ls:
                out_ids, finish, ls_st = model.generate_tokens_loopspec(
                    inp,
                    max_new_tokens=args.max_new_tokens,
                    num_passes=T,
                    draft_passes=1,
                    draft_k=args.draft_k,
                    temperature=0.0,
                    eos_token_id=eos_list,
                    loop_cd_omega=omega,
                    loop_cd_adaptive=eff_cd_adapt,
                )
                ls_drafted += ls_st["drafted"]
                ls_accepted += ls_st["accepted"]
                ls_verifies += ls_st["verify_calls"]
            else:
                out_ids, finish = model.generate_tokens(
                    inp,
                    max_new_tokens=args.max_new_tokens,
                    num_passes=T,
                    temperature=0.0,
                    eos_token_id=eos_list,
                    loop_cd_omega=omega,
                    loop_cd_adaptive=eff_cd_adapt,
                )

            gen_ids = out_ids[0, inp.shape[1] :].tolist()
            text = tok.decode(gen_ids, skip_special_tokens=False)
            ok, reason, think_c = grade_python_completion(
                text,
                str(prob.get("tests") or prob.get("test_code") or ""),
                require_think=args.reasoning,
                harness=str(prob.get("harness", "bugfix")),
                prefix_code=str(prob.get("prefix_code", "")),
                entry_point=str(prob.get("entry_point", "")),
            )
            passed_n += int(ok)
            total_toks += len(gen_ids)
            caps += int(finish != "stop")
            rec = {
                "idx": idx,
                "harness": str(prob.get("harness", "bugfix")),
                "passed": ok,
                "reason": reason,
                "tokens": len(gen_ids),
                "finish": finish,
                "think_chars": think_c,
                "sec": round(time.time() - t_item, 1),
            }
            per_item.append(rec)
            print(
                f"  [eval {tag}] item {idx + 1:2d}/{len(items)} passed={int(ok)} "
                f"reason={reason} toks={len(gen_ids)} fin={finish} ({rec['sec']:.1f}s) | "
                f"running={passed_n}/{idx + 1}",
                flush=True,
            )

        wall = time.time() - t_start
        res_entry: Dict[str, Any] = {
            "pass_rate": round(100.0 * passed_n / max(1, len(items)), 2),
            "passed": passed_n,
            "total": len(items),
            "mean_tokens": round(total_toks / max(1, len(items)), 1),
            "caps": caps,
            "wall_sec": round(wall, 1),
        }
        if T == 1 and t1_per_item is None:
            t1_per_item = per_item
        elif t1_per_item is not None:
            res_entry.update(_compute_paired_vs_baseline(per_item, t1_per_item))
        if use_ad:
            tot_ex = max(1, ad_t1_exits + ad_deep_exits)
            res_entry["adaptive_t1_exit_rate"] = round(ad_t1_exits / float(tot_ex), 4)
            res_entry["adaptive_avg_passes"] = round((ad_t1_exits + T * ad_deep_exits) / float(tot_ex), 3)
        elif use_ls:
            res_entry["loopspec_accept_rate"] = round(ls_accepted / max(1, ls_drafted), 4)
            res_entry["loopspec_tokens_per_verify"] = round(total_toks / max(1, ls_verifies), 3)

        results[tag] = res_entry
        (out_path.parent / f"{out_path.stem}_items_{tag}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in per_item) + "\n", encoding="utf-8"
        )
        print(f"[eval {tag}] SUMMARY -> {results[tag]}", flush=True)

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[eval] Saved scoreboard -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
