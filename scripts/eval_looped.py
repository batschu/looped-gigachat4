#!/usr/bin/env python3
"""Paired T=1 vs T=2 vs T=3 (+ LoopCD) evaluation harness for LoopedGigaChat4.

Runs identical held-out verified coding & execution-tracing prompts across
Stock ``T = 1`` and Looped ``T = 2 / 3`` with the exact same weights, measuring:
  - Unit-test pass rate (%) and paired +wins / -losses
  - Mean generated token count & token reduction delta (%)
  - Wall-clock seconds
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=GIGACHAT4_DEFAULT_MODEL_BF16)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "auto"])
    ap.add_argument("--load-in-4bit", action="store_true", help="Load BF16 base in 4-bit NF4 via bitsandbytes")
    ap.add_argument("--compile-gated-norm", action="store_true", help="Fuse GigaChat4GatedNorm layers via torch.compile")
    ap.add_argument("--adapter", default=None, help="Path to ckpt_final.safetensors")
    ap.add_argument("--passes", default="1,2,3", help="Comma-separated pass counts to compare")
    ap.add_argument("--loop-cd-omega", type=float, default=0.15, help="LoopCD weight applied when T >= 3")
    ap.add_argument("--loop-cd-adaptive", action="store_true", help="Enable velocity-adaptive LoopCD-Hidden (v2)")
    ap.add_argument("--loopspec", action="store_true", help="Use Self-Speculative LoopSpec (T=1 draft -> T verify)")
    ap.add_argument("--draft-k", type=int, default=4, help="Draft block length K for LoopSpec")
    ap.add_argument("--adaptive-halt", action="store_true", help="Use Priority-5 adaptive halting with Lazy-Batch Catch-Up")
    ap.add_argument("--halting-head", default=None, help="Path to post-hoc trained halting_head.safetensors (optional; else Router-Entropy gate)")
    ap.add_argument("--halt-threshold", type=float, default=0.70, help="HaltingHead probability threshold for T=1 early exit")
    ap.add_argument("--router-entropy-threshold", type=float, default=0.45, help="Training-free MoE router entropy ceiling for T=1 early exit")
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
            lcfg.loop_cd_adaptive = args.loop_cd_adaptive or lcfg.loop_cd_adaptive
        else:
            lcfg = GigaChat4LoopConfig(
                core_start=4, core_end=8, num_passes=3, mixer_rank=16, entry_rank=16,
                lora_rank=4, router_lora_rank=4, coda_lora_rank=4, coda_lora_layers=4,
                dflash_tap_layers=(1, 4, 7, 10), think_start_id=250, think_end_id=251,
                loop_cd_adaptive=args.loop_cd_adaptive,
            )
        base = MiniGigaChat4ForCausalLM(mcfg)
        model = LoopedGigaChat4(base, lcfg)
        if args.adapter:
            model.load_adapters(args.adapter, strict=False)
        model.eval()
        h_head = HaltingHead.load_checkpoint(args.halting_head) if args.halting_head else None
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
                    loop_cd_adaptive=args.loop_cd_adaptive,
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
                    loop_cd_adaptive=args.loop_cd_adaptive,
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
                    loop_cd_adaptive=args.loop_cd_adaptive,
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
    )

    model = LoopedGigaChat4(base, cfg)
    if args.adapter:
        model.load_adapters(args.adapter, strict=False)
    model.eval()
    h_head = HaltingHead.load_checkpoint(args.halting_head, device=device) if args.halting_head else None

    eos_ids = set(LoopedGigaChat4._resolve_eos_ids(None, model.config))
    if getattr(tok, "eos_token_id", None) is not None:
        eos_ids.add(int(tok.eos_token_id))
    if hasattr(tok, "get_added_vocab"):
        added = tok.get_added_vocab()
        for stop_str in ("<|message_sep|>\n\n", "<|message_sep|>", "<|eot_id|>", "<|im_end|>"):
            if stop_str in added:
                eos_ids.add(int(added[stop_str]))
    eos_list = sorted(eos_ids)
    print(f"[eval] Resolved stop_ids={eos_list}", flush=True)

    items = build_verified_coding_split(n=args.n_items, seed=args.seed)
    results: Dict[str, Any] = {}

    for T in pass_list:
        omega = args.loop_cd_omega if T >= 3 else 0.0
        use_ad = bool(args.adaptive_halt and T >= 2)
        use_ls = bool((not use_ad) and args.loopspec and T >= 2)
        tag = f"T{T}_cd{omega:.2f}" if omega > 0 else f"T{T}"
        if args.loop_cd_adaptive and omega > 0:
            tag += "_adapt"
        if use_ad:
            tag += "_halting"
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
                    loop_cd_adaptive=args.loop_cd_adaptive,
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
                    loop_cd_adaptive=args.loop_cd_adaptive,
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
                    loop_cd_adaptive=args.loop_cd_adaptive,
                )
            gen_ids = out_ids[0, inp.shape[1] :].tolist()
            text = tok.decode(gen_ids, skip_special_tokens=False)
            ok, reason, think_c = grade_python_completion(text, prob["tests"], require_think=args.reasoning)
            passed_n += int(ok)
            total_toks += len(gen_ids)
            caps += int(finish != "stop")
            per_item.append({"idx": idx, "passed": ok, "reason": reason, "tokens": len(gen_ids), "finish": finish, "think_chars": think_c})

        wall = time.time() - t_start
        res_entry: Dict[str, Any] = {
            "pass_rate": round(100.0 * passed_n / max(1, len(items)), 2),
            "passed": passed_n,
            "total": len(items),
            "mean_tokens": round(total_toks / max(1, len(items)), 1),
            "caps": caps,
            "wall_sec": round(wall, 1),
        }
        if use_ad:
            tot_ex = max(1, ad_t1_exits + ad_deep_exits)
            res_entry["adaptive_t1_exit_rate"] = round(ad_t1_exits / float(tot_ex), 4)
            res_entry["adaptive_avg_passes"] = round((ad_t1_exits + T * ad_deep_exits) / float(tot_ex), 3)
        elif use_ls:
            res_entry["loopspec_accept_rate"] = round(ls_accepted / max(1, ls_drafted), 4)
            res_entry["loopspec_tokens_per_verify"] = round(total_toks / max(1, ls_verifies), 3)
        results[tag] = res_entry
        (out_path.parent / f"items_{tag}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in per_item) + "\n", encoding="utf-8"
        )
        print(f"[eval {tag}] {results[tag]}", flush=True)

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[eval] Saved scoreboard -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
