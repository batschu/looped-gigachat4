#!/usr/bin/env python3
"""Stage 2 On-Policy GSPO RLVR trainer for LoopedGigaChat4.

Faithfully replicates ``jasontitus/loopedqwen``'s ``scripts/train_v3_rlvr.py`` &
``alesha-pro/Looped-Qwen3.8-Flash-Next``'s Stage 2 RLVR pipeline:
  * Phase 1 (``--phase rollout``):
      - Generates verified Python coding/bugfix rollouts at ``T = 1`` (baseline) plus
        ``G`` sampled rollouts at ``T = 2`` and ``T = 3`` (either via native PyTorch
        ``LoopedGigaChat4.generate_tokens`` or an OpenAI-compatible SGLang endpoint).
      - Grades every completion in an isolated Python subprocess with timeout.
      - Computes leave-one-out RLOO / GSPO advantages with:
          +1.00 unit-test pass reward
          +0.30 depth-contrastive bonus (T=2/3 passes where T=1 failed!)
          +0.08 clean-stop bonus (finish == "stop" when passed)
          -0.25 premature-``<think>`` compression penalty (<350 chars & failed)
  * Phase 2 (``--phase update``):
      - Warm-starts ``LoopedGigaChat4`` from Stage 1B ``ckpt_final`` / ``ckpt_600``.
      - Pre-computes exact Stage 1B sequence reference NLL ``old_ce`` (no_grad).
      - Optimizes Qwen's clipped GSPO surrogate jointly with ``T = 1`` top-K sparse KL
        anchoring (``--lam-kl 0.20``), ``</think>`` stop-guard (``--lam-stop 0.50``),
        DFlash2 tap alignment (``--lam-dflash 0.02``), and 20% retention steps.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from looped_gigachat4.config import (
    GIGACHAT4_DEFAULT_MODEL_BF16,
    GIGACHAT4_DFLASH2_TAP_LAYERS,
    GIGACHAT4_THINK_END_ID,
    GIGACHAT4_THINK_START_ID,
    GigaChat4LoopConfig,
)
from looped_gigachat4.data import (
    DIRECT_RETENTION_ITEMS,
    build_verified_coding_split,
    encode_retention,
    encode_supervised,
)
from looped_gigachat4.losses import (
    chunked_sparse_kl_loss,
    dflash_tap_alignment_loss,
    extract_topk_teacher_chunked,
    gspo_surrogate_loss,
    lr_at,
)
from looped_gigachat4.mini_gigachat4 import MiniGigaChat4Config, MiniGigaChat4ForCausalLM
from looped_gigachat4.model import LoopedGigaChat4, load_gigachat4_base

PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    blocks = [b.strip() for b in PYTHON_BLOCK_RE.findall(text) if b.strip()]
    if blocks:
        # Prefer the last fenced block defining a function/class so trailing example usage
        # blocks (e.g. ```python\nprint(solve(3))\n```) do not shadow the actual solution.
        def_blocks = [b for b in blocks if re.search(r"^\s*(?:async\s+def|def|class)\s+\w+", b, re.MULTILINE)]
        return def_blocks[-1] if def_blocks else blocks[-1]
    return text.strip()


def grade_python_completion(
    raw_text: str,
    tests: str,
    require_think: bool = True,
    timeout_s: float = 4.0,
    harness: str = "bugfix",
    prefix_code: str = "",
    entry_point: str = "",
) -> Tuple[bool, str, int]:
    """Grade one completion in an isolated Python subprocess.

    Supports all three Stage-2 RLVR problem harnesses:
      - ``bugfix``:   code + assert tests in one script
      - ``kodcode``:  writes ``solution.py`` + ``test_solution.py`` and executes all ``test_*()``
      - ``leetcode``: executes ``prefix_code + code + tests + check(entry_point)``
    """
    think_chars = 0
    if "</think>" in raw_text:
        head, _, body = raw_text.rpartition("</think>")
        think_chars = len(head.replace("<think>", "").strip())
    elif require_think:
        return False, "unclosed_think", 0
    else:
        body = raw_text

    # Strip GigaChat4 chatml v5 turn terminators so fenceless Python answers parse cleanly
    for sep_tok in ("<|message_sep|>\n\n", "<|message_sep|>", "</s>"):
        body = body.replace(sep_tok, "")

    code = extract_python_code(body)
    if not code or len(code) < 12:
        return False, "empty_code", think_chars

    with tempfile.TemporaryDirectory(prefix="gc4_rlvr_") as td:
        td_p = Path(td)
        if harness == "kodcode":
            (td_p / "solution.py").write_text(f"{code}\n", encoding="utf-8")
            (td_p / "test_solution.py").write_text(f"{tests}\n", encoding="utf-8")
            runner = (
                "import inspect, sys\n"
                "sys.path.insert(0, '.')\n"
                "import test_solution as _ts\n"
                "_fns = [v for k, v in vars(_ts).items() if k.startswith('test_') and callable(v)]\n"
                "assert _fns, 'no test_* functions found'\n"
                "_needs_pytest = any(len(inspect.signature(fn).parameters) > 0 for fn in _fns)\n"
                "if _needs_pytest:\n"
                "    import pytest\n"
                "    rc = pytest.main(['-q', 'test_solution.py'])\n"
                "    sys.exit(int(rc))\n"
                "for _fn in _fns:\n"
                "    _fn()\n"
            )
            p = td_p / "run_kodcode.py"
            p.write_text(runner, encoding="utf-8")
        elif harness == "leetcode":
            script = f"{prefix_code}\n\n{code}\n\n{tests}\n\ncheck({entry_point})\n"
            p = td_p / "run_leetcode.py"
            p.write_text(script, encoding="utf-8")
        else:
            script = f"{code}\n\n{tests}\n"
            p = td_p / "verify.py"
            p.write_text(script, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(p)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            return (proc.returncode == 0), ("ok" if proc.returncode == 0 else "assert_fail"), think_chars
        except subprocess.TimeoutExpired:
            return False, "timeout", think_chars
        except Exception as exc:
            return False, str(exc)[:80], think_chars


def compute_rloo_advantages(
    rollouts: List[Dict[str, Any]],
    t1_passed: bool,
    *,
    t1_pass_rate: Optional[float] = None,
    t1_think_chars: int = 0,
    cot_compression_weight: float = 0.0,
    cot_min_chars: int = 200,
) -> List[Dict[str, Any]]:
    """Compute RLOO advantages with smooth depth-contrastive bonus & Priority-5B CoT compression reward.

    Reward terms per rollout ``r``:
      - ``+1.00`` unit-test pass
      - ``+0.30 * (1 - t1_pass_rate)`` depth-contrastive bonus when ``T >= 2`` solves what ``T = 1`` fails
      - ``+0.08`` clean stop bonus
      - ``+cot_compression_weight * min(1.0, 2 * saved_frac)`` when ``r`` passes with shorter
        ``<think>`` than ``T = 1`` (while staying above ``cot_min_chars`` to prevent collapse!)
      - ``-0.25`` premature-``<think>`` collapse penalty (<350 chars & failed)
    """
    eff_t1_rate = (1.0 if t1_passed else 0.0) if t1_pass_rate is None else max(0.0, min(1.0, float(t1_pass_rate)))
    rewards: List[float] = []
    for r in rollouts:
        rew = 1.0 if r["passed"] else 0.0
        if r["passed"] and eff_t1_rate < 1.0:
            rew += 0.30 * (1.0 - eff_t1_rate)
        if r["passed"] and r.get("finish_reason") == "stop":
            rew += 0.08
        tc = int(r.get("think_chars", 0))
        if (
            r["passed"]
            and float(cot_compression_weight) > 0.0
            and int(t1_think_chars) > int(cot_min_chars)
            and int(cot_min_chars) <= tc < int(t1_think_chars)
        ):
            saved_frac = min(0.5, float(t1_think_chars - tc) / float(t1_think_chars))
            rew += float(cot_compression_weight) * (2.0 * saved_frac)
        if (not r["passed"]) and tc < 350 and r.get("require_think", True):
            rew -= 0.25
        r["reward"] = round(rew, 4)
        rewards.append(rew)

    n = len(rewards)
    if n <= 1:
        for r in rollouts:
            r["advantage"] = 0.0
        return rollouts

    total = sum(rewards)
    for i, r in enumerate(rollouts):
        loo_mean = (total - rewards[i]) / float(n - 1)
        r["advantage"] = round(rewards[i] - loo_mean, 5)
    return rollouts


def is_in_loop_leverage_frontier(
    t1_pass_rate: float,
    *,
    min_pass: float = 0.0,
    max_pass: float = 0.75,
) -> bool:
    """Return True iff ``T = 1`` pass rate lies inside the Loop-Leverage Frontier."""
    r = float(t1_pass_rate)
    return float(min_pass) <= r <= float(max_pass)


def _mirror(src: Path, backup_dir: Optional[Path]) -> None:
    if backup_dir is None or not src.exists():
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    tmp = backup_dir / f".{src.name}.tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, backup_dir / src.name)


def run_mini_smoke(out_dir: Path, seed: int = 42) -> None:
    """Fast local end-to-end test of RLVR grading, RLOO advantages, and GSPO update."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)

    # 1. Verify subprocess unit-test grader + RLOO depth-contrastive advantages
    problems = build_verified_coding_split(n=4, seed=seed)
    p0 = problems[0]
    good_raw = f"<think>{p0['reasoning'] * 4}</think>\n\n{p0['answer']}"
    bad_raw = "<think>short</think>\n\n```python\ndef broken(): pass\n```"
    ok1, r1, tc1 = grade_python_completion(good_raw, p0["tests"], require_think=True)
    ok2, r2, tc2 = grade_python_completion(bad_raw, p0["tests"], require_think=True)
    assert ok1 and r1 == "ok" and tc1 >= 350, f"Expected gold pass, got {(ok1, r1, tc1)}"
    assert (not ok2) and tc2 < 350, f"Expected bad fail, got {(ok2, r2, tc2)}"

    grp = [
        {"T": 2, "passed": True, "finish_reason": "stop", "think_chars": tc1, "require_think": True},
        {"T": 2, "passed": False, "finish_reason": "stop", "think_chars": tc2, "require_think": True},
        {"T": 3, "passed": True, "finish_reason": "stop", "think_chars": tc1, "require_think": True},
    ]
    compute_rloo_advantages(grp, t1_passed=False)
    assert grp[0]["advantage"] > 0.0 and grp[1]["advantage"] < 0.0
    print(f"[smoke] Subprocess grading & RLOO verified: rewards={[x['reward'] for x in grp]} adv={[x['advantage'] for x in grp]}", flush=True)

    # 2. Run 3 GSPO update steps on MiniGigaChat4 with KL anchoring + checkpoint save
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
    base = MiniGigaChat4ForCausalLM(mcfg)
    lcfg = GigaChat4LoopConfig(
        core_start=4,
        core_end=8,
        num_passes=3,
        mixer_rank=16,
        entry_rank=16,
        lora_rank=4,
        router_lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=4,
        dflash_tap_layers=(1, 4, 7, 10),
        think_start_id=250,
        think_end_id=251,
    )
    model = LoopedGigaChat4(base, lcfg)
    opt = torch.optim.AdamW(list(model.canonical_trainable_params().values()), lr=1e-3)

    ids = torch.randint(3, 240, (1, 18), dtype=torch.long)
    prompt_len = 6
    ce_slice = slice(prompt_len - 1, -1)
    targets = ids[:, prompt_len:]

    # Reference Stage-1B old_ce
    model.eval()
    with torch.no_grad():
        anchor, s0, _, aux = model.compute_stem(ids)
        h_old = model.forward_from_stem(anchor, s0, aux, num_passes=2, logit_slice=ce_slice, skip_lm_head=True)
        old_ce = float(model.chunked_lm_ce_loss(h_old, targets, chunk_size=8).item())
        ref_normed = model.head_from_core(s0, aux, ablate_coda_lora=True, apply_bridge=False, logit_slice=ce_slice, skip_lm_head=True)
        ref_idx, ref_top_lp, ref_stop_lp = extract_topk_teacher_chunked(model._project_logits, ref_normed, k=16, chunk_size=8, stop_token_id=251)

    model.train()
    for step in range(3):
        opt.zero_grad()
        h_new = model.forward_from_stem(anchor, s0, aux, num_passes=2, logit_slice=ce_slice, skip_lm_head=True)
        ce_theta = model.chunked_lm_ce_loss(h_new, targets, chunk_size=8)
        gspo = gspo_surrogate_loss(ce_theta, old_ce=old_ce, advantage=0.8)
        kl = chunked_sparse_kl_loss(
            model._project_logits, h_new, ref_idx, ref_top_lp, chunk_size=8, stop_token_id=251, ref_stop_lp=ref_stop_lp, lam_stop=0.5
        )
        loss = gspo + 0.2 * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.canonical_trainable_params().values()), 1.0)
        opt.step()
        print(f"[smoke] GSPO step {step}: ce={ce_theta.item():.4f} (old={old_ce:.4f}) kl={kl.item():.4f} loss={loss.item():.4f}", flush=True)

    ckpt_out = out_dir / "ckpt_final.safetensors"
    model.save_adapters(ckpt_out, extra={"stage": "stage2_rlvr_smoke", "step": 3})
    assert ckpt_out.exists()
    print(f"[smoke] Stage 2 RLVR smoke PASSED -> {ckpt_out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="all", choices=["rollout", "update", "all"])
    ap.add_argument("--model", default=GIGACHAT4_DEFAULT_MODEL_BF16)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "auto"])
    ap.add_argument("--load-in-4bit", action="store_true", help="Load BF16 base in 4-bit NF4 via bitsandbytes")
    ap.add_argument("--compile-gated-norm", action="store_true", help="Fuse GigaChat4GatedNorm layers via torch.compile")
    ap.add_argument("--stage1-ckpt", default=None, help="Stage 1B adapter .safetensors checkpoint")
    ap.add_argument("--rlvr-pool", default=None, help="Path to rlvr_pool.jsonl (KodCode + LeetCode + bugfix)")
    ap.add_argument("--rollouts-file", default="runs/stage2_rlvr/rollouts.jsonl")
    ap.add_argument("--n-problems", type=int, default=64)
    ap.add_argument("--group-size", type=int, default=4, help="Rollouts per problem (split across T=2 and T=3)")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lora-lr", type=float, default=4e-6)
    ap.add_argument("--lam-kl", type=float, default=0.20)
    ap.add_argument("--lam-stop", type=float, default=0.50)
    ap.add_argument("--lam-dflash", type=float, default=0.02)
    ap.add_argument("--ret-frac", type=float, default=0.20)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--beta-anchor", type=float, default=0.04)
    # Priority 5B: Loop-Leverage-Frontier Mining & Latent CoT-Compression Reward
    ap.add_argument("--frontier-k", type=int, default=1, help="T=1 baseline rollouts per problem (1=greedy, >1=sampled frontier mining)")
    ap.add_argument("--frontier-min-pass", type=float, default=0.0, help="Skip problems with T=1 pass_rate below this floor")
    ap.add_argument("--frontier-max-pass", type=float, default=1.0, help="Skip trivial problems with T=1 pass_rate above this ceiling (e.g. 0.75)")
    ap.add_argument("--cot-compression-weight", type=float, default=0.0, help="Reward bonus for solving with shorter <think> than T=1 (e.g. 0.15)")
    ap.add_argument("--cot-min-chars", type=int, default=200, help="Minimum healthy <think> chars to qualify for compression bonus")
    ap.add_argument("--loopspec-rollouts", action="store_true", help="Accelerate T>=2 RLVR rollouts with exact Self-Speculative LoopSpec")
    ap.add_argument("--batch-rollouts", action=argparse.BooleanOptionalAction, default=True, help="Batch same-prompt T=1 & G-group rollouts in ONE GPU forward (~3.5x faster than sequential)")
    ap.add_argument("--log-every-tokens", type=int, default=128, help="Live decode heartbeat interval in tokens (0=off)")
    ap.add_argument("--draft-k", type=int, default=4, help="Draft block length K when --loopspec-rollouts is enabled")
    ap.add_argument("--max-train-seq-len", type=int, default=4096, help="Cap full rollout length during Phase 2 GSPO backward to bound VRAM")
    ap.add_argument(
        "--vram-headroom-gb",
        type=float,
        default=None,
        help="NVFP4 VRAM headroom GiB (default: 5.5 for --phase rollout so ~22/31 MoE layers fit safely in 24GB VRAM, 10.5 for update/all)",
    )
    ap.add_argument("--resume-rollouts", action="store_true", help="Resume Phase 1 rollouts from existing rollouts.jsonl + progress sidecar")
    ap.add_argument("--start-problem-idx", type=int, default=-1, help="Explicit 0-based problem index to resume from (overrides progress sidecar)")
    ap.add_argument("--out", default="runs/stage2_rlvr")
    ap.add_argument("--backup-dir", default=None)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--mini-smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None

    if args.mini_smoke:
        run_mini_smoke(out_dir, seed=args.seed)
        return

    if not args.stage1_ckpt:
        raise ValueError("--stage1-ckpt is required for Stage 2 RLVR.")

    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta_path = Path(args.stage1_ckpt).with_suffix(".json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = GigaChat4LoopConfig.from_dict(meta["loop_config"])
    else:
        cfg = GigaChat4LoopConfig()

    eff_headroom = (
        float(args.vram_headroom_gb)
        if args.vram_headroom_gb is not None
        else (5.5 if args.phase == "rollout" else 10.5)
    )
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
        vram_headroom_gb=eff_headroom,
    )
    model = LoopedGigaChat4(base, cfg)
    model.load_adapters(args.stage1_ckpt, strict=False)

    # Resolve full GigaChat4 stop-token set (</s> + <|message_sep|>\n\n = 128001)
    eos_ids = set(LoopedGigaChat4._resolve_eos_ids(None, model.config))
    if getattr(tok, "eos_token_id", None) is not None:
        eos_ids.add(int(tok.eos_token_id))
    if hasattr(tok, "get_added_vocab"):
        added = tok.get_added_vocab()
        for stop_str in ("<|message_sep|>\n\n", "<|message_sep|>", "<|eot_id|>", "<|im_end|>"):
            if stop_str in added:
                eos_ids.add(int(added[stop_str]))
    eos_list = sorted(eos_ids)
    print(f"[rlvr] Loaded Stage 1B adapter from {args.stage1_ckpt} | stop_ids={eos_list}", flush=True)

    rollouts_path = Path(args.rollouts_file)
    rollouts_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------------- PHASE 1: ON-POLICY ROLLOUTS + UNIT-TEST GRADING ----------------
    if args.phase in ("rollout", "all"):
        if args.rlvr_pool and Path(args.rlvr_pool).exists():
            pool = [json.loads(ln) for ln in Path(args.rlvr_pool).read_text(encoding="utf-8").splitlines() if ln.strip()]
            random.Random(args.seed + 999).shuffle(pool)
            problems = pool[: args.n_problems]
            print(f"[rlvr] Loaded {len(problems)} real unit-test problems from {args.rlvr_pool}", flush=True)
        else:
            synth = build_verified_coding_split(n=args.n_problems, seed=args.seed + 999)
            problems = [
                {
                    "prompt": p["prompt"],
                    "test_code": p["tests"],
                    "harness": "bugfix",
                    "prefix_code": "",
                    "entry_point": p.get("entry_fn", ""),
                }
                for p in synth
            ]
        model.eval()
        progress_path = rollouts_path.with_name(f"{rollouts_path.stem}_progress.json")
        all_rows: List[Dict[str, Any]] = []
        start_idx = 0
        if args.resume_rollouts:
            if rollouts_path.exists():
                all_rows = [json.loads(ln) for ln in rollouts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if args.start_problem_idx >= 0:
                start_idx = int(args.start_problem_idx)
            elif progress_path.exists():
                try:
                    prog = json.loads(progress_path.read_text(encoding="utf-8"))
                    start_idx = int(prog.get("completed_problems", 0))
                except Exception:
                    start_idx = 0
            elif all_rows:
                start_idx = max(int(r.get("problem_idx", -1)) for r in all_rows) + 1
            if start_idx > 0 or all_rows:
                print(
                    f"[rlvr] Resuming rollouts from problem {start_idx + 1}/{len(problems)} "
                    f"(loaded {len(all_rows)} existing rollouts from {rollouts_path})",
                    flush=True,
                )

        def _flush_rollout_state(completed_n: int, write_rows: bool = False) -> None:
            if write_rows:
                tmp_r = rollouts_path.with_suffix(".jsonl.tmp")
                with tmp_r.open("w", encoding="utf-8") as f:
                    for r in all_rows:
                        f.write(json.dumps(r) + "\n")
                os.replace(tmp_r, rollouts_path)
                _mirror(rollouts_path, backup_dir)
            tmp_p = progress_path.with_suffix(".json.tmp")
            tmp_p.write_text(
                json.dumps(
                    {
                        "completed_problems": int(completed_n),
                        "n_problems": len(problems),
                        "kept_total": len(all_rows),
                        "seed": int(args.seed),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(tmp_p, progress_path)
            _mirror(progress_path, backup_dir)

        for idx, prob in enumerate(problems):
            if idx < start_idx:
                continue
            prompt_ids = tok.apply_chat_template(
                [{"role": "user", "content": prob["prompt"]}],
                add_generation_prompt=True,
                tokenize=True,
                reasoning=True,
            )
            if hasattr(prompt_ids, "input_ids"):
                prompt_ids = prompt_ids["input_ids"]
            elif isinstance(prompt_ids, dict) and "input_ids" in prompt_ids:
                prompt_ids = prompt_ids["input_ids"]
            inp = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)

            t_code = prob.get("test_code") or prob.get("tests") or ""
            h_kind = prob.get("harness", "bugfix")
            pref_c = prob.get("prefix_code", "")
            ep = prob.get("entry_point", "")

            # T=1 baseline (batched when frontier_k >= 2 & --batch-rollouts -> ~2x faster screening!)
            f_k = max(1, int(args.frontier_k))
            t1_passes = 0
            t1_think_list: List[int] = []
            aborted_outside_frontier = False
            t1_t0 = time.time()
            t1_temp = 0.0 if f_k == 1 else args.temperature
            if args.batch_rollouts and f_k >= 2:
                def _hb_t1(step_n: int, active_n: int) -> None:
                    dt = max(1e-3, time.time() - t1_t0)
                    print(
                        f"  [p{idx+1}/{len(problems)} T1x{f_k}] tok={step_n}/{args.max_new_tokens} "
                        f"active={active_n} ({dt:.1f}s, {(step_n * f_k) / dt:.1f} eff tok/s)",
                        flush=True,
                    )

                t1_gens, _ = model.generate_tokens_batch(
                    inp,
                    num_samples=f_k,
                    max_new_tokens=args.max_new_tokens,
                    num_passes=1,
                    temperature=t1_temp,
                    top_p=0.95,
                    eos_token_id=eos_list,
                    progress_every=args.log_every_tokens,
                    progress_cb=_hb_t1 if args.log_every_tokens > 0 else None,
                )
                for g_ids in t1_gens:
                    t1_txt = tok.decode(g_ids, skip_special_tokens=False)
                    ok_k, _, tc_k = grade_python_completion(
                        t1_txt, t_code, require_think=True, harness=h_kind, prefix_code=pref_c, entry_point=ep
                    )
                    t1_passes += int(ok_k)
                    if tc_k > 0:
                        t1_think_list.append(tc_k)
            else:
                for k_i in range(f_k):
                    out_t1, _ = model.generate_tokens(
                        inp,
                        max_new_tokens=args.max_new_tokens,
                        num_passes=1,
                        temperature=t1_temp,
                        top_p=0.95,
                        eos_token_id=eos_list,
                    )
                    t1_txt = tok.decode(out_t1[0, inp.shape[1] :], skip_special_tokens=False)
                    ok_k, _, tc_k = grade_python_completion(
                        t1_txt, t_code, require_think=True, harness=h_kind, prefix_code=pref_c, entry_point=ep
                    )
                    t1_passes += int(ok_k)
                    if tc_k > 0:
                        t1_think_list.append(tc_k)
                    rem_k = f_k - (k_i + 1)
                    if rem_k > 0:
                        if (float(t1_passes) / float(f_k)) > args.frontier_max_pass + 1e-9 or (
                            float(t1_passes + rem_k) / float(f_k)
                        ) < args.frontier_min_pass - 1e-9:
                            aborted_outside_frontier = True
                            break
            t1_pass_rate = float(t1_passes) / float(f_k)
            t1_ok = t1_passes > 0
            t1_mean_think = int(sum(t1_think_list) / len(t1_think_list)) if t1_think_list else 0

            if aborted_outside_frontier or not is_in_loop_leverage_frontier(
                t1_pass_rate, min_pass=args.frontier_min_pass, max_pass=args.frontier_max_pass
            ):
                print(
                    f"[rollout {idx+1}/{len(problems)}] SKIPPED outside frontier "
                    f"(T1 pass_rate={t1_pass_rate:.2f} not in [{args.frontier_min_pass:.2f}, {args.frontier_max_pass:.2f}]) "
                    f"in {time.time() - t1_t0:.1f}s",
                    flush=True,
                )
                _flush_rollout_state(idx + 1, write_rows=False)
                continue

            # G on-policy rollouts (batched same-depth G-way GPU pass by default -> ~3.5x faster & cleaner RLOO!)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            group_items: List[Dict[str, Any]] = []
            ls_drafted = 0
            ls_accepted = 0
            grp_t0 = time.time()
            if args.batch_rollouts and (not args.loopspec_rollouts):
                T_grp = 2 if (idx % 2 == 0) else 3

                def _hb_grp(step_n: int, active_n: int) -> None:
                    dt = max(1e-3, time.time() - grp_t0)
                    print(
                        f"  [p{idx+1}/{len(problems)} T{T_grp}x{args.group_size}] tok={step_n}/{args.max_new_tokens} "
                        f"active={active_n} ({dt:.1f}s, {(step_n * args.group_size) / dt:.1f} eff tok/s)",
                        flush=True,
                    )

                grp_gens, grp_fins = model.generate_tokens_batch(
                    inp,
                    num_samples=args.group_size,
                    max_new_tokens=args.max_new_tokens,
                    num_passes=T_grp,
                    temperature=args.temperature,
                    top_p=0.95,
                    eos_token_id=eos_list,
                    progress_every=args.log_every_tokens,
                    progress_cb=_hb_grp if args.log_every_tokens > 0 else None,
                )
                for gen_ids, finish in zip(grp_gens, grp_fins):
                    gen_txt = tok.decode(gen_ids, skip_special_tokens=False)
                    passed, reason, think_chars = grade_python_completion(
                        gen_txt, t_code, require_think=True, harness=h_kind, prefix_code=pref_c, entry_point=ep
                    )
                    group_items.append(
                        {
                            "problem_idx": idx,
                            "T": T_grp,
                            "prompt_ids": list(prompt_ids),
                            "full_ids": list(prompt_ids) + gen_ids,
                            "passed": passed,
                            "reason": reason,
                            "finish_reason": finish,
                            "think_chars": think_chars,
                            "t1_pass_rate": round(t1_pass_rate, 3),
                            "t1_think_chars": t1_mean_think,
                            "require_think": True,
                        }
                    )
            else:
                for g_i in range(args.group_size):
                    T = 2 if (g_i % 2 == 0) else 3
                    g_t0 = time.time()
                    if args.loopspec_rollouts:
                        out_ids, finish, ls_st = model.generate_tokens_loopspec(
                            inp,
                            max_new_tokens=args.max_new_tokens,
                            num_passes=T,
                            draft_passes=1,
                            draft_k=args.draft_k,
                            temperature=args.temperature,
                            top_p=0.95,
                            eos_token_id=eos_list,
                        )
                        ls_drafted += int(ls_st.get("drafted", 0))
                        ls_accepted += int(ls_st.get("accepted", 0))
                    else:
                        out_ids, finish = model.generate_tokens(
                            inp,
                            max_new_tokens=args.max_new_tokens,
                            num_passes=T,
                            temperature=args.temperature,
                            top_p=0.95,
                            eos_token_id=eos_list,
                        )
                    gen_ids = out_ids[0, inp.shape[1] :].tolist()
                    gen_txt = tok.decode(gen_ids, skip_special_tokens=False)
                    passed, reason, think_chars = grade_python_completion(
                        gen_txt, t_code, require_think=True, harness=h_kind, prefix_code=pref_c, entry_point=ep
                    )
                    print(
                        f"  [p{idx+1}/{len(problems)} g{g_i+1}/{args.group_size} T={T}] "
                        f"{len(gen_ids)} tok in {time.time() - g_t0:.1f}s -> {'PASS' if passed else reason}",
                        flush=True,
                    )
                    group_items.append(
                        {
                            "problem_idx": idx,
                            "T": T,
                            "prompt_ids": list(prompt_ids),
                            "full_ids": list(prompt_ids) + gen_ids,
                            "passed": passed,
                            "reason": reason,
                            "finish_reason": finish,
                            "think_chars": think_chars,
                            "t1_pass_rate": round(t1_pass_rate, 3),
                            "t1_think_chars": t1_mean_think,
                            "require_think": True,
                        }
                    )
            compute_rloo_advantages(
                group_items,
                t1_passed=t1_ok,
                t1_pass_rate=t1_pass_rate,
                t1_think_chars=t1_mean_think,
                cot_compression_weight=args.cot_compression_weight,
                cot_min_chars=args.cot_min_chars,
            )
            # Keep only groups with non-zero reward variance (skip degenerate all-0 / all-1 groups)
            added_rows = False
            if any(abs(g["advantage"]) > 1e-4 for g in group_items):
                all_rows.extend(group_items)
                added_rows = True
            _flush_rollout_state(idx + 1, write_rows=added_rows)
            mean_gen = int(sum(len(g["full_ids"]) - len(g["prompt_ids"]) for g in group_items) / max(1, len(group_items)))
            ls_msg = f" | ls_acc={100.0 * ls_accepted / max(1, ls_drafted):.1f}%" if args.loopspec_rollouts else ""
            print(
                f"[rollout {idx+1}/{len(problems)}] T1={t1_passes}/{f_k} ({'PASS' if t1_ok else 'FAIL'}) | "
                f"group_pass={sum(g['passed'] for g in group_items)}/{len(group_items)} | avg_tok={mean_gen}{ls_msg} | kept_total={len(all_rows)}",
                flush=True,
            )

        _flush_rollout_state(len(problems), write_rows=True)
        print(f"[rollout] Saved {len(all_rows)} non-degenerate rollouts -> {rollouts_path}", flush=True)

    # ---------------- PHASE 2: GSPO UPDATE WITH KL + STOP-GUARD + RETENTION ----------------
    if args.phase in ("update", "all"):
        rows = [json.loads(line) for line in rollouts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            raise RuntimeError(f"No RLVR rollouts found in {rollouts_path}")

        # Precompute exact Stage 1B old_ce outside autograd (with consistent max_train_seq_len cap!)
        max_tr_len = max(64, int(args.max_train_seq_len))
        print(f"[rlvr] Precomputing Stage 1B reference NLL for {len(rows)} rollouts (max_train_seq_len={max_tr_len})...", flush=True)
        model.eval()
        with torch.no_grad():
            for r in rows:
                f_ids = r["full_ids"][:max_tr_len]
                plen = len(r["prompt_ids"])
                if len(f_ids) - plen < 4:
                    r["old_ce"] = None
                    continue
                r["full_ids"] = f_ids
                ids = torch.tensor([f_ids], dtype=torch.long, device=device)
                anchor, s0, _, aux = model.compute_stem(ids)
                h_old = model.forward_from_stem(anchor, s0, aux, num_passes=r["T"], logit_slice=slice(plen - 1, -1), skip_lm_head=True)
                r["old_ce"] = float(model.chunked_lm_ce_loss(h_old, ids[:, plen:], chunk_size=128).item())
        rows = [r for r in rows if r.get("old_ce") is not None]
        if not rows:
            raise RuntimeError("No valid RLVR rollouts remained after length filtering.")

        # Optimizer (4-group zero-WD split)
        params = model.canonical_trainable_params()
        def _is_lora(k: str) -> bool:
            return ("lora_" in k) or ("pass_delta" in k) or ("rem_delta" in k) or ("router_bias" in k)

        groups = [
            ("gate_nowd", args.lr, 0.0, [p for k, p in params.items() if not _is_lora(k) and LoopedGigaChat4.is_no_weight_decay_key(k)]),
            ("gate_wd", args.lr, 0.01, [p for k, p in params.items() if not _is_lora(k) and not LoopedGigaChat4.is_no_weight_decay_key(k)]),
            ("lora_wd", args.lora_lr, 0.01, [p for k, p in params.items() if _is_lora(k) and not LoopedGigaChat4.is_no_weight_decay_key(k)]),
            ("lora_nowd", args.lora_lr, 0.0, [p for k, p in params.items() if _is_lora(k) and LoopedGigaChat4.is_no_weight_decay_key(k)]),
        ]
        pgs = [{"name": n, "params": pl, "lr": l, "weight_decay": wd} for n, l, wd, pl in groups if pl]
        base_lrs = [pg["lr"] for pg in pgs]
        opt = torch.optim.AdamW(pgs, betas=(0.9, 0.95), eps=1e-8)
        trainable_list = list(params.values())

        rng = random.Random(args.seed)
        ret_bank = list(DIRECT_RETENTION_ITEMS)
        log_path = out_dir / "rlvr_train.jsonl"
        model.train()

        with log_path.open("a", encoding="utf-8") as logf:
            for step in range(args.steps):
                t0 = time.time()
                opt.zero_grad(set_to_none=True)
                step_losses = []
                micro = max(1, int(args.grad_accum))

                for _ in range(micro):
                    tap_layers = cfg.dflash_tap_layers
                    stop_tok = cfg.think_end_id
                    if (args.lam_kl > 0.0 or args.lam_dflash > 0.0) and rng.random() < args.ret_frac:
                        item = rng.choice(ret_bank)
                        ids = encode_retention(tok, item, seq_len=1024, enable_thinking=False).to(device=device)
                        T = rng.choice([2, 3])
                        anchor, s0, stem_cap, aux = model.compute_stem(ids, capture_layers=tap_layers)
                        kl_w = min(128, int(ids.shape[1]))
                        sl = slice(int(ids.shape[1]) - kl_w, int(ids.shape[1]))
                        with torch.no_grad():
                            model.eval()
                            ref_norm, coda_taps = model.head_from_core(
                                s0, aux, ablate_coda_lora=True, apply_bridge=False, logit_slice=sl, skip_lm_head=True, capture_layers=tap_layers
                            )
                            ref_idx = ref_top_lp = ref_stop_lp = None
                            if args.lam_kl > 0.0:
                                ref_idx, ref_top_lp, ref_stop_lp = extract_topk_teacher_chunked(
                                    model._project_logits, ref_norm, k=64, chunk_size=64, stop_token_id=stop_tok
                                )
                            ref_taps = {**stem_cap, **coda_taps}
                            model.train()
                        h_ret, cur_taps = model.forward_from_stem(
                            anchor, s0, aux, num_passes=T, logit_slice=sl, skip_lm_head=True, capture_layers=tap_layers, stem_captured=stem_cap
                        )
                        loss = torch.zeros((), device=device, dtype=torch.float32)
                        if args.lam_kl > 0.0 and ref_idx is not None and ref_top_lp is not None:
                            loss = loss + args.lam_kl * chunked_sparse_kl_loss(
                                model._project_logits, h_ret, ref_idx, ref_top_lp, chunk_size=64, stop_token_id=stop_tok, ref_stop_lp=ref_stop_lp, lam_stop=args.lam_stop
                            )
                        if args.lam_dflash > 0.0:
                            loss = loss + args.lam_dflash * dflash_tap_alignment_loss(cur_taps, ref_taps, tap_layers, cfg.core_start, token_slice=sl)
                    else:
                        r = rng.choice(rows)
                        ids = torch.tensor([r["full_ids"]], dtype=torch.long, device=device)
                        plen = len(r["prompt_ids"])
                        sl = slice(plen - 1, -1)
                        anchor, s0, _, aux = model.compute_stem(ids)
                        kl_w = min(128, int(ids.shape[1]) - plen)
                        kl_sl = slice(int(ids.shape[1]) - 1 - kl_w, int(ids.shape[1]) - 1)
                        ref_idx = ref_top_lp = ref_stop_lp = None
                        if args.lam_kl > 0.0:
                            with torch.no_grad():
                                model.eval()
                                ref_norm = model.head_from_core(s0, aux, ablate_coda_lora=True, apply_bridge=False, logit_slice=kl_sl, skip_lm_head=True)
                                ref_idx, ref_top_lp, ref_stop_lp = extract_topk_teacher_chunked(
                                    model._project_logits, ref_norm, k=64, chunk_size=64, stop_token_id=stop_tok
                                )
                                model.train()
                        h_new = model.forward_from_stem(anchor, s0, aux, num_passes=r["T"], logit_slice=sl, skip_lm_head=True)
                        ce_theta = model.chunked_lm_ce_loss(h_new, ids[:, plen:], chunk_size=128)
                        loss = gspo_surrogate_loss(ce_theta, old_ce=r["old_ce"], advantage=r["advantage"], clip_eps=args.clip_eps, beta_anchor=args.beta_anchor)
                        if args.lam_kl > 0.0 and ref_idx is not None and ref_top_lp is not None:
                            loss = loss + args.lam_kl * chunked_sparse_kl_loss(
                                model._project_logits, h_new[:, -kl_w:, :], ref_idx, ref_top_lp, chunk_size=64, stop_token_id=stop_tok, ref_stop_lp=ref_stop_lp, lam_stop=args.lam_stop
                            )

                    (loss / float(micro)).backward()
                    step_losses.append(float(loss.detach().item()))

                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_list, 1.0).item())
                scale = lr_at(step, args.steps)
                for pg, blr in zip(opt.param_groups, base_lrs):
                    pg["lr"] = blr * scale
                opt.step()

                rec = {"step": step, "loss": round(sum(step_losses) / len(step_losses), 5), "gnorm": round(gnorm, 4), "sec": round(time.time() - t0, 2)}
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(f"[rlvr] step {step:3d}/{args.steps} loss={rec['loss']:.4f} gnorm={rec['gnorm']:.3f} {rec['sec']:.1f}s", flush=True)

                if (step + 1) % args.ckpt_every == 0 or (step + 1) == args.steps:
                    name = "ckpt_final.safetensors" if (step + 1) == args.steps else f"ckpt_{step + 1}.safetensors"
                    p = out_dir / name
                    model.save_adapters(p, extra={"step": step + 1, "stage": "stage2_rlvr"})
                    _mirror(p, backup_dir)
                    _mirror(p.with_suffix(".json"), backup_dir)
                    _mirror(log_path, backup_dir)
                    print(f"  [rlvr] saved {p}", flush=True)


if __name__ == "__main__":
    main()
