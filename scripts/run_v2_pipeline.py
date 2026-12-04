#!/usr/bin/env python3
"""Unified, 100% auto-resuming 6-stage LoopedGigaChat4 v2 + v3-Dataset pipeline runner.

Runs every stage in its own clean Python subprocess (zero VRAM carryover between stages)
and automatically skips any stage whose final checkpoint already exists in ``--runs-dir``:
  1. Build leak-free ``stage1_v3`` curated curriculum dataset (``scripts/build_dataset_v3.py``)
  2. Stage 1A v2 (600 steps @ 2k, Error-Gated KL + Monotonic Margin + Router-STE + DepthAttnRes + mHC + Relay-LoRA)
  3. Stage 1B v2 (600 steps @ 4k hard curriculum, warm-start from Stage 1A v2)
  4. Stage 2 Batched Frontier GSPO RLVR + CoT-Compression on 100% unseen v3 RLVR pool
  5. Post-Hoc Calibrated Router-Entropy ``HaltingHead`` (200 steps, unweighted BCE)
  6. Paired Eval (``LoopSpec + Adaptive LoopCD`` & ``HaltingHead``) + Final Export
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List


def _run_step(title: str, cmd: List[str], cwd: Path, env: dict) -> None:
    print(f"\n==================== {title} ====================", flush=True)
    print("[cmd]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="HF model ID (BF16 or primitive-ai/GigaChat4-37B-A4B-NVFP4)")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "auto"])
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--data-dir", required=True, help="Directory for stage1_v3 curated JSONLs & manifest.json")
    ap.add_argument("--cache-dir", default="/tmp/hf_parquets_v3", help="Local SSD cache for HF parquet downloads")
    ap.add_argument("--runs-dir", required=True, help="Persistent checkpoint mirror dir (e.g. Drive runs_v2)")
    ap.add_argument("--local-runs-dir", default=None, help="Fast local SSD working dir (defaults to --runs-dir)")
    ap.add_argument("--export-dir", required=True, help="Final export dir for ckpt_final + halting_head")
    ap.add_argument("--stage1a-steps", type=int, default=600)
    ap.add_argument("--stage1b-steps", type=int, default=600)
    ap.add_argument("--stage1b-seq-len", type=int, default=4096, help="Stage 1B context length (use 3072 on 24 GB GPUs for safe VRAM headroom)")
    ap.add_argument("--rlvr-problems", type=int, default=32)
    ap.add_argument("--rlvr-max-new-tokens", type=int, default=1536)
    ap.add_argument("--rlvr-max-train-seq-len", type=int, default=4096, help="Cap Phase-2 backward sequence length (use 2560 on 24 GB GPUs)")
    ap.add_argument("--rlvr-steps", type=int, default=200)
    ap.add_argument("--halting-steps", type=int, default=200)
    ap.add_argument("--eval-items", type=int, default=20)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    data_dir = Path(args.data_dir)
    runs_dir = Path(args.runs_dir)
    local_runs = Path(args.local_runs_dir) if args.local_runs_dir else runs_dir
    export_dir = Path(args.export_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    local_runs.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["USE_HUB_KERNELS"] = "NO"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env.setdefault("OMP_NUM_THREADS", "4")

    common_model = ["--model", args.model, "--dtype", args.dtype, "--compile-gated-norm"]
    if args.load_in_4bit:
        common_model.append("--load-in-4bit")

    # 1) Build leak-free v3 curriculum dataset
    if not (data_dir / "manifest.json").exists():
        _run_step(
            "STEP 1/6: Build Leak-Free v3 Curriculum Dataset",
            [
                sys.executable,
                "-u",
                "scripts/build_dataset_v3.py",
                "--tokenizer",
                args.model,
                "--cache-dir",
                args.cache_dir,
                "--out-dir",
                str(data_dir),
            ],
            repo_root,
            env,
        )
    else:
        print(f"[skip] v3 dataset already present: {data_dir}", flush=True)

    # 2) Stage 1A v2 (600 steps @ 2k)
    s1a_ckpt = runs_dir / "stage1a_2k" / f"ckpt_{args.stage1a_steps}.safetensors"
    if not s1a_ckpt.exists():
        cmd_1a = [
            sys.executable,
            "-u",
            "scripts/train_stage1.py",
            *common_model,
            "--v2",
            "--steps",
            str(args.stage1a_steps),
            "--seq-len",
            "2048",
            "--grad-accum",
            "4",
            "--lr",
            "1e-4",
            "--lora-lr",
            "3e-5",
            "--t2-prob",
            "0.45",
            "--thinking-mix",
            "0.75",
            "--code-data",
            str(data_dir / "sft_train_2k.jsonl"),
            "--lam-kl",
            "0.20",
            "--lam-stop",
            "0.50",
            "--lam-dflash",
            "0.02",
            "--ckpt-every",
            "100",
            "--resume-every",
            "10",
            "--auto-resume",
            "--verify-step0",
            "--out",
            str(local_runs / "stage1a_2k"),
        ]
        if local_runs != runs_dir:
            cmd_1a += ["--backup-dir", str(runs_dir / "stage1a_2k")]
        _run_step(f"STEP 2/6: Stage 1A v2 ({args.stage1a_steps} steps @ 2k)", cmd_1a, repo_root, env)
    assert s1a_ckpt.exists(), f"Stage 1A v2 checkpoint missing: {s1a_ckpt}"

    # 3) Stage 1B v2 (600 steps @ 4k / configurable seq_len)
    s1b_ckpt = runs_dir / "stage1b_4k" / f"ckpt_{args.stage1b_steps}.safetensors"
    if not s1b_ckpt.exists():
        cmd_1b = [
            sys.executable,
            "-u",
            "scripts/train_stage1.py",
            *common_model,
            "--v2",
            "--resume",
            str(s1a_ckpt),
            "--steps",
            str(args.stage1b_steps),
            "--seq-len",
            str(args.stage1b_seq_len),
            "--grad-accum",
            "2",
            "--lr",
            "2e-5",
            "--lora-lr",
            "7e-6",
            "--t2-prob",
            "0.65",
            "--thinking-mix",
            "0.80",
            "--code-data",
            str(data_dir / "sft_train_4k.jsonl"),
            "--lam-kl",
            "0.20",
            "--lam-stop",
            "0.50",
            "--lam-dflash",
            "0.02",
            "--ckpt-every",
            "100",
            "--resume-every",
            "10",
            "--auto-resume",
            "--out",
            str(local_runs / "stage1b_4k"),
        ]
        if local_runs != runs_dir:
            cmd_1b += ["--backup-dir", str(runs_dir / "stage1b_4k")]
        _run_step(
            f"STEP 3/6: Stage 1B v2 ({args.stage1b_steps} steps @ {args.stage1b_seq_len})",
            cmd_1b,
            repo_root,
            env,
        )
    assert s1b_ckpt.exists(), f"Stage 1B v2 checkpoint missing: {s1b_ckpt}"

    # 4) Stage 2 Batched Frontier GSPO RLVR + CoT-Compression
    # Split rollout (no_grad -> 4.0 GB headroom fits ~24/31 NVFP4 MoE layers in 24 GB VRAM;
    # 32-expert block-wise prefill unpack+GEMM caps transient weights at ~240 MiB!) from GSPO update (10.5 GB).
    s2_ckpt = runs_dir / "stage2_rlvr" / "ckpt_final.safetensors"
    if not s2_ckpt.exists():
        rollouts_file = local_runs / "stage2_rlvr" / "rollouts.jsonl"
        progress_file = local_runs / "stage2_rlvr" / "rollouts_progress.json"
        rollouts_done = False
        if progress_file.exists() and rollouts_file.exists():
            try:
                prog = json.loads(progress_file.read_text(encoding="utf-8"))
                rollouts_done = int(prog.get("completed_problems", 0)) >= int(args.rlvr_problems)
            except Exception:
                rollouts_done = False

        s2_common = [
            sys.executable,
            "-u",
            "scripts/train_stage2_rlvr.py",
            *common_model,
            "--stage1-ckpt",
            str(s1b_ckpt),
            "--rlvr-pool",
            str(data_dir / "rlvr_pool.jsonl"),
            "--n-problems",
            str(args.rlvr_problems),
            "--group-size",
            "4",
            "--max-new-tokens",
            str(args.rlvr_max_new_tokens),
            "--max-train-seq-len",
            str(args.rlvr_max_train_seq_len),
            "--frontier-k",
            "2",
            "--frontier-max-pass",
            "0.50",
            "--cot-compression-weight",
            "0.15",
            "--cot-min-chars",
            "200",
            "--batch-rollouts",
            "--log-every-tokens",
            "128",
            "--steps",
            str(args.rlvr_steps),
            "--grad-accum",
            "4",
            "--lr",
            "1e-5",
            "--lora-lr",
            "4e-6",
            "--lam-kl",
            "0.20",
            "--lam-stop",
            "0.50",
            "--lam-dflash",
            "0.02",
            "--ckpt-every",
            "50",
            "--rollouts-file",
            str(rollouts_file),
            "--out",
            str(local_runs / "stage2_rlvr"),
        ]
        if local_runs != runs_dir:
            s2_common += ["--backup-dir", str(runs_dir / "stage2_rlvr")]

        if not rollouts_done:
            cmd_s2_roll = [*s2_common, "--phase", "rollout", "--vram-headroom-gb", "4.0", "--resume-rollouts"]
            _run_step("STEP 4A/6: Stage 2 Batched Frontier RLVR Rollouts (Fast VRAM Budget)", cmd_s2_roll, repo_root, env)
        else:
            print(f"[skip] Stage 2 rollouts already complete: {rollouts_file}", flush=True)

        cmd_s2_upd = [*s2_common, "--phase", "update", "--vram-headroom-gb", "10.5"]
        _run_step("STEP 4B/6: Stage 2 GSPO Policy Update + KL Anchoring", cmd_s2_upd, repo_root, env)
    final_ckpt = s2_ckpt if s2_ckpt.exists() else s1b_ckpt

    # 5) Post-Hoc Router-Entropy HaltingHead
    halt_ckpt = runs_dir / "halting" / "halting_head.safetensors"
    if not halt_ckpt.exists():
        cmd_h = [
            sys.executable,
            "-u",
            "scripts/train_halting.py",
            *common_model,
            "--adapter",
            str(final_ckpt),
            "--data",
            str(data_dir / "sft_train_2k.jsonl"),
            "--num-passes",
            "3",
            "--seq-len",
            "1024",
            "--window",
            "128",
            "--steps",
            str(args.halting_steps),
            "--lr",
            "1e-3",
            "--threshold",
            "0.70",
            "--out",
            str(local_runs / "halting" / "halting_head.safetensors"),
        ]
        if local_runs != runs_dir:
            cmd_h += ["--backup-dir", str(runs_dir / "halting")]
        _run_step("STEP 5/6: Post-Hoc Calibrated Router-Entropy HaltingHead", cmd_h, repo_root, env)

    # 6) Paired Eval (single model load, single T=1 baseline pass, real unseen held-out RLVR pool!) & Final Export
    eval_dir = runs_dir / "eval"
    scoreboard_path = eval_dir / "scoreboard.json"
    if not args.skip_eval:
        if not scoreboard_path.exists():
            eval_cmd = [
                sys.executable,
                "-u",
                "scripts/eval_looped.py",
                *common_model,
                "--adapter",
                str(final_ckpt),
                "--passes",
                "1,2,3",
                "--loopspec",
                "--draft-k",
                "4",
                "--loop-cd-omega",
                "0.15",
                "--loop-cd-adaptive",
                "--also-adaptive-halt",
                "--halt-threshold",
                "0.70",
                "--eval-pool",
                str(data_dir / "rlvr_pool.jsonl"),
                "--pool-offset",
                "64",
                "--n-items",
                str(args.eval_items),
                "--max-new-tokens",
                str(args.rlvr_max_new_tokens),
                "--out",
                str(scoreboard_path),
            ]
            if halt_ckpt.exists():
                eval_cmd += ["--halting-head", str(halt_ckpt)]
            _run_step(
                "STEP 6/6: Paired Eval (T=1 vs T=2 vs T=3 LoopSpec + Adaptive HaltingHead on Unseen Pool)",
                eval_cmd,
                repo_root,
                env,
            )
        else:
            print(f"[skip] Paired eval scoreboard already present: {scoreboard_path}", flush=True)

    # Export canonical ckpt_final.* + halting_head.* + scoreboard.json
    if final_ckpt.exists():
        shutil.copy2(final_ckpt, export_dir / "ckpt_final.safetensors")
        if final_ckpt.with_suffix(".json").exists():
            shutil.copy2(final_ckpt.with_suffix(".json"), export_dir / "ckpt_final.json")
    for src in (halt_ckpt, halt_ckpt.with_suffix(".json"), scoreboard_path):
        if src.exists():
            shutil.copy2(src, export_dir / src.name)
    print(f"\n[DONE] ALL 6 STAGES COMPLETE! Export ready -> {export_dir}", flush=True)
    for f in sorted(export_dir.iterdir()):
        print(f"  {f.name}: {f.stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
