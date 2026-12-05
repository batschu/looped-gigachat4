#!/usr/bin/env python3
"""Frontier-filtered Stage-2 RLVR rollouts via the vLLM LoopedGigaChat4 plugin.

Writes the same ``rollouts.jsonl`` / ``rollouts_progress.json`` contract as
``scripts/train_stage2_rlvr.py --phase rollout`` (prompt_ids / full_ids / RLOO),
including resume, Loop-Leverage-Frontier skips, and CoT-compression rewards.

``T`` is fixed per vLLM engine, so this process shells out to itself
(``--worker``) three times: T=1 frontier samples, then T=2 and T=3 groups.

GSPO training stays on PyTorch. This script only replaces the decode.
LoopCD stays off (Stage-1 sidecar ``loop_cd_omega`` is 0; the plugin would
otherwise default to 0.15 for T>=2).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _worker_env(adapter: str, passes: int) -> dict[str, str]:
    env = os.environ.copy()
    env["VLLM_LOOPED_OVERRIDE_GIGACHAT4"] = "1"
    env["VLLM_LOOPED_CKPT"] = str(Path(adapter).resolve())
    env["VLLM_LOOPED_NUM_PASSES"] = str(int(passes))
    env["VLLM_LOOPED_CD_OMEGA"] = "0"
    env["VLLM_LOOPED_CD_ADAPTIVE"] = "0"
    env["VLLM_LOOPED_CD_THINK_ONLY"] = "0"
    env.setdefault("VLLM_LOOPED_DENSE_MLA", "1")
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    # Entry-point name in vllm_plugin/pyproject.toml, not the Python package name.
    env["VLLM_PLUGINS"] = "looped_gigachat4"
    env.setdefault("HF_HOME", "/content/hf_home")
    pythonpath = [str(ROOT / "vllm_plugin")]
    existing = env.get("PYTHONPATH", "").strip()
    if existing:
        pythonpath.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    return env


def run_worker() -> None:
    """Generate ``n`` samples per prompt. Env must already select ``T``."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--max-new-tokens", type=int, required=True)
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--top-p", type=float, required=True)
    ap.add_argument("--stop-token-ids", default="")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--block-size", type=int, default=4096)
    ap.add_argument("--enforce-eager", action="store_true")
    args = ap.parse_args()

    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    prompts: List[Dict[str, Any]] = jobs["prompts"]
    if not prompts:
        Path(args.out).write_text("{}", encoding="utf-8")
        return

    max_prompt = max(len(p["ids"]) for p in prompts)
    max_model_len = max(int(args.max_model_len), max_prompt + int(args.max_new_tokens) + 64)

    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max_model_len,
        max_num_seqs=max(args.max_num_seqs, args.n),
        block_size=int(args.block_size),
        enforce_eager=bool(args.enforce_eager),
        hf_overrides={"architectures": ["LoopedGigaChat4ForCausalLM"]},
    )
    print(
        f"[vllm-worker] T={os.environ.get('VLLM_LOOPED_NUM_PASSES')} ready in {time.time() - t0:.1f}s "
        f"prompts={len(prompts)} n={args.n} max_model_len={max_model_len}",
        flush=True,
    )
    stop_ids = [int(x) for x in args.stop_token_ids.split(",") if x.strip()]
    params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        n=args.n,
        stop_token_ids=stop_ids or None,
    )
    chunk = max(1, args.max_num_seqs // max(1, args.n))
    gens: Dict[str, List[Dict[str, Any]]] = {}
    for start in range(0, len(prompts), chunk):
        batch = prompts[start : start + chunk]
        t_gen = time.time()
        outs = llm.generate(
            [{"prompt_token_ids": p["ids"]} for p in batch],
            params,
            use_tqdm=False,
        )
        dt = max(1e-6, time.time() - t_gen)
        ntok = 0
        for prompt, out in zip(batch, outs):
            samples: List[Dict[str, Any]] = []
            for comp in out.outputs:
                ids = [int(t) for t in comp.token_ids]
                finish = str(getattr(comp, "finish_reason", None) or "length")
                stop_reason = getattr(comp, "stop_reason", None)
                if (
                    finish == "stop"
                    and isinstance(stop_reason, int)
                    and (not ids or ids[-1] != int(stop_reason))
                ):
                    ids.append(int(stop_reason))
                ids = ids[: args.max_new_tokens]
                samples.append({"ids": ids, "finish_reason": finish})
                ntok += len(ids)
            gens[str(prompt["idx"])] = samples
        print(
            f"[vllm-worker] batch {start}:{start + len(batch)} {ntok / dt:.1f} tok/s ({dt:.1f}s)",
            flush=True,
        )
    Path(args.out).write_text(json.dumps(gens), encoding="utf-8")
    print(f"[vllm-worker] wrote {args.out}", flush=True)


def _load_problems(pool_path: Path, n_problems: int, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ln in pool_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    random.Random(int(seed) + 999).shuffle(rows)
    return rows[: int(n_problems)]


def _load_resume(rollouts_path: Path, progress_path: Path) -> tuple[int, list[dict[str, Any]]]:
    kept: list[dict[str, Any]] = []
    if rollouts_path.exists():
        kept = [json.loads(ln) for ln in rollouts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    start_idx = 0
    if progress_path.exists():
        try:
            prog = json.loads(progress_path.read_text(encoding="utf-8"))
            start_idx = int(prog.get("completed_problems", 0))
        except Exception:
            start_idx = 0
    elif kept:
        start_idx = max(int(r.get("problem_idx", -1)) for r in kept) + 1
    return start_idx, kept


def _flush(
    rollouts_path: Path,
    progress_path: Path,
    kept_rows: list[dict[str, Any]],
    completed_n: int,
    n_problems: int,
    seed: int,
    backup_dir: str,
    write_rows: bool,
) -> None:
    if write_rows:
        tmp_r = rollouts_path.with_suffix(".jsonl.tmp")
        tmp_r.write_text("".join(json.dumps(r) + "\n" for r in kept_rows), encoding="utf-8")
        os.replace(tmp_r, rollouts_path)
    tmp_p = progress_path.with_suffix(".json.tmp")
    tmp_p.write_text(
        json.dumps(
            {
                "completed_problems": int(completed_n),
                "n_problems": int(n_problems),
                "kept_total": len(kept_rows),
                "seed": int(seed),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(tmp_p, progress_path)
    if backup_dir:
        bd = Path(backup_dir)
        bd.mkdir(parents=True, exist_ok=True)
        if write_rows and rollouts_path.exists():
            shutil.copy2(rollouts_path, bd / rollouts_path.name)
        shutil.copy2(progress_path, bd / progress_path.name)


def _as_id_list(prompt_ids: Any) -> list[int]:
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = prompt_ids["input_ids"]
    elif isinstance(prompt_ids, dict) and "input_ids" in prompt_ids:
        prompt_ids = prompt_ids["input_ids"]
    if hasattr(prompt_ids, "tolist"):
        prompt_ids = prompt_ids.tolist()
    return [int(x) for x in list(prompt_ids)]


def _generate(
    *,
    vllm_python: str,
    model: str,
    adapter: str,
    passes: int,
    prompts: list[dict[str, Any]],
    n: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    stop_ids: list[int],
    work_dir: Path,
    gpu_memory_utilization: float,
    max_num_seqs: int,
    max_model_len: int,
    block_size: int,
    enforce_eager: bool,
) -> dict[str, list[dict[str, Any]]]:
    if not prompts:
        return {}
    jobs_p = work_dir / f"jobs_T{passes}.json"
    out_p = work_dir / f"gens_T{passes}.json"
    jobs_p.write_text(json.dumps({"prompts": prompts}), encoding="utf-8")
    cmd = [
        vllm_python,
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        "--model",
        model,
        "--jobs",
        str(jobs_p),
        "--out",
        str(out_p),
        "--n",
        str(n),
        "--max-new-tokens",
        str(max_new_tokens),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--stop-token-ids",
        ",".join(str(x) for x in stop_ids),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-model-len",
        str(max_model_len),
        "--block-size",
        str(block_size),
    ]
    if enforce_eager:
        cmd.append("--enforce-eager")
    print(f"[rlvr-vllm] spawning T={passes} worker ({len(prompts)} prompts x {n})", flush=True)
    subprocess.check_call(cmd, env=_worker_env(adapter, passes))
    return json.loads(out_p.read_text(encoding="utf-8"))


def run_collect() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="ai-sage/GigaChat4-37B-A4B-bf16")
    ap.add_argument("--stage1-ckpt", required=True)
    ap.add_argument("--rlvr-pool", required=True)
    ap.add_argument("--n-problems", type=int, default=32)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--frontier-k", type=int, default=2)
    ap.add_argument("--frontier-min-pass", type=float, default=0.0)
    ap.add_argument("--frontier-max-pass", type=float, default=0.50)
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--cot-compression-weight", type=float, default=0.15)
    ap.add_argument("--cot-min-chars", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--rollouts-file", required=True)
    ap.add_argument("--backup-dir", default="")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--vllm-python", default="/content/vllm_env/bin/python")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--block-size", type=int, default=4096)
    ap.add_argument("--enforce-eager", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from scripts.train_stage2_rlvr import (
        compute_rloo_advantages,
        grade_python_completion,
        is_in_loop_leverage_frontier,
    )

    problems = _load_problems(Path(args.rlvr_pool), args.n_problems, args.seed)
    print(f"[rlvr-vllm] Loaded {len(problems)} problems from {args.rlvr_pool}", flush=True)
    rollouts_path = Path(args.rollouts_file)
    rollouts_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = rollouts_path.with_name(f"{rollouts_path.stem}_progress.json")
    start_idx, kept_rows = _load_resume(rollouts_path, progress_path)
    print(
        f"[rlvr-vllm] resume at problem {start_idx + 1}/{len(problems)} ({len(kept_rows)} rollouts kept)",
        flush=True,
    )
    if start_idx >= len(problems):
        print("[rlvr-vllm] collection already complete", flush=True)
        return

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    eos_ids = set()
    if getattr(tok, "eos_token_id", None) is not None:
        eos_ids.add(int(tok.eos_token_id))
    if hasattr(tok, "get_added_vocab"):
        added = tok.get_added_vocab()
        for stop_str in ("<|message_sep|>\n\n", "<|message_sep|>", "<|eot_id|>", "<|im_end|>"):
            if stop_str in added:
                eos_ids.add(int(added[stop_str]))
    eos_ids.update((2, 128001))
    stop_ids = sorted(eos_ids)
    print(f"[rlvr-vllm] stop_ids={stop_ids}", flush=True)

    def _prompt_ids(pi: int) -> list[int]:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": problems[pi]["prompt"]}],
            add_generation_prompt=True,
            tokenize=True,
            reasoning=True,
        )
        return _as_id_list(ids)

    pending = list(range(start_idx, len(problems)))
    work = rollouts_path.parent / "_vllm_work"
    work.mkdir(parents=True, exist_ok=True)

    t1_prompts = [{"idx": pi, "ids": _prompt_ids(pi)} for pi in pending]
    t1_gens = _generate(
        vllm_python=args.vllm_python,
        model=args.model,
        adapter=args.stage1_ckpt,
        passes=1,
        prompts=t1_prompts,
        n=args.frontier_k,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stop_ids=stop_ids,
        work_dir=work,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        block_size=args.block_size,
        enforce_eager=args.enforce_eager,
    )

    survivors_by_t: dict[int, list[int]] = {2: [], 3: []}
    t1_pass_of: dict[int, int] = {}
    t1_think_of: dict[int, int] = {}
    for pi in pending:
        prob = problems[pi]
        t_code = str(prob.get("test_code") or prob.get("tests") or "")
        harness = str(prob.get("harness", "bugfix"))
        prefix_code = str(prob.get("prefix_code", ""))
        entry_point = str(prob.get("entry_point", ""))
        t1_pass = 0
        think_list: list[int] = []
        for sample in t1_gens[str(pi)]:
            gen_ids = sample["ids"]
            txt = tok.decode(gen_ids, skip_special_tokens=False)
            ok1, _, tc = grade_python_completion(
                txt,
                t_code,
                require_think=True,
                harness=harness,
                prefix_code=prefix_code,
                entry_point=entry_point,
            )
            t1_pass += int(ok1)
            if tc > 0:
                think_list.append(tc)
        t1_pass_of[pi] = t1_pass
        t1_think_of[pi] = int(sum(think_list) / len(think_list)) if think_list else 0
        rate = t1_pass / float(max(1, args.frontier_k))
        if not is_in_loop_leverage_frontier(
            rate, min_pass=args.frontier_min_pass, max_pass=args.frontier_max_pass
        ):
            print(
                f"[rlvr {pi + 1:2d}/{len(problems)}] SKIPPED outside frontier "
                f"(T1={t1_pass}/{args.frontier_k} rate={rate:.2f} not in "
                f"[{args.frontier_min_pass:.2f}, {args.frontier_max_pass:.2f}])",
                flush=True,
            )
            continue
        survivors_by_t[2 if (pi % 2 == 0) else 3].append(pi)

    deep_gens: dict[int, list[dict[str, Any]]] = {}
    for T_roll, idxs in survivors_by_t.items():
        if not idxs:
            continue
        got = _generate(
            vllm_python=args.vllm_python,
            model=args.model,
            adapter=args.stage1_ckpt,
            passes=T_roll,
            prompts=[{"idx": pi, "ids": _prompt_ids(pi)} for pi in idxs],
            n=args.group_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            stop_ids=stop_ids,
            work_dir=work,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            max_model_len=args.max_model_len,
            block_size=args.block_size,
            enforce_eager=args.enforce_eager,
        )
        for pi in idxs:
            deep_gens[pi] = got[str(pi)]

    for pi in pending:
        if pi not in deep_gens:
            _flush(
                rollouts_path,
                progress_path,
                kept_rows,
                pi + 1,
                len(problems),
                args.seed,
                args.backup_dir,
                write_rows=False,
            )
            continue
        prob = problems[pi]
        pids = _prompt_ids(pi)
        t_code = str(prob.get("test_code") or prob.get("tests") or "")
        harness = str(prob.get("harness", "bugfix"))
        prefix_code = str(prob.get("prefix_code", ""))
        entry_point = str(prob.get("entry_point", ""))
        T_roll = 2 if (pi % 2 == 0) else 3
        t1_pass = t1_pass_of[pi]
        t1_pass_rate = t1_pass / float(max(1, args.frontier_k))
        t1_mean_think = t1_think_of[pi]
        group: list[dict[str, Any]] = []
        for sample in deep_gens[pi]:
            gen_ids = sample["ids"]
            txt = tok.decode(gen_ids, skip_special_tokens=False)
            ok, reason, tc = grade_python_completion(
                txt,
                t_code,
                require_think=True,
                harness=harness,
                prefix_code=prefix_code,
                entry_point=entry_point,
            )
            group.append(
                {
                    "problem_idx": pi,
                    "T": T_roll,
                    "prompt_ids": list(pids),
                    "full_ids": list(pids) + list(gen_ids),
                    "passed": ok,
                    "reason": reason,
                    "finish_reason": sample.get("finish_reason", "length"),
                    "think_chars": tc,
                    "t1_pass_rate": round(t1_pass_rate, 3),
                    "t1_think_chars": t1_mean_think,
                    "require_think": True,
                }
            )
        compute_rloo_advantages(
            group,
            t1_passed=t1_pass > 0,
            t1_pass_rate=t1_pass_rate,
            t1_think_chars=t1_mean_think,
            cot_compression_weight=args.cot_compression_weight,
            cot_min_chars=args.cot_min_chars,
        )
        added = False
        if any(abs(g["advantage"]) > 1e-4 for g in group):
            kept_rows.extend(group)
            added = True
        _flush(
            rollouts_path,
            progress_path,
            kept_rows,
            pi + 1,
            len(problems),
            args.seed,
            args.backup_dir,
            write_rows=added,
        )
        g_pass = sum(int(g["passed"]) for g in group)
        print(
            f"[rlvr {pi + 1:2d}/{len(problems)}] T1={t1_pass}/{args.frontier_k} "
            f"T{T_roll}_pass={g_pass}/{args.group_size} kept_total={len(kept_rows)}",
            flush=True,
        )

    _flush(
        rollouts_path,
        progress_path,
        kept_rows,
        len(problems),
        len(problems),
        args.seed,
        args.backup_dir,
        write_rows=True,
    )
    print(f"[rlvr-vllm] collect done, kept={len(kept_rows)}", flush=True)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        run_worker()
    else:
        run_collect()
