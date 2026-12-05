#!/usr/bin/env python3
"""Official GigaChat4 benchmarks through the vLLM LoopedGigaChat4 plugin.

Same items and graders as scripts/eval_official_benchmarks.py. One process per T.
Batched like the Qwen Colab harness (``--batch-size 4``, ``--max-num-seqs 4``).
Reasoning budget defaults to 262144 new tokens (a cap, not a target length);
``--max-model-len`` must fit prompt + that cap. HaltingHead and LoopSpec stay
on the PyTorch harness.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_official_benchmarks import (  # noqa: E402
    OFFICIAL_GIGACHAT4_REF,
    grade_aime_completion,
    grade_gpqa_completion,
    grade_livecodebench_completion,
    load_official_benchmark,
)
from scripts.eval_looped import _compute_paired_vs_baseline  # noqa: E402


def _paired_row(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Official JSONL uses ``ok`` / ``toks``. The PyTorch pairing helper expects ``passed`` / ``tokens``."""
    return {
        "passed": bool(rec.get("passed", rec.get("ok"))),
        "tokens": int(rec.get("tokens", rec.get("toks", 0))),
    }


def _grade(bench: str, raw: str, item: Dict[str, Any], lcb_max_tests: int) -> tuple[bool, str, str]:
    if bench == "aime2025":
        ok, pred, reason, _ = grade_aime_completion(raw, item["answer"])
        return ok, pred, reason
    if bench == "gpqa_diamond":
        ok, pred, reason, _ = grade_gpqa_completion(raw, item["answer"])
        return ok, pred, reason
    ok, reason, _ = grade_livecodebench_completion(
        raw,
        item.get("test_cases") or [],
        starter_code=item.get("starter_code", ""),
        func_name=item.get("func_name") or "",
        max_tests=lcb_max_tests,
    )
    return ok, "", reason


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="ai-sage/GigaChat4-37B-A4B-bf16")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--passes", default="1,2,3")
    ap.add_argument("--modes", default="reasoning,instant")
    ap.add_argument("--benchmarks", default="aime2025,gpqa_diamond,livecodebench")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit-aime", type=int, default=30)
    ap.add_argument("--limit-gpqa", type=int, default=60)
    ap.add_argument("--limit-lcb", type=int, default=40)
    ap.add_argument("--lcb-max-tests", type=int, default=20)
    ap.add_argument("--max-new-tokens-reasoning", type=int, default=262144)
    ap.add_argument("--max-new-tokens-instant", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    ap.add_argument("--max-model-len", type=int, default=266240, help="Must fit prompt + --max-new-tokens-reasoning")
    ap.add_argument("--block-size", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()
    print(
        f"[official-vllm] adapter={args.adapter} "
        f"reasoning={args.max_new_tokens_reasoning} instant={args.max_new_tokens_instant} "
        f"max_model_len={args.max_model_len} gpu_util={args.gpu_memory_utilization} "
        f"batch={args.batch_size} lcb={args.limit_lcb}",
        flush=True,
    )

    os.environ["VLLM_LOOPED_CKPT"] = str(Path(args.adapter).resolve())
    os.environ["VLLM_LOOPED_OVERRIDE_GIGACHAT4"] = "1"
    os.environ["VLLM_PLUGINS"] = "looped_gigachat4"
    os.environ.setdefault("VLLM_LOOPED_DENSE_MLA", "1")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    if args.cache_dir:
        os.environ.setdefault("HF_HOME", str(args.cache_dir))

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, cache_dir=args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scoreboard_path = out_dir / "official_scoreboard_vllm.json"
    scoreboard: Dict[str, Any] = (
        json.loads(scoreboard_path.read_text(encoding="utf-8")) if scoreboard_path.exists() else {}
    )

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    passes = [int(x) for x in args.passes.split(",") if x.strip()]
    limits = {"aime2025": args.limit_aime, "gpqa_diamond": args.limit_gpqa, "livecodebench": args.limit_lcb}

    bench_items: Dict[str, List[Dict[str, Any]]] = {
        b: load_official_benchmark(
            b, limit=limits.get(b, 0), lcb_max_tests=args.lcb_max_tests, cache_dir=args.cache_dir
        )
        for b in benches
    }
    t1_cache: Dict[str, List[Dict[str, Any]]] = {}

    for T in passes:
        os.environ["VLLM_LOOPED_NUM_PASSES"] = str(T)
        omega = 0.15 if T >= 2 else 0.0
        os.environ["VLLM_LOOPED_CD_OMEGA"] = "0.15" if T >= 2 else "0.0"
        tag = f"T{T}" + ("_cd0.15_adapt" if T >= 2 else "")

        t0_eng = time.time()
        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            trust_remote_code=True,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=max(args.max_num_seqs, args.batch_size),
            block_size=int(args.block_size),
            hf_overrides={"architectures": ["LoopedGigaChat4ForCausalLM"]},
        )
        load_s = time.time() - t0_eng
        print(f"[vllm] T={T} ({tag}) engine ready in {load_s:.1f}s (ref 6.8 tok/s PyTorch)", flush=True)

        try:
            for bench in benches:
                items = bench_items[bench]
                for mode in modes:
                    use_reasoning = mode == "reasoning"
                    max_toks = args.max_new_tokens_reasoning if use_reasoning else args.max_new_tokens_instant
                    bkey = f"{bench}_{mode}"
                    log_p = out_dir / f"{bkey}_{tag}_vllm.jsonl"

                    done: Dict[int, Dict[str, Any]] = {}
                    if log_p.exists():
                        for line in log_p.read_text(encoding="utf-8").splitlines():
                            if line.strip():
                                try:
                                    rec = json.loads(line)
                                    done[int(rec["idx"])] = rec
                                except Exception:
                                    continue

                    pending_indices = [i for i in range(len(items)) if i not in done]
                    gen_toks = 0
                    gen_s = 0.0

                    with log_p.open("a", encoding="utf-8") as fh:
                        bs = max(1, int(args.batch_size))
                        for start in range(0, len(pending_indices), bs):
                            chunk_ids = pending_indices[start : start + bs]
                            prompts = [
                                tok.apply_chat_template(
                                    [{"role": "user", "content": items[idx]["prompt"]}],
                                    add_generation_prompt=True,
                                    tokenize=False,
                                    reasoning=use_reasoning,
                                )
                                for idx in chunk_ids
                            ]
                            room = min(len(tok.encode(p, add_special_tokens=False)) for p in prompts)
                            n_out = max(1, min(max_toks, int(args.max_model_len) - room - 1))
                            params = SamplingParams(temperature=0.0, max_tokens=n_out)
                            t0 = time.time()
                            outs = llm.generate(prompts, params, use_tqdm=False)
                            dt = time.time() - t0
                            per_dt = dt / max(1, len(chunk_ids))

                            for idx, out in zip(chunk_ids, outs):
                                text = out.outputs[0].text
                                ntok = len(out.outputs[0].token_ids)
                                ok, pred, reason = _grade(bench, text, items[idx], args.lcb_max_tests)
                                rec = {
                                    "idx": idx,
                                    "id": items[idx].get("id", str(idx)),
                                    "ok": bool(ok),
                                    "pred": pred,
                                    "reason": reason,
                                    "toks": ntok,
                                    "sec": per_dt,
                                }
                                fh.write(json.dumps(rec) + "\n")
                                fh.flush()
                                done[idx] = rec
                                gen_toks += ntok
                                gen_s += per_dt
                                if (len(done) % 5 == 0) or (len(done) == len(items)):
                                    cur_ok = sum(int(r["ok"]) for r in done.values())
                                    tps = gen_toks / max(gen_s, 1e-6)
                                    print(
                                        f"[{bkey} {tag}] {len(done)}/{len(items)} "
                                        f"acc={cur_ok}/{len(done)} ({100 * cur_ok / len(done):.1f}%) "
                                        f"tok/s={tps:.1f}",
                                        flush=True,
                                    )

                    per_item = [done[i] for i in range(len(items))]
                    n_ok = sum(int(r["ok"]) for r in per_item)
                    tot_toks = sum(int(r.get("toks", 0)) for r in per_item)
                    tot_sec = sum(float(r.get("sec", 0.0)) for r in per_item)
                    run_summary: Dict[str, Any] = {
                        "T": T,
                        "omega": omega,
                        "acc": n_ok / max(1, len(per_item)),
                        "correct": n_ok,
                        "total": len(per_item),
                        "avg_tokens": tot_toks / max(1, len(per_item)),
                        "tok_per_s": tot_toks / max(tot_sec, 1e-6),
                        "official_ref": OFFICIAL_GIGACHAT4_REF.get(bench, {}).get(mode),
                        "backend": "vllm_looped_gigachat4",
                        "engine_load_s": load_s,
                        "notes": "fixed T; no HaltingHead; no LoopSpec",
                    }
                    if T == 1:
                        t1_cache[bkey] = per_item
                    elif bkey in t1_cache:
                        run_summary["paired_vs_T1"] = _compute_paired_vs_baseline(
                            [_paired_row(r) for r in per_item],
                            [_paired_row(r) for r in t1_cache[bkey]],
                        )

                    scoreboard.setdefault(bkey, {"n_items": len(items), "max_new_tokens": max_toks, "runs": {}})
                    scoreboard[bkey]["runs"][tag] = run_summary
                    scoreboard_path.write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")
                    print(
                        f"=== DONE {bkey} {tag}: {n_ok}/{len(per_item)} ({100 * run_summary['acc']:.1f}%) "
                        f"avg_tok={run_summary['avg_tokens']:.1f} tok/s={run_summary['tok_per_s']:.1f} ===",
                        flush=True,
                    )
        finally:
            del llm
            gc.collect()
            try:
                import torch as _torch

                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
            except Exception:
                pass

    print(json.dumps(scoreboard, indent=2), flush=True)


if __name__ == "__main__":
    main()
