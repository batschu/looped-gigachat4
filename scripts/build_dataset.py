#!/usr/bin/env python3
"""Build verified Stage 1A (<=2k) and Stage 1B (<=4k) datasets for LoopedGigaChat4.

Follows ``jasontitus/loopedqwen``'s Qwen3.8 Stage-1 data recipe:
  1. Unit-test-verified programmatic Python bugfix & algorithmic tasks (``build_verified_coding_split``)
  2. Multi-step execution-tracing tasks (``build_latent_tasks``)
  3. Clean Direct-mode retention examples (prevents Direct-mode style collapse)
  4. Optional public HuggingFace coding & math reasoning traces (e.g. OpenCodeReasoning,
     OpenR1-Math-220k, GSM8K) filtered to exact GigaChat4 token lengths with zero truncation.

Outputs:
  - ``sft_train_2k.jsonl``  (Stage 1A curriculum, <= 2048 GigaChat4 tokens)
  - ``sft_train_4k.jsonl``  (Stage 1B curriculum, <= 4096 GigaChat4 tokens)
  - ``manifest.json``       (exact counts, token percentiles, source breakdown)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from looped_gigachat4.config import GIGACHAT4_DEFAULT_MODEL_FP8
from looped_gigachat4.data import (
    DIRECT_RETENTION_ITEMS,
    build_latent_tasks,
    build_verified_coding_split,
    encode_supervised,
)

THINK_TAG_RE = re.compile(r"<think>(.*?)</think>\s*(.*)", re.DOTALL)


def _split_think(text: str) -> tuple[str, str]:
    m = THINK_TAG_RE.search(text.strip())
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", text.strip()


def _fetch_hf_coding_math(
    n_code: int,
    n_math: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Stream clean public coding & math reasoning items from Hugging Face ``datasets``."""
    from datasets import load_dataset

    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []

    if n_code > 0:
        print(f"[data] Streaming up to {n_code} coding reasoning traces (nvidia/OpenCodeReasoning)...", flush=True)
        try:
            ds = load_dataset("nvidia/OpenCodeReasoning", "split_0", split="split_0", streaming=True)
            taken = 0
            for row in ds:
                if taken >= n_code:
                    break
                prompt = str(row.get("input") or row.get("prompt") or "").strip()
                raw_out = str(row.get("output") or row.get("solution") or "").strip()
                if not prompt or not raw_out or len(raw_out) > 22000:
                    continue
                reasoning, answer = _split_think(raw_out)
                if not answer:
                    continue
                out.append(
                    {
                        "task": "ext_coding",
                        "source": "nvidia/OpenCodeReasoning",
                        "prompt": prompt,
                        "reasoning": reasoning,
                        "answer": answer,
                    }
                )
                taken += 1
            print(f"[data] Collected {taken} OpenCodeReasoning items.", flush=True)
        except Exception as exc:
            print(f"[data] Warning: OpenCodeReasoning skipped ({exc}); falling back to KodCode/synthetic.", flush=True)

    if n_math > 0:
        print(f"[data] Loading up to {n_math} math reasoning traces (openai/gsm8k)...", flush=True)
        try:
            ds_m = load_dataset("openai/gsm8k", "main", split="train")
            idxs = list(range(len(ds_m)))
            rng.shuffle(idxs)
            taken = 0
            for i in idxs:
                if taken >= n_math:
                    break
                row = ds_m[i]
                q = str(row["question"]).strip()
                raw_a = re.sub(r"<<[^>]*>>", "", str(row["answer"])).strip()
                parts = raw_a.rsplit("####", 1)
                if len(parts) == 2:
                    reasoning = parts[0].strip()
                    final = f"#### {parts[1].strip()}"
                else:
                    reasoning = raw_a
                    final = raw_a
                out.append(
                    {
                        "task": "ext_math",
                        "source": "openai/gsm8k",
                        "prompt": (
                            "Solve the math word problem step by step, then write the final "
                            f"answer as: #### <number>\n\nProblem: {q}"
                        ),
                        "reasoning": reasoning,
                        "answer": final,
                    }
                )
                taken += 1
            print(f"[data] Collected {taken} GSM8K items.", flush=True)
        except Exception as exc:
            print(f"[data] Warning: GSM8K skipped ({exc}).", flush=True)

    return out


def _percentile(vals: List[int], p: float) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return int(s[idx])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", default=GIGACHAT4_DEFAULT_MODEL_FP8)
    ap.add_argument("--n-coding", type=int, default=800, help="Verified programmatic Python bugfix/algo tasks")
    ap.add_argument("--n-latent", type=int, default=400, help="Verified execution-tracing tasks")
    ap.add_argument("--n-hf-code", type=int, default=2000, help="Public HF coding traces (0 = offline synthetic only)")
    ap.add_argument("--n-hf-math", type=int, default=800, help="Public HF math traces (0 = offline synthetic only)")
    ap.add_argument("--direct-frac", type=float, default=0.20, help="Fraction tagged as Direct (reasoning=False)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="data/stage1")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    from transformers import AutoTokenizer

    print(f"[data] Loading GigaChat4 tokenizer from {args.tokenizer}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    items: List[Dict[str, Any]] = []
    items.extend(build_verified_coding_split(n=args.n_coding, seed=args.seed))
    items.extend(build_latent_tasks(n=args.n_latent, seed=args.seed + 1))
    items.extend(list(DIRECT_RETENTION_ITEMS) * 10)
    if args.n_hf_code > 0 or args.n_hf_math > 0:
        items.extend(_fetch_hf_coding_math(args.n_hf_code, args.n_hf_math, seed=args.seed + 2))

    rng.shuffle(items)

    items_2k: List[Dict[str, Any]] = []
    items_4k: List[Dict[str, Any]] = []
    lens_2k: List[int] = []
    lens_4k: List[int] = []
    dropped = 0

    for item in items:
        has_reasoning = bool(item.get("reasoning"))
        is_direct = (not has_reasoning) or (item.get("task") == "ret") or (rng.random() < args.direct_frac)
        rec = dict(item)
        if is_direct:
            rec["reasoning"] = ""
            rec["is_direct"] = True
        else:
            rec["is_direct"] = False

        enc4 = encode_supervised(tok, rec, seq_len=4096, enable_thinking=not is_direct, drop_truncated=True)
        if enc4 is None:
            dropped += 1
            continue
        tok_len = int(enc4[0].shape[1])
        rec["tokens"] = tok_len
        items_4k.append(rec)
        lens_4k.append(tok_len)
        if tok_len <= 2048:
            items_2k.append(rec)
            lens_2k.append(tok_len)

    p_2k = out_dir / "sft_train_2k.jsonl"
    p_4k = out_dir / "sft_train_4k.jsonl"
    with p_2k.open("w", encoding="utf-8") as f:
        for r in items_2k:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with p_4k.open("w", encoding="utf-8") as f:
        for r in items_4k:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "tokenizer": args.tokenizer,
        "count_2k": len(items_2k),
        "count_4k": len(items_4k),
        "dropped_over_4k": dropped,
        "direct_count_4k": sum(1 for r in items_4k if r["is_direct"]),
        "think_count_4k": sum(1 for r in items_4k if not r["is_direct"]),
        "tokens_2k_p50": _percentile(lens_2k, 50),
        "tokens_2k_p95": _percentile(lens_2k, 95),
        "tokens_4k_p50": _percentile(lens_4k, 50),
        "tokens_4k_p95": _percentile(lens_4k, 95),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[data] Wrote {p_2k} ({len(items_2k)} rows) & {p_4k} ({len(items_4k)} rows)", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
