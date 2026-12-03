#!/usr/bin/env python3
"""Build the curated v2 LoopedGigaChat4 SFT & Stage-2 RLVR dataset (~10k SFT + ~2k RLVR).

Matches the full ``jasontitus/loopedqwen`` v3 + ``Looped-Qwen3.8-Flash-Next`` 4-bucket recipe:
  Bucket 1 (~20%): Real-world bugfix & software repair
      - SWE-bench/SWE-smith-trajectories (resolved=True repo-repair turns)
      - 6 unit-test-verified programmatic Python bugfix families
  Bucket 2 (~35%): Verified coding & competitive algorithms
      - KodCode/KodCode-V1-SFT-R1 (r1_correctness=True, medium/hard prioritized)
      - nvidia/OpenCodeReasoning (split_0 hard competitive programming traces)
      - newfacade/LeetCodeDataset (train split clean Direct + explanation solutions)
  Bucket 3 (~25%): Hard Olympiad Math & Graduate Science reasoning
      - open-r1/OpenR1-Math-220k (correctness_math_verify=True & complete)
      - open-thoughts/OpenThoughts3-1.2M (science + math + code hard traces)
  Bucket 4 (~20%): Multi-step latent execution tracing & clean Direct retention
      - Stateful trace + conditional graph traversal tasks
      - Clean docstring-preserving Direct coding responses (KodCode/LeetCode/retention)

Quality gates:
  - Python ``ast.parse`` check on all fenced Python code blocks in coding SFT answers.
  - Normalized prompt deduplication across all sources (plus optional benchmark dedup).
  - Exact ``ai-sage/GigaChat4-37B-A4B`` tokenization (``reasoning=True/False``,
    ``<think>=128014``, ``</think>=128015``) with zero mid-``<think>`` truncation.
  - Emits:
      * ``sft_train_2k.jsonl`` (Stage 1A curriculum, <= 2048 GigaChat4 tokens)
      * ``sft_train_4k.jsonl`` (Stage 1B curriculum, <= 4096 GigaChat4 tokens)
      * ``rlvr_pool.jsonl``    (~2,000 executable Python unit-test problems for Stage 2 RLVR)
      * ``manifest.json``      (exact bucket/source counts, token percentiles, filter stats)
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pyarrow.parquet as pq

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
PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
WS_RE = re.compile(r"\s+")


def _norm_key(text: str) -> str:
    clean = WS_RE.sub(" ", text.strip().lower())
    return hashlib.sha256(clean[:400].encode("utf-8", errors="ignore")).hexdigest()


def _split_think(text: str) -> Tuple[str, str]:
    m = THINK_TAG_RE.search(text.strip())
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", text.strip()


def _python_ast_valid(answer: str) -> bool:
    """Verify every fenced Python block in ``answer`` parses cleanly with ``ast.parse``."""
    blocks = PY_FENCE_RE.findall(answer)
    if not blocks:
        return True
    for blk in blocks:
        code = blk.strip()
        if not code:
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            return False
    return True


def _download_cached(url: str, cache_dir: Path, fname: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / fname
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    tmp = dst.with_suffix(".tmp")
    print(f"  [dl] {fname} <- {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "looped-gigachat4-builder/2.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dst)
    return dst


def _discover_parquet(repo_id: str, config: str, split: str) -> List[str]:
    url = f"https://huggingface.co/api/datasets/{repo_id}/parquet/{config}/{split}"
    req = urllib.request.Request(url, headers={"User-Agent": "looped-gigachat4-builder/2.0"})
    urls = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    if isinstance(urls, list):
        return [str(u) for u in urls]
    raise RuntimeError(f"Unexpected parquet API response for {repo_id}/{config}/{split}")


def _load_benchmark_fingerprints(cache_dir: Path) -> Set[str]:
    """Fetch canonical public benchmark prompts (HumanEval+, MBPP+, GSM8K-test) for zero-contamination dedup."""
    fps: Set[str] = set()
    sources = [
        ("evalplus/humanevalplus", "default", "test", "prompt"),
        ("evalplus/mbppplus", "default", "test", "prompt"),
        ("openai/gsm8k", "main", "test", "question"),
    ]
    for repo, cfg, sp, col in sources:
        try:
            urls = _discover_parquet(repo, cfg, sp)
            p = _download_cached(urls[0], cache_dir, f"bench_{repo.replace('/', '_')}.parquet")
            tbl = pq.read_table(str(p), columns=[col])
            for val in tbl[col].to_pylist():
                if val:
                    fps.add(_norm_key(str(val)))
        except Exception as exc:
            print(f"  [dedup] Note: benchmark {repo} skipped ({exc})", flush=True)
    print(f"[dedup] Loaded {len(fps)} benchmark prompt fingerprints.", flush=True)
    return fps


def _collect_kodcode(
    cache_dir: Path,
    n_sft_think: int,
    n_sft_direct: int,
    n_rlvr: int,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Pull verified R1 coding traces, clean Direct solutions, and unit-tested RLVR items from KodCode."""
    urls = _discover_parquet("KodCode/KodCode-V1-SFT-R1", "default", "train")
    think_rows: List[Dict[str, Any]] = []
    direct_rows: List[Dict[str, Any]] = []
    rlvr_rows: List[Dict[str, Any]] = []

    for shard_i, u in enumerate(urls[:3]):
        p = _download_cached(u, cache_dir, f"kodcode_train_{shard_i}.parquet")
        tbl = pq.read_table(
            str(p),
            columns=["question_id", "question", "solution", "test", "gpt_difficulty", "r1_correctness", "conversations"],
        )
        rows = tbl.to_pylist()
        rng.shuffle(rows)
        for r in rows:
            if str(r.get("r1_correctness", "")).lower() != "true":
                continue
            q = str(r.get("question") or "").strip()
            test_code = str(r.get("test") or "").strip()
            sol = str(r.get("solution") or "").strip()
            convs = r.get("conversations") or []
            diff = str(r.get("gpt_difficulty") or "medium").lower()
            if not q or len(q) > 8000:
                continue

            # RLVR unit-tested pool (prefer medium/hard with valid Python test syntax)
            if len(rlvr_rows) < n_rlvr and test_code and "from solution import" in test_code:
                if diff in ("medium", "hard") or len(rlvr_rows) < n_rlvr // 4:
                    try:
                        ast.parse(test_code)
                        rlvr_rows.append(
                            {
                                "id": f"kodcode:{r.get('question_id', len(rlvr_rows))}",
                                "source": "KodCode/KodCode-V1-SFT-R1",
                                "harness": "kodcode",
                                "difficulty": diff,
                                "prompt": (
                                    f"{q}\n\nProvide a complete, correct Python implementation "
                                    "inside a single ```python``` code block."
                                ),
                                "test_code": test_code,
                                "prefix_code": "",
                                "entry_point": "",
                            }
                        )
                    except SyntaxError:
                        pass

            # SFT <think> trace
            if len(think_rows) < n_sft_think and len(convs) >= 2:
                val = str(convs[1].get("value") or "")
                reasoning, answer = _split_think(val)
                if reasoning and answer and 180 <= len(reasoning) <= 14000 and _python_ast_valid(answer):
                    think_rows.append(
                        {
                            "task": "coding_kodcode",
                            "bucket": "coding_verified",
                            "source": "KodCode/KodCode-V1-SFT-R1",
                            "prompt": str(convs[0].get("value") or q).strip(),
                            "reasoning": reasoning,
                            "answer": answer,
                            "is_direct": False,
                        }
                    )

            # Clean Direct-mode solution (preserves docstrings & clean formatting)
            if len(direct_rows) < n_sft_direct and sol and "def " in sol and len(sol) <= 4500:
                fenced = f"```python\n{sol}\n```"
                if _python_ast_valid(fenced):
                    direct_rows.append(
                        {
                            "task": "coding_direct",
                            "bucket": "direct_retention",
                            "source": "KodCode/KodCode-V1-SFT-R1:direct",
                            "prompt": q,
                            "reasoning": "",
                            "answer": fenced,
                            "is_direct": True,
                        }
                    )

            if len(think_rows) >= n_sft_think and len(direct_rows) >= n_sft_direct and len(rlvr_rows) >= n_rlvr:
                break
        if len(think_rows) >= n_sft_think and len(direct_rows) >= n_sft_direct and len(rlvr_rows) >= n_rlvr:
            break

    print(
        f"[kodcode] think={len(think_rows)}, direct={len(direct_rows)}, rlvr={len(rlvr_rows)}",
        flush=True,
    )
    return think_rows + direct_rows, rlvr_rows


def _collect_leetcode(
    cache_dir: Path,
    n_sft_direct: int,
    n_rlvr: int,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Pull real LeetCode unit-tested problems (train split ONLY!) for RLVR + Direct SFT."""
    urls = _discover_parquet("newfacade/LeetCodeDataset", "default", "train")
    p = _download_cached(urls[0], cache_dir, "leetcode_train_0.parquet")
    tbl = pq.read_table(
        str(p),
        columns=["task_id", "difficulty", "query", "response", "prompt", "test", "entry_point"],
    )
    rows = tbl.to_pylist()
    rng.shuffle(rows)

    direct_rows: List[Dict[str, Any]] = []
    rlvr_rows: List[Dict[str, Any]] = []
    for r in rows:
        query = str(r.get("query") or "").strip()
        resp = str(r.get("response") or "").strip()
        prefix = str(r.get("prompt") or "")
        test_code = str(r.get("test") or "").strip()
        entry = str(r.get("entry_point") or "").strip()
        diff = str(r.get("difficulty") or "Medium").lower()
        if not query or len(query) > 8000:
            continue

        if len(rlvr_rows) < n_rlvr and test_code and entry:
            if diff in ("medium", "hard") or len(rlvr_rows) < n_rlvr // 5:
                try:
                    ast.parse(test_code)
                    rlvr_rows.append(
                        {
                            "id": f"leetcode:{r.get('task_id', len(rlvr_rows))}",
                            "source": "newfacade/LeetCodeDataset",
                            "harness": "leetcode",
                            "difficulty": diff,
                            "prompt": query,
                            "test_code": test_code,
                            "prefix_code": prefix,
                            "entry_point": entry,
                        }
                    )
                except SyntaxError:
                    pass

        if len(direct_rows) < n_sft_direct and resp and len(resp) <= 6000 and _python_ast_valid(resp):
            direct_rows.append(
                {
                    "task": "coding_direct",
                    "bucket": "direct_retention",
                    "source": "newfacade/LeetCodeDataset:direct",
                    "prompt": query,
                    "reasoning": "",
                    "answer": resp,
                    "is_direct": True,
                }
            )
    print(f"[leetcode] direct={len(direct_rows)}, rlvr={len(rlvr_rows)}", flush=True)
    return direct_rows, rlvr_rows


def _collect_opencodereasoning(cache_dir: Path, n_target: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Pull substantive competitive-coding <think> traces from nvidia/OpenCodeReasoning."""
    urls = _discover_parquet("nvidia/OpenCodeReasoning", "split_0", "split_0")
    out: List[Dict[str, Any]] = []
    for shard_i, u in enumerate(urls[:2]):
        p = _download_cached(u, cache_dir, f"opencodereasoning_s0_{shard_i}.parquet")
        tbl = pq.read_table(str(p), columns=["input", "output"])
        rows = tbl.to_pylist()
        rng.shuffle(rows)
        for r in rows:
            prompt = str(r.get("input") or "").strip()
            raw = str(r.get("output") or "").strip()
            if not prompt or not raw or len(raw) > 18000 or len(prompt) > 6000:
                continue
            reasoning, answer = _split_think(raw)
            if not reasoning or not answer or len(reasoning) < 250:
                continue
            if not _python_ast_valid(answer):
                continue
            out.append(
                {
                    "task": "coding_competitive",
                    "bucket": "coding_verified",
                    "source": "nvidia/OpenCodeReasoning",
                    "prompt": prompt,
                    "reasoning": reasoning,
                    "answer": answer,
                    "is_direct": False,
                }
            )
            if len(out) >= n_target:
                break
        if len(out) >= n_target:
            break
    print(f"[opencodereasoning] think={len(out)}", flush=True)
    return out


def _collect_openr1_math(cache_dir: Path, n_target: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Pull verified Olympiad/competition math <think> traces from open-r1/OpenR1-Math-220k."""
    urls = _discover_parquet("open-r1/OpenR1-Math-220k", "default", "train")
    out: List[Dict[str, Any]] = []
    for shard_i, u in enumerate(urls[:2]):
        p = _download_cached(u, cache_dir, f"openr1_math_{shard_i}.parquet")
        tbl = pq.read_table(
            str(p), columns=["problem", "generations", "correctness_math_verify", "is_reasoning_complete"]
        )
        rows = tbl.to_pylist()
        rng.shuffle(rows)
        for r in rows:
            prob = str(r.get("problem") or "").strip()
            gens = r.get("generations") or []
            ver = r.get("correctness_math_verify") or []
            comp = r.get("is_reasoning_complete") or []
            if not prob or len(prob) > 4000:
                continue
            chosen = None
            for i, g in enumerate(gens):
                ok_v = bool(ver[i]) if i < len(ver) else False
                ok_c = bool(comp[i]) if i < len(comp) else True
                if ok_v and ok_c and isinstance(g, str) and 400 <= len(g) <= 16000:
                    chosen = g
                    break
            if not chosen:
                continue
            reasoning, answer = _split_think(chosen)
            if not reasoning or not answer:
                continue
            out.append(
                {
                    "task": "math_olympiad",
                    "bucket": "hard_math_science",
                    "source": "open-r1/OpenR1-Math-220k",
                    "prompt": prob,
                    "reasoning": reasoning,
                    "answer": answer,
                    "is_direct": False,
                }
            )
            if len(out) >= n_target:
                break
        if len(out) >= n_target:
            break
    print(f"[openr1-math] think={len(out)}", flush=True)
    return out


def _collect_openthoughts3(
    cache_dir: Path, n_science: int, n_code: int, n_math: int, rng: random.Random
) -> List[Dict[str, Any]]:
    """Pull graduate science (GPQA-style) + hard code/math traces from OpenThoughts3-1.2M."""
    urls = _discover_parquet("open-thoughts/OpenThoughts3-1.2M", "default", "train")
    counts = {"science": 0, "code": 0, "math": 0}
    limits = {"science": n_science, "code": n_code, "math": n_math}
    out: List[Dict[str, Any]] = []

    # Sample spread-out shards across the 120 shards so science/code/math domains are all hit
    pick_indices = [0, 25, 55, 85, 110]
    for si in pick_indices:
        if si >= len(urls):
            continue
        if all(counts[k] >= limits[k] for k in limits):
            break
        p = _download_cached(urls[si], cache_dir, f"openthoughts3_s{si}.parquet")
        tbl = pq.read_table(str(p), columns=["domain", "conversations"])
        rows = tbl.to_pylist()
        rng.shuffle(rows)
        for r in rows:
            dom = str(r.get("domain") or "").lower()
            if dom not in limits or counts[dom] >= limits[dom]:
                continue
            convs = r.get("conversations") or []
            if len(convs) < 2:
                continue
            prompt = str(convs[0].get("value") or "").strip()
            raw = str(convs[1].get("value") or "").strip()
            if not prompt or not raw or len(prompt) > 6000 or len(raw) > 16000:
                continue
            reasoning, answer = _split_think(raw)
            if not reasoning or not answer or len(reasoning) < 200:
                continue
            if dom == "code" and not _python_ast_valid(answer):
                continue
            out.append(
                {
                    "task": f"ot3_{dom}",
                    "bucket": "coding_verified" if dom == "code" else "hard_math_science",
                    "source": f"open-thoughts/OpenThoughts3-1.2M:{dom}",
                    "prompt": prompt,
                    "reasoning": reasoning,
                    "answer": answer,
                    "is_direct": False,
                }
            )
            counts[dom] += 1
    print(f"[openthoughts3] {counts}", flush=True)
    return out


def _collect_swesmith(cache_dir: Path, n_target: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Extract resolved multi-step repo bug-localization/repair examples from SWE-smith."""
    urls = _discover_parquet("SWE-bench/SWE-smith-trajectories", "default", "tool")
    out: List[Dict[str, Any]] = []
    for shard_i, u in enumerate(urls[:2]):
        p = _download_cached(u, cache_dir, f"swesmith_tool_{shard_i}.parquet")
        tbl = pq.read_table(str(p), columns=["messages", "resolved", "instance_id"])
        rows = tbl.to_pylist()
        rng.shuffle(rows)
        for r in rows:
            if not r.get("resolved"):
                continue
            raw_msgs = r.get("messages")
            try:
                msgs = json.loads(raw_msgs) if isinstance(raw_msgs, str) else list(raw_msgs)
            except Exception:
                continue
            if not isinstance(msgs, list) or len(msgs) < 3:
                continue
            # Extract clean user problem statement + first substantive assistant reasoning/action
            user_txt = ""
            asst_txt = ""
            for m in msgs:
                role = m.get("role", "")
                content = str(m.get("content") or "").strip()
                if role == "user" and not user_txt and len(content) > 100:
                    user_txt = content
                elif role == "assistant" and user_txt and len(content) > 150:
                    asst_txt = content
                    break
            if not user_txt or not asst_txt or len(user_txt) > 7000 or len(asst_txt) > 9000:
                continue
            # Treat assistant analysis + command/patch as structured reasoning + answer
            reasoning, answer = _split_think(asst_txt)
            if not reasoning and "\n```" in asst_txt:
                head, tail = asst_txt.split("\n```", 1)
                if len(head.strip()) >= 80:
                    reasoning = head.strip()
                    answer = "```" + tail
            if not answer:
                continue
            out.append(
                {
                    "task": "swe_bugfix",
                    "bucket": "bugfix_repair",
                    "source": "SWE-bench/SWE-smith-trajectories",
                    "prompt": user_txt,
                    "reasoning": reasoning,
                    "answer": answer,
                    "is_direct": not bool(reasoning),
                }
            )
            if len(out) >= n_target:
                break
        if len(out) >= n_target:
            break
    print(f"[swe-smith] resolved_turns={len(out)}", flush=True)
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
    ap.add_argument("--cache-dir", default=".cache/hf_parquets")
    ap.add_argument("--out-dir", default="data/stage1_v2")
    ap.add_argument("--seed", type=int, default=42)
    # Target counts (balanced to yield ~9,000-10,000 curated <=4k SFT rows & ~2,000 RLVR tasks)
    ap.add_argument("--n-kodcode-think", type=int, default=2800)
    ap.add_argument("--n-kodcode-direct", type=int, default=900)
    ap.add_argument("--n-kodcode-rlvr", type=int, default=1000)
    ap.add_argument("--n-leetcode-direct", type=int, default=700)
    ap.add_argument("--n-leetcode-rlvr", type=int, default=700)
    ap.add_argument("--n-ocr", type=int, default=2200)
    ap.add_argument("--n-openr1-math", type=int, default=2200)
    ap.add_argument("--n-ot3-science", type=int, default=1500)
    ap.add_argument("--n-ot3-code", type=int, default=700)
    ap.add_argument("--n-ot3-math", type=int, default=700)
    ap.add_argument("--n-swesmith", type=int, default=1400)
    ap.add_argument("--n-synth-bugfix", type=int, default=600)
    ap.add_argument("--n-synth-latent", type=int, default=400)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    rng = random.Random(args.seed)

    from transformers import AutoTokenizer

    print(f"[v2] Loading GigaChat4 tokenizer: {args.tokenizer}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    bench_fps = _load_benchmark_fingerprints(cache_dir)

    raw_sft: List[Dict[str, Any]] = []
    raw_rlvr: List[Dict[str, Any]] = []

    # 1. Synthetic verified 6-family bugfix + 2-family latent + Direct retention
    synth_bugfix = build_verified_coding_split(n=args.n_synth_bugfix, seed=args.seed)
    for idx, x in enumerate(synth_bugfix):
        x["bucket"] = "bugfix_repair"
        x["source"] = "synthetic_6family_bugfix"
        x["is_direct"] = (idx % 5 == 0)
        if x["is_direct"]:
            x["reasoning"] = ""
        raw_sft.append(x)
        if idx < 300:
            raw_rlvr.append(
                {
                    "id": f"synth_bugfix:{idx}",
                    "source": "synthetic_6family_bugfix",
                    "harness": "bugfix",
                    "difficulty": "medium",
                    "prompt": x["prompt"],
                    "test_code": x["tests"],
                    "prefix_code": "",
                    "entry_point": x.get("entry_fn", ""),
                }
            )

    synth_latent = build_latent_tasks(n=args.n_synth_latent, seed=args.seed + 1)
    for idx, x in enumerate(synth_latent):
        x["bucket"] = "direct_retention"
        x["source"] = "synthetic_latent_trace"
        x["is_direct"] = (idx % 2 == 0)  # 50% Direct / 50% <think> removes <think> crutch!
        if x["is_direct"]:
            x["reasoning"] = ""
        raw_sft.append(x)

    for r in DIRECT_RETENTION_ITEMS * 8:
        d = dict(r)
        d["bucket"] = "direct_retention"
        d["source"] = "direct_retention_bank"
        d["is_direct"] = True
        raw_sft.append(d)

    # 2. High-signal public HF corpora
    kc_sft, kc_rlvr = _collect_kodcode(cache_dir, args.n_kodcode_think, args.n_kodcode_direct, args.n_kodcode_rlvr, rng)
    raw_sft.extend(kc_sft)
    raw_rlvr.extend(kc_rlvr)

    lc_sft, lc_rlvr = _collect_leetcode(cache_dir, args.n_leetcode_direct, args.n_leetcode_rlvr, rng)
    raw_sft.extend(lc_sft)
    raw_rlvr.extend(lc_rlvr)

    raw_sft.extend(_collect_opencodereasoning(cache_dir, args.n_ocr, rng))
    raw_sft.extend(_collect_openr1_math(cache_dir, args.n_openr1_math, rng))
    raw_sft.extend(_collect_openthoughts3(cache_dir, args.n_ot3_science, args.n_ot3_code, args.n_ot3_math, rng))
    raw_sft.extend(_collect_swesmith(cache_dir, args.n_swesmith, rng))

    rng.shuffle(raw_sft)
    rng.shuffle(raw_rlvr)

    # 3. Deduplicate (including zero-contamination benchmark filter) + exact GigaChat4 tokenization
    seen_sft: Set[str] = set()
    items_2k: List[Dict[str, Any]] = []
    items_4k: List[Dict[str, Any]] = []
    lens_2k: List[int] = []
    lens_4k: List[int] = []
    dropped_bench = 0
    dropped_dup = 0
    dropped_len = 0
    bucket_counts_4k: Counter = Counter()
    source_counts_4k: Counter = Counter()

    print(f"[v2] Tokenizing & filtering {len(raw_sft)} candidate SFT rows with GigaChat4 tokenizer...", flush=True)
    for item in raw_sft:
        fp = _norm_key(str(item.get("prompt", "")))
        if fp in bench_fps:
            dropped_bench += 1
            continue
        if fp in seen_sft and item.get("source") != "direct_retention_bank":
            dropped_dup += 1
            continue
        seen_sft.add(fp)

        is_direct = bool(item.get("is_direct", False)) or (not bool(item.get("reasoning")))
        enc = encode_supervised(tok, item, seq_len=4096, enable_thinking=not is_direct, drop_truncated=True)
        if enc is None:
            dropped_len += 1
            continue
        tok_len = int(enc[0].shape[1])
        rec = {
            "task": item.get("task", "sft"),
            "bucket": item.get("bucket", "general"),
            "source": item.get("source", "unknown"),
            "prompt": item["prompt"],
            "reasoning": "" if is_direct else str(item.get("reasoning") or ""),
            "answer": str(item.get("answer") or ""),
            "is_direct": is_direct,
            "tokens": tok_len,
        }
        items_4k.append(rec)
        lens_4k.append(tok_len)
        bucket_counts_4k[rec["bucket"]] += 1
        source_counts_4k[rec["source"]] += 1
        if tok_len <= 2048:
            items_2k.append(rec)
            lens_2k.append(tok_len)

    # Deduplicate RLVR pool against benchmarks + self
    seen_rlvr: Set[str] = set()
    rlvr_clean: List[Dict[str, Any]] = []
    rlvr_sources: Counter = Counter()
    for r in raw_rlvr:
        fp = _norm_key(str(r.get("prompt", "")))
        if fp in bench_fps or fp in seen_rlvr:
            continue
        seen_rlvr.add(fp)
        rlvr_clean.append(r)
        rlvr_sources[r["source"]] += 1

    # Write final JSONLs
    p_2k = out_dir / "sft_train_2k.jsonl"
    p_4k = out_dir / "sft_train_4k.jsonl"
    p_rlvr = out_dir / "rlvr_pool.jsonl"

    with p_2k.open("w", encoding="utf-8") as f:
        for r in items_2k:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with p_4k.open("w", encoding="utf-8") as f:
        for r in items_4k:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with p_rlvr.open("w", encoding="utf-8") as f:
        for r in rlvr_clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "version": "v2_curated",
        "tokenizer": args.tokenizer,
        "count_2k": len(items_2k),
        "count_4k": len(items_4k),
        "rlvr_pool_count": len(rlvr_clean),
        "direct_count_4k": sum(1 for r in items_4k if r["is_direct"]),
        "think_count_4k": sum(1 for r in items_4k if not r["is_direct"]),
        "dropped_benchmark_contaminated": dropped_bench,
        "dropped_duplicates": dropped_dup,
        "dropped_over_4k_or_short": dropped_len,
        "tokens_2k": {"p10": _percentile(lens_2k, 10), "p50": _percentile(lens_2k, 50), "p90": _percentile(lens_2k, 90), "p95": _percentile(lens_2k, 95)},
        "tokens_4k": {"p10": _percentile(lens_4k, 10), "p50": _percentile(lens_4k, 50), "p90": _percentile(lens_4k, 90), "p95": _percentile(lens_4k, 95)},
        "buckets_4k": dict(bucket_counts_4k),
        "sources_4k": dict(source_counts_4k),
        "rlvr_sources": dict(rlvr_sources),
        "sizes_mb": {
            "sft_train_2k.jsonl": round(p_2k.stat().st_size / 1e6, 2),
            "sft_train_4k.jsonl": round(p_4k.stat().st_size / 1e6, 2),
            "rlvr_pool.jsonl": round(p_rlvr.stat().st_size / 1e6, 2),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== v2 Dataset Manifest ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
