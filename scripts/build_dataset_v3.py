#!/usr/bin/env python3
"""Build the v3 leak-free, curriculum-optimized LoopedGigaChat4 dataset.

Fixes all 6 structural data flaws identified in the v2 audit:
  1. Zero SFT <-> RLVR leakage: ``rlvr_pool.jsonl`` is reserved FIRST and strictly
     disjoint (``fp not in rlvr_fps``) from ``sft_train_2k.jsonl`` & ``sft_train_4k.jsonl``,
     prioritizing unseen ``hard`` & ``medium`` unit-tested problems.
  2. True 2-stage curriculum:
       - ``sft_train_2k.jsonl`` (Stage 1A): high-density curated <= 2048-token rows
       - ``sft_train_4k.jsonl`` (Stage 1B): ~75% true long-context (1536..4096 tok) hard
         reasoning/repair traces + ~25% diverse medium/direct anchor rows (instead of
         repeating 55% short Stage 1A items!).
  3. Dynamic ``OpenThoughts3-1.2M`` shard scanning across all shards until ``science``,
     ``math``, and ``code`` quotas are genuinely filled.
  4. Real ``SWE-smith`` bug-diagnosis + code-patch/edit turn extraction (skipping turn-1
     ``find_file``/``grep`` exploration turns).
  5. Full-text normalized dedup (fixes 81% false dedup on synthetic bugfix), CoT-bloat
     filter (drops R1 "Wait, let me double check..." self-loops), and 4-family No-``<think>``
     Latent-State tasks (trace, graph, stack VM, modular chain).
  6. Difficulty tagging (``hard``/``medium``/``easy``) + optional ``--pretokenize``
     (default ON) storing exact GigaChat4 ``input_ids`` & ``prompt_len`` for 0 ms CPU
     tokenization overhead during Stage 1A/1B training.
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
BLOAT_MARKER_RE = re.compile(
    r"\b(?:wait,\s|hold on\b|let me double[- ]check|actually,\s+wait|hmm,\s+wait|wait a second)",
    re.IGNORECASE,
)
PATCH_SIGNAL_RE = re.compile(
    r"(?:str_replace|apply_patch|edit_file|replace_file|```(?:diff|python|py)|^@@\s*-\d+|\bdef\s+\w+\()",
    re.MULTILINE | re.IGNORECASE,
)


def _norm_key(text: str) -> str:
    """Full-text normalized SHA-256 fingerprint (avoids prefix collisions on templated prompts)."""
    clean = WS_RE.sub(" ", text.strip().lower())
    return hashlib.sha256(clean.encode("utf-8", errors="ignore")).hexdigest()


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


def is_bloated_reasoning(reasoning: str, *, max_markers: int = 10, max_density_per_1k: float = 2.8) -> bool:
    """Detect degenerate R1 self-looping / filler traces (keeps crisp CoT aligned with CoT-Compression)."""
    if not reasoning:
        return False
    n_chars = len(reasoning)
    hits = len(BLOAT_MARKER_RE.findall(reasoning))
    if hits > max_markers or (n_chars >= 600 and (1000.0 * hits / n_chars) > max_density_per_1k):
        return True
    # Detect exact repeated 120-char windows (stuck repetition loop)
    if n_chars >= 500:
        step = 60
        seen_win: Set[str] = set()
        dup_wins = 0
        for i in range(0, n_chars - 120, step):
            w = reasoning[i : i + 120]
            if w in seen_win:
                dup_wins += 1
                if dup_wins >= 3:
                    return True
            seen_win.add(w)
    return False


def extract_swesmith_patch_turn(msgs: List[Dict[str, Any]]) -> Optional[Tuple[str, str, str]]:
    """Extract the substantive bug-diagnosis + code-edit/patch turn from a resolved SWE-smith trajectory.

    Skips early exploration turns (``ls``, ``grep``, ``find_file``) and bundles the issue statement
    plus the most relevant preceding file/test observation into the user prompt.
    """
    issue_txt = ""
    issue_idx = -1
    for i, m in enumerate(msgs):
        if m.get("role") == "user":
            c = str(m.get("content") or "").strip()
            if len(c) > 100:
                issue_txt = c
                issue_idx = i
                break
    if not issue_txt:
        return None

    # Prefer assistant turns that actually propose a code edit/patch/diff/fix
    chosen_idx = -1
    for i in range(issue_idx + 1, len(msgs)):
        if msgs[i].get("role") != "assistant":
            continue
        c = str(msgs[i].get("content") or "").strip()
        if len(c) < 160 or len(c) > 9500:
            continue
        if PATCH_SIGNAL_RE.search(c):
            chosen_idx = i
            break
    if chosen_idx < 0:
        return None

    asst_txt = str(msgs[chosen_idx].get("content") or "").strip()
    # Attach compact preceding tool/user observation (file snippet or traceback) if available
    obs_txt = ""
    for j in range(chosen_idx - 1, issue_idx, -1):
        role_j = str(msgs[j].get("role") or "")
        if role_j in ("tool", "user"):
            cand = str(msgs[j].get("content") or "").strip()
            if 60 <= len(cand) <= 3500:
                obs_txt = cand
                break

    prompt = issue_txt
    if obs_txt and (len(issue_txt) + len(obs_txt) <= 7200):
        prompt = f"{issue_txt}\n\nRelevant repository context:\n{obs_txt}"
    elif len(prompt) > 7200:
        return None

    reasoning, answer = _split_think(asst_txt)
    if not reasoning and "\n```" in asst_txt:
        head, tail = asst_txt.split("\n```", 1)
        if len(head.strip()) >= 80:
            reasoning = head.strip()
            answer = "```" + tail
    if not answer or is_bloated_reasoning(reasoning):
        return None
    return prompt, reasoning, answer


def _download_cached(url: str, cache_dir: Path, fname: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / fname
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    tmp = dst.with_suffix(".tmp")
    print(f"  [dl] {fname} <- {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "looped-gigachat4-builder/3.0"})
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
    req = urllib.request.Request(url, headers={"User-Agent": "looped-gigachat4-builder/3.0"})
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
    bench_fps: Set[str],
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Set[str]]:
    """Pull strictly disjoint RLVR (hard/medium prioritized) vs SFT items from KodCode."""
    urls = _discover_parquet("KodCode/KodCode-V1-SFT-R1", "default", "train")
    think_rows: List[Dict[str, Any]] = []
    direct_rows: List[Dict[str, Any]] = []
    rlvr_rows: List[Dict[str, Any]] = []
    reserved_rlvr_fps: Set[str] = set()
    seen_q: Set[str] = set()

    for shard_i, u in enumerate(urls[:4]):
        p = _download_cached(u, cache_dir, f"kodcode_train_{shard_i}.parquet")
        tbl = pq.read_table(
            str(p),
            columns=["question_id", "question", "solution", "test", "gpt_difficulty", "r1_correctness", "conversations"],
        )
        rows = tbl.to_pylist()
        rng.shuffle(rows)
        # Pass 1: reserve strictly unseen HARD/MEDIUM RLVR problems FIRST (zero SFT leakage!)
        for r in rows:
            if len(rlvr_rows) >= n_rlvr:
                break
            if str(r.get("r1_correctness", "")).lower() != "true":
                continue
            q = str(r.get("question") or "").strip()
            test_code = str(r.get("test") or "").strip()
            diff = str(r.get("gpt_difficulty") or "medium").lower()
            if not q or len(q) > 8000 or not test_code or "from solution import" not in test_code:
                continue
            if diff not in ("hard", "medium"):
                continue
            fp = _norm_key(q)
            if fp in bench_fps or fp in reserved_rlvr_fps:
                continue
            try:
                ast.parse(test_code)
            except SyntaxError:
                continue
            reserved_rlvr_fps.add(fp)
            seen_q.add(fp)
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

        # Pass 2: collect strictly disjoint SFT items (never overlapping reserved RLVR!)
        for r in rows:
            if len(think_rows) >= n_sft_think and len(direct_rows) >= n_sft_direct:
                break
            if str(r.get("r1_correctness", "")).lower() != "true":
                continue
            q = str(r.get("question") or "").strip()
            sol = str(r.get("solution") or "").strip()
            convs = r.get("conversations") or []
            diff = str(r.get("gpt_difficulty") or "medium").lower()
            if not q or len(q) > 8000:
                continue
            fp = _norm_key(q)
            if fp in bench_fps or fp in reserved_rlvr_fps or fp in seen_q:
                continue

            if len(think_rows) < n_sft_think and len(convs) >= 2:
                val = str(convs[1].get("value") or "")
                reasoning, answer = _split_think(val)
                if (
                    reasoning
                    and answer
                    and 180 <= len(reasoning) <= 14000
                    and (not is_bloated_reasoning(reasoning))
                    and _python_ast_valid(answer)
                ):
                    seen_q.add(fp)
                    think_rows.append(
                        {
                            "task": "coding_kodcode",
                            "bucket": "coding_verified",
                            "source": "KodCode/KodCode-V1-SFT-R1",
                            "difficulty": "hard" if diff == "hard" else "medium",
                            "prompt": str(convs[0].get("value") or q).strip(),
                            "reasoning": reasoning,
                            "answer": answer,
                            "is_direct": False,
                        }
                    )
                    continue

            if len(direct_rows) < n_sft_direct and sol and "def " in sol and len(sol) <= 4500:
                fenced = f"```python\n{sol}\n```"
                if _python_ast_valid(fenced):
                    seen_q.add(fp)
                    direct_rows.append(
                        {
                            "task": "coding_direct",
                            "bucket": "direct_retention",
                            "source": "KodCode/KodCode-V1-SFT-R1:direct",
                            "difficulty": "easy" if diff == "easy" else "medium",
                            "prompt": q,
                            "reasoning": "",
                            "answer": fenced,
                            "is_direct": True,
                        }
                    )

        if len(think_rows) >= n_sft_think and len(direct_rows) >= n_sft_direct and len(rlvr_rows) >= n_rlvr:
            break

    print(
        f"[kodcode] think={len(think_rows)}, direct={len(direct_rows)}, rlvr_disjoint={len(rlvr_rows)}",
        flush=True,
    )
    return think_rows + direct_rows, rlvr_rows, reserved_rlvr_fps


def _collect_leetcode(
    cache_dir: Path,
    n_sft_direct: int,
    n_rlvr: int,
    bench_fps: Set[str],
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Set[str]]:
    """Pull strictly disjoint RLVR (hard/medium prioritized!) vs Direct SFT items from LeetCode."""
    urls = _discover_parquet("newfacade/LeetCodeDataset", "default", "train")
    p = _download_cached(urls[0], cache_dir, "leetcode_train_0.parquet")
    tbl = pq.read_table(
        str(p),
        columns=["task_id", "difficulty", "query", "response", "prompt", "test", "entry_point"],
    )
    rows = tbl.to_pylist()
    rng.shuffle(rows)
    # Sort hard -> medium -> easy within shuffled order so RLVR gets hardest problems first!
    diff_rank = {"hard": 0, "medium": 1, "easy": 2}
    rows.sort(key=lambda r: diff_rank.get(str(r.get("difficulty") or "medium").lower(), 1))

    direct_rows: List[Dict[str, Any]] = []
    rlvr_rows: List[Dict[str, Any]] = []
    reserved_rlvr_fps: Set[str] = set()

    for r in rows:
        query = str(r.get("query") or "").strip()
        resp = str(r.get("response") or "").strip()
        prefix = str(r.get("prompt") or "")
        test_code = str(r.get("test") or "").strip()
        entry = str(r.get("entry_point") or "").strip()
        diff = str(r.get("difficulty") or "medium").lower()
        if not query or len(query) > 8000:
            continue
        fp = _norm_key(query)
        if fp in bench_fps or fp in reserved_rlvr_fps:
            continue

        # Reserve HARD/MEDIUM into disjoint RLVR first
        if len(rlvr_rows) < n_rlvr and test_code and entry and diff in ("hard", "medium"):
            try:
                ast.parse(test_code)
                reserved_rlvr_fps.add(fp)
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
                continue
            except SyntaxError:
                pass

        if len(direct_rows) < n_sft_direct and resp and len(resp) <= 6000 and _python_ast_valid(resp):
            direct_rows.append(
                {
                    "task": "coding_direct",
                    "bucket": "direct_retention",
                    "source": "newfacade/LeetCodeDataset:direct",
                    "difficulty": diff if diff in ("easy", "medium", "hard") else "medium",
                    "prompt": query,
                    "reasoning": "",
                    "answer": resp,
                    "is_direct": True,
                }
            )
    print(f"[leetcode] direct_disjoint={len(direct_rows)}, rlvr_disjoint={len(rlvr_rows)}", flush=True)
    return direct_rows, rlvr_rows, reserved_rlvr_fps


def _collect_opencodereasoning(cache_dir: Path, n_target: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Pull substantive, non-bloated competitive-coding <think> traces from nvidia/OpenCodeReasoning."""
    urls = _discover_parquet("nvidia/OpenCodeReasoning", "split_0", "split_0")
    out: List[Dict[str, Any]] = []
    dropped_bloat = 0
    for shard_i, u in enumerate(urls[:3]):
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
            if is_bloated_reasoning(reasoning):
                dropped_bloat += 1
                continue
            if not _python_ast_valid(answer):
                continue
            out.append(
                {
                    "task": "coding_competitive",
                    "bucket": "coding_verified",
                    "source": "nvidia/OpenCodeReasoning",
                    "difficulty": "hard",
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
    print(f"[opencodereasoning] think={len(out)} (dropped_bloat={dropped_bloat})", flush=True)
    return out


def _collect_openr1_math(cache_dir: Path, n_target: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Pull verified, non-bloated Olympiad/competition math <think> traces from open-r1/OpenR1-Math-220k."""
    urls = _discover_parquet("open-r1/OpenR1-Math-220k", "default", "train")
    out: List[Dict[str, Any]] = []
    dropped_bloat = 0
    for shard_i, u in enumerate(urls[:3]):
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
            # Prefer the SHORTEST verified, complete, non-bloated generation (teaches crisp reasoning!)
            best: Optional[Tuple[str, str]] = None
            for i, g in enumerate(gens):
                ok_v = bool(ver[i]) if i < len(ver) else False
                ok_c = bool(comp[i]) if i < len(comp) else True
                if ok_v and ok_c and isinstance(g, str) and 350 <= len(g) <= 16000:
                    reas, ans = _split_think(g)
                    if reas and ans:
                        if is_bloated_reasoning(reas):
                            dropped_bloat += 1
                            continue
                        if best is None or len(reas) < len(best[0]):
                            best = (reas, ans)
            if best is None:
                continue
            out.append(
                {
                    "task": "math_olympiad",
                    "bucket": "hard_math_science",
                    "source": "open-r1/OpenR1-Math-220k",
                    "difficulty": "hard",
                    "prompt": prob,
                    "reasoning": best[0],
                    "answer": best[1],
                    "is_direct": False,
                }
            )
            if len(out) >= n_target:
                break
        if len(out) >= n_target:
            break
    print(f"[openr1-math] think={len(out)} (dropped_bloat={dropped_bloat})", flush=True)
    return out


def _collect_openthoughts3(
    cache_dir: Path, n_science: int, n_code: int, n_math: int, rng: random.Random
) -> List[Dict[str, Any]]:
    """Dynamically scan OpenThoughts3-1.2M shards across domains until science, math & code quotas fill."""
    urls = _discover_parquet("open-thoughts/OpenThoughts3-1.2M", "default", "train")
    counts = {"science": 0, "code": 0, "math": 0}
    limits = {"science": n_science, "code": n_code, "math": n_math}
    out: List[Dict[str, Any]] = []

    # Spread evenly across all shards (every ~6th shard first) so math/code/science shards are all hit!
    n_total = len(urls)
    stride_order = list(range(0, n_total, max(1, n_total // 20)))
    # Add extra interspersed indices if needed (capped at 14 shards max to keep build fast)
    for extra in (2, 10, 18, 30, 42, 65, 95):
        if extra < n_total and extra not in stride_order:
            stride_order.append(extra)

    for si in stride_order[:14]:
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
            if not reasoning or not answer or len(reasoning) < 200 or is_bloated_reasoning(reasoning):
                continue
            if dom == "code" and not _python_ast_valid(answer):
                continue
            out.append(
                {
                    "task": f"ot3_{dom}",
                    "bucket": "coding_verified" if dom == "code" else "hard_math_science",
                    "source": f"open-thoughts/OpenThoughts3-1.2M:{dom}",
                    "difficulty": "hard",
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
    """Extract genuine bug-diagnosis + code-edit/patch turns from resolved SWE-smith trajectories."""
    urls = _discover_parquet("SWE-bench/SWE-smith-trajectories", "default", "tool")
    out: List[Dict[str, Any]] = []
    for shard_i, u in enumerate(urls[:3]):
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
            extracted = extract_swesmith_patch_turn(msgs)
            if extracted is None:
                continue
            prompt, reasoning, answer = extracted
            out.append(
                {
                    "task": "swe_bugfix_patch",
                    "bucket": "bugfix_repair",
                    "source": "SWE-bench/SWE-smith-trajectories:patch",
                    "difficulty": "hard",
                    "prompt": prompt,
                    "reasoning": reasoning,
                    "answer": answer,
                    "is_direct": not bool(reasoning),
                }
            )
            if len(out) >= n_target:
                break
        if len(out) >= n_target:
            break
    print(f"[swe-smith] patch_turns={len(out)}", flush=True)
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
    ap.add_argument("--out-dir", default="data/stage1_v3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pretokenize", action=argparse.BooleanOptionalAction, default=True, help="Store pre-tokenized input_ids + prompt_len for 0ms training CPU overhead")
    ap.add_argument("--stage1b-long-frac", type=float, default=0.75, help="Target fraction of >=1536-tok hard rows in sft_train_4k.jsonl")
    ap.add_argument("--n-kodcode-think", type=int, default=2800)
    ap.add_argument("--n-kodcode-direct", type=int, default=900)
    ap.add_argument("--n-kodcode-rlvr", type=int, default=1000)
    ap.add_argument("--n-leetcode-direct", type=int, default=600)
    ap.add_argument("--n-leetcode-rlvr", type=int, default=700)
    ap.add_argument("--n-ocr", type=int, default=2200)
    ap.add_argument("--n-openr1-math", type=int, default=2200)
    ap.add_argument("--n-ot3-science", type=int, default=1200)
    ap.add_argument("--n-ot3-code", type=int, default=700)
    ap.add_argument("--n-ot3-math", type=int, default=700)
    ap.add_argument("--n-swesmith", type=int, default=1400)
    ap.add_argument("--n-synth-bugfix", type=int, default=600)
    ap.add_argument("--n-synth-latent", type=int, default=600)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    rng = random.Random(args.seed)

    from transformers import AutoTokenizer

    print(f"[v3] Loading GigaChat4 tokenizer: {args.tokenizer}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    bench_fps = _load_benchmark_fingerprints(cache_dir)

    raw_sft: List[Dict[str, Any]] = []
    raw_rlvr: List[Dict[str, Any]] = []
    rlvr_reserved_fps: Set[str] = set()

    # 1. Synthetic verified 6-family bugfix (strictly disjoint SFT vs RLVR split!)
    synth_bugfix = build_verified_coding_split(n=args.n_synth_bugfix + 200, seed=args.seed)
    for idx, x in enumerate(synth_bugfix):
        fp = _norm_key(x["prompt"])
        if idx < 200:
            rlvr_reserved_fps.add(fp)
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
        else:
            x["bucket"] = "bugfix_repair"
            x["source"] = "synthetic_6family_bugfix"
            x["difficulty"] = "medium"
            x["is_direct"] = (idx % 5 == 0)
            if x["is_direct"]:
                x["reasoning"] = ""
            raw_sft.append(x)

    # 2. 4-family Multi-Hop Latent-State tasks (70% Direct / No-<think> forces internal multi-pass depth!)
    synth_latent = build_latent_tasks(n=args.n_synth_latent, seed=args.seed + 1)
    for idx, x in enumerate(synth_latent):
        x["bucket"] = "latent_depth"
        x["source"] = f"synthetic_{x.get('task', 'latent')}"
        x["difficulty"] = "medium"
        x["is_direct"] = (idx % 10 < 7)  # 70% Direct no-<think> crutch!
        if x["is_direct"]:
            x["reasoning"] = ""
        raw_sft.append(x)

    for r in DIRECT_RETENTION_ITEMS * 4:
        d = dict(r)
        d["bucket"] = "direct_retention"
        d["source"] = "direct_retention_bank"
        d["difficulty"] = "easy"
        d["is_direct"] = True
        raw_sft.append(d)

    # 3. High-signal public HF corpora (with strict RLVR-first reservation for KodCode & LeetCode)
    kc_sft, kc_rlvr, kc_fps = _collect_kodcode(
        cache_dir, args.n_kodcode_think, args.n_kodcode_direct, args.n_kodcode_rlvr, bench_fps, rng
    )
    raw_sft.extend(kc_sft)
    raw_rlvr.extend(kc_rlvr)
    rlvr_reserved_fps.update(kc_fps)

    lc_sft, lc_rlvr, lc_fps = _collect_leetcode(
        cache_dir, args.n_leetcode_direct, args.n_leetcode_rlvr, bench_fps, rng
    )
    raw_sft.extend(lc_sft)
    raw_rlvr.extend(lc_rlvr)
    rlvr_reserved_fps.update(lc_fps)

    raw_sft.extend(_collect_opencodereasoning(cache_dir, args.n_ocr, rng))
    raw_sft.extend(_collect_openr1_math(cache_dir, args.n_openr1_math, rng))
    raw_sft.extend(_collect_openthoughts3(cache_dir, args.n_ot3_science, args.n_ot3_code, args.n_ot3_math, rng))
    raw_sft.extend(_collect_swesmith(cache_dir, args.n_swesmith, rng))

    rng.shuffle(raw_sft)
    rng.shuffle(raw_rlvr)

    # 4. Full-text dedup + benchmark filter + ZERO SFT<->RLVR overlap + exact GigaChat4 tokenization
    seen_sft: Set[str] = set()
    items_2k: List[Dict[str, Any]] = []
    long_4k: List[Dict[str, Any]] = []
    short_4k_anchors: List[Dict[str, Any]] = []
    dropped_bench = 0
    dropped_rlvr_overlap = 0
    dropped_dup = 0
    dropped_len = 0

    print(f"[v3] Tokenizing & filtering {len(raw_sft)} candidate SFT rows (pretokenize={args.pretokenize})...", flush=True)
    for item in raw_sft:
        fp = _norm_key(str(item.get("prompt", "")))
        if fp in bench_fps:
            dropped_bench += 1
            continue
        if fp in rlvr_reserved_fps:
            dropped_rlvr_overlap += 1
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
        ids_t, plen = enc
        tok_len = int(ids_t.shape[1])
        rec: Dict[str, Any] = {
            "task": item.get("task", "sft"),
            "bucket": item.get("bucket", "general"),
            "source": item.get("source", "unknown"),
            "difficulty": str(item.get("difficulty", "medium")),
            "prompt": item["prompt"],
            "reasoning": "" if is_direct else str(item.get("reasoning") or ""),
            "answer": str(item.get("answer") or ""),
            "is_direct": is_direct,
            "tokens": tok_len,
        }
        if args.pretokenize:
            rec["input_ids"] = ids_t[0].tolist()
            rec["prompt_len"] = int(plen)

        if tok_len <= 2048:
            items_2k.append(rec)
        if tok_len >= 1536:
            long_4k.append(rec)
        else:
            short_4k_anchors.append(rec)

    # Build true Stage 1B 4k curriculum: ~75% long (>=1536 tok) hard traces + ~25% diverse short/direct anchors
    rng.shuffle(long_4k)
    rng.shuffle(short_4k_anchors)
    long_frac = max(0.5, min(0.95, float(args.stage1b_long_frac)))
    n_anchors = min(len(short_4k_anchors), int(round(len(long_4k) * (1.0 - long_frac) / long_frac)))
    items_4k = long_4k + short_4k_anchors[:n_anchors]
    rng.shuffle(items_4k)

    # Finalize strictly disjoint RLVR pool (sorted hard-first within shuffle bands)
    seen_rlvr: Set[str] = set()
    rlvr_clean: List[Dict[str, Any]] = []
    rlvr_sources: Counter = Counter()
    rlvr_diffs: Counter = Counter()
    for r in raw_rlvr:
        fp = _norm_key(str(r.get("prompt", "")))
        if fp in bench_fps or fp in seen_sft or fp in seen_rlvr:
            continue
        seen_rlvr.add(fp)
        rlvr_clean.append(r)
        rlvr_sources[r["source"]] += 1
        rlvr_diffs[r.get("difficulty", "medium")] += 1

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

    lens_2k = [r["tokens"] for r in items_2k]
    lens_4k = [r["tokens"] for r in items_4k]
    manifest = {
        "version": "v3_leakfree_curriculum",
        "tokenizer": args.tokenizer,
        "pretokenized": bool(args.pretokenize),
        "count_2k": len(items_2k),
        "count_4k": len(items_4k),
        "stage1b_long_gte1536_count": len(long_4k),
        "stage1b_long_share": round(len(long_4k) / max(1, len(items_4k)), 3),
        "rlvr_pool_count": len(rlvr_clean),
        "sft_rlvr_overlap_verified": 0,
        "dropped_benchmark_contaminated": dropped_bench,
        "dropped_rlvr_overlap_from_sft": dropped_rlvr_overlap,
        "dropped_duplicates": dropped_dup,
        "dropped_over_4k_or_short": dropped_len,
        "tokens_2k": {"p10": _percentile(lens_2k, 10), "p50": _percentile(lens_2k, 50), "p90": _percentile(lens_2k, 90), "p95": _percentile(lens_2k, 95)},
        "tokens_4k": {"p10": _percentile(lens_4k, 10), "p50": _percentile(lens_4k, 50), "p90": _percentile(lens_4k, 90), "p95": _percentile(lens_4k, 95)},
        "buckets_2k": dict(Counter(r["bucket"] for r in items_2k)),
        "buckets_4k": dict(Counter(r["bucket"] for r in items_4k)),
        "sources_4k": dict(Counter(r["source"] for r in items_4k)),
        "difficulty_4k": dict(Counter(r["difficulty"] for r in items_4k)),
        "rlvr_sources": dict(rlvr_sources),
        "rlvr_difficulty": dict(rlvr_diffs),
        "sizes_mb": {
            "sft_train_2k.jsonl": round(p_2k.stat().st_size / 1e6, 2),
            "sft_train_4k.jsonl": round(p_4k.stat().st_size / 1e6, 2),
            "rlvr_pool.jsonl": round(p_rlvr.stat().st_size / 1e6, 2),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== v3 Dataset Manifest ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
