#!/usr/bin/env python3
"""Official GigaChat 4 Model-Card Benchmark Harness (Paired T=1 vs Looped T>=2).

Evaluates ``LoopedGigaChat4`` directly on the same official public benchmarks reported on
the ``ai-sage/GigaChat4-37B-A4B`` Hugging Face model card:
  - ``aime2025``       : ``math-ai/aime25`` (30 problems; official GigaChat4: 39.0% Instant / 88.0% Reasoning)
  - ``gpqa_diamond``   : ``fingertap/GPQA-Diamond`` (198 STEM MCQs; official: 55.0% Instant / 70.0% Reasoning)
  - ``livecodebench``  : ``livecodebench/code_generation_lite`` v6 ``test6.jsonl`` (official: 52.0% Instant / 85.0% Reasoning)

Features:
  - Single 37B model load across all selected benchmarks, modes (``instant``, ``reasoning``),
    and depths (``T=1`` baseline, ``T=2/3 LoopSpec + Adaptive LoopCD``, and post-hoc ``HaltingHead``)
  - Crash-safe per-item incremental JSONL resume on disk / Google Drive
  - Exact paired ``+wins / -losses / net_gain`` and ``tok_delta_pct_vs_T1`` metrics alongside
    official GigaChat 4 37B reference scores
"""

from __future__ import annotations

import argparse
import base64
import json
import pickle
import re
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from looped_gigachat4.config import GIGACHAT4_DEFAULT_MODEL_BF16, GigaChat4LoopConfig
from looped_gigachat4.model import LoopedGigaChat4, load_gigachat4_base
from looped_gigachat4.modules import HaltingHead
from scripts.eval_looped import _compute_paired_vs_baseline
from scripts.train_stage2_rlvr import extract_python_code

OFFICIAL_GIGACHAT4_REF: Dict[str, Dict[str, float]] = {
    "aime2025": {"reasoning": 88.0, "instant": 39.0},
    "gpqa_diamond": {"reasoning": 70.0, "instant": 55.0},
    "livecodebench": {"reasoning": 85.0, "instant": 52.0},
}


# ---------------------------------------------------------------------------
# Answer stripping & exact graders
# ---------------------------------------------------------------------------

def _strip_think_and_specials(raw_text: str) -> Tuple[str, int]:
    """Return ``(visible_answer_text, think_chars)`` with GigaChat4 turn terminators stripped."""
    think_chars = 0
    if "</think>" in raw_text:
        head, _, body = raw_text.rpartition("</think>")
        think_chars = len(head.replace("<think>", "").strip())
    else:
        body = raw_text.replace("<think>", "")
    for sep in ("<|message_sep|>\n\n", "<|message_sep|>", "</s>", "<|im_end|>", "<|eot_id|>"):
        body = body.replace(sep, "")
    return body.strip(), think_chars


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content of the last ``\\boxed{...}`` expression (supporting nested braces)."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def grade_aime_completion(raw_text: str, gold_answer: str) -> Tuple[bool, str, str, int]:
    """Grade an AIME integer answer (0..999). Returns ``(passed, pred, reason, think_chars)``."""
    body, think_c = _strip_think_and_specials(raw_text)
    gold_clean = re.sub(r"[^0-9\-]", "", str(gold_answer).strip())
    try:
        gold_int = int(gold_clean)
    except Exception:
        gold_int = None

    pred_raw = _extract_last_boxed(body)
    if pred_raw is None:
        m = re.search(
            r"(?:final\s+answer|the\s+answer\s+is|answer\s*:)\s*\$?\\?(?:boxed\{)?\s*([0-9][0-9,\s]*)",
            body,
            re.IGNORECASE,
        )
        if m:
            pred_raw = m.group(1)
    if pred_raw is None:
        nums = re.findall(r"(?<![A-Za-z0-9_])([0-9]{1,4})(?![A-Za-z0-9_])", body[-400:])
        pred_raw = nums[-1] if nums else ""

    pred_clean = re.sub(r"[^0-9\-]", "", str(pred_raw).strip())
    if not pred_clean:
        return False, "", "no_answer", think_c
    try:
        pred_int = int(pred_clean)
        ok = (gold_int is not None) and (pred_int == gold_int)
        return ok, str(pred_int), ("ok" if ok else "wrong_answer"), think_c
    except Exception:
        ok = pred_clean == gold_clean
        return ok, pred_clean, ("ok" if ok else "wrong_answer"), think_c


def grade_gpqa_completion(raw_text: str, gold_letter: str) -> Tuple[bool, str, str, int]:
    """Grade a GPQA Diamond A/B/C/D multiple-choice answer."""
    body, think_c = _strip_think_and_specials(raw_text)
    gold = str(gold_letter).strip().upper()[:1]

    pred = ""
    boxed = _extract_last_boxed(body)
    if boxed:
        m = re.search(r"\b([A-D])\b", boxed.upper())
        if m:
            pred = m.group(1)
        elif boxed.strip().upper()[:1] in ("A", "B", "C", "D"):
            pred = boxed.strip().upper()[:1]

    if not pred:
        pats = [
            r"(?:final\s+answer|correct\s+answer|correct\s+option|the\s+answer)\s*(?:is|:)\s*\*?\*?\(?([A-Da-d])\)?\*?\*?",
            r"\banswer\s*[:=]\s*\*?\*?\(?([A-Da-d])\)?\*?\*?",
            r"\*\*([A-Da-d])\*\*",
            r"(?:^|\n)\s*\(?([A-Da-d])\)?[.)]?\s*$",
        ]
        for pat in pats:
            matches = re.findall(pat, body, re.IGNORECASE)
            if matches:
                pred = matches[-1].upper()
                break

    if not pred:
        tail_m = re.findall(r"\b([A-D])\b", body[-120:])
        if tail_m:
            pred = tail_m[-1].upper()

    if not pred:
        return False, "", "no_choice", think_c
    ok = pred == gold
    return ok, pred, ("ok" if ok else "wrong_choice"), think_c


def _decode_lcb_test_cases(raw_field: Any) -> List[Dict[str, Any]]:
    if not raw_field:
        return []
    if isinstance(raw_field, list):
        return raw_field
    s = str(raw_field)
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    try:
        dec = pickle.loads(zlib.decompress(base64.b64decode(s.encode("utf-8"))))
        parsed = json.loads(dec) if isinstance(dec, (str, bytes)) else dec
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    return []


def _norm_stdout(s: str) -> List[str]:
    return [line.strip() for line in s.strip().splitlines() if line.strip() != ""]


def grade_livecodebench_completion(
    raw_text: str,
    test_cases: List[Dict[str, Any]],
    *,
    starter_code: str = "",
    func_name: str = "",
    max_tests: int = 20,
    timeout_s: float = 4.0,
) -> Tuple[bool, str, int]:
    """Grade one LiveCodeBench solution against official stdin or functional test cases."""
    body, think_c = _strip_think_and_specials(raw_text)
    code = extract_python_code(body)
    if not code or len(code) < 4:
        return False, "empty_code", think_c

    selected = test_cases if max_tests <= 0 else test_cases[:max_tests]
    if not selected:
        return False, "no_tests", think_c

    first_type = str(selected[0].get("testtype", "stdin")).lower()
    prelude = (
        "from typing import *\n"
        "from collections import *\n"
        "from itertools import *\n"
        "from functools import *\n"
        "from bisect import *\n"
        "from heapq import *\n"
        "import math, sys, re, string, collections, itertools, functools, bisect, heapq\n"
        "sys.setrecursionlimit(100000)\n\n"
    )

    with tempfile.TemporaryDirectory(prefix="gc4_lcb_") as td:
        td_p = Path(td)
        if first_type == "functional" and func_name:
            sol_p = td_p / "solution.py"
            sol_p.write_text(prelude + code + "\n", encoding="utf-8")
            tests_json = json.dumps(selected)
            runner = (
                "import json, sys\n"
                "sys.path.insert(0, '.')\n"
                "import solution as _sol\n"
                f"_fname = {func_name!r}\n"
                "if hasattr(_sol, 'Solution') and hasattr(_sol.Solution, _fname):\n"
                "    _fn = getattr(_sol.Solution(), _fname)\n"
                "elif hasattr(_sol, _fname):\n"
                "    _fn = getattr(_sol, _fname)\n"
                "else:\n"
                "    raise AttributeError(f'Missing entry point {_fname}')\n"
                f"_tcs = json.loads({tests_json!r})\n"
                "for _i, _tc in enumerate(_tcs):\n"
                "    _args = [json.loads(line) for line in _tc['input'].splitlines() if line.strip() != '']\n"
                "    _exp = json.loads(_tc['output'])\n"
                "    _got = _fn(*_args)\n"
                "    if isinstance(_got, tuple) and isinstance(_exp, list):\n"
                "        _got = list(_got)\n"
                "    if _got != _exp:\n"
                "        raise AssertionError(f'Case {_i}: got {_got!r}, expected {_exp!r}')\n"
            )
            run_p = td_p / "run_func.py"
            run_p.write_text(runner, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(run_p)],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=max(timeout_s * 2.0, 8.0),
                )
                return (proc.returncode == 0), ("ok" if proc.returncode == 0 else "assert_fail"), think_c
            except subprocess.TimeoutExpired:
                return False, "timeout", think_c
            except Exception as exc:
                return False, str(exc)[:80], think_c
        else:
            sol_p = td_p / "main.py"
            sol_p.write_text(prelude + code + "\n", encoding="utf-8")
            for idx, tc in enumerate(selected):
                try:
                    proc = subprocess.run(
                        [sys.executable, "-I", str(sol_p)],
                        input=str(tc.get("input", "")),
                        cwd=td,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                    )
                except subprocess.TimeoutExpired:
                    return False, f"timeout_tc{idx}", think_c
                except Exception as exc:
                    return False, str(exc)[:80], think_c
                if proc.returncode != 0:
                    return False, f"runtime_err_tc{idx}", think_c
                if _norm_stdout(proc.stdout) != _norm_stdout(str(tc.get("output", ""))):
                    return False, f"wrong_out_tc{idx}", think_c
            return True, "ok", think_c


# ---------------------------------------------------------------------------
# Official Hugging Face dataset loaders
# ---------------------------------------------------------------------------

def load_official_benchmark(
    name: str,
    *,
    limit: int = 0,
    lcb_max_tests: int = 20,
    cache_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Download and parse an official public GigaChat 4 benchmark from Hugging Face Hub."""
    from huggingface_hub import hf_hub_download

    dl_kw: Dict[str, Any] = {"repo_type": "dataset"}
    if cache_dir:
        dl_kw["cache_dir"] = cache_dir

    items: List[Dict[str, Any]] = []
    if name == "aime2025":
        fp = hf_hub_download(repo_id="math-ai/aime25", filename="test.jsonl", **dl_kw)
        for idx, line in enumerate(Path(fp).read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = (
                "Solve the following AIME mathematics problem. "
                "The final answer is always an integer from 0 to 999. "
                "Put your final integer answer inside \\boxed{}.\n\n"
                f"{row['problem']}"
            )
            items.append({"id": str(row.get("id", idx)), "prompt": prompt, "answer": str(row["answer"])})
    elif name == "gpqa_diamond":
        import pyarrow.parquet as pq

        fp = hf_hub_download(repo_id="fingertap/GPQA-Diamond", filename="test/gpqa_diamond.parquet", **dl_kw)
        tbl = pq.read_table(fp)
        for idx in range(tbl.num_rows):
            q = str(tbl["question"][idx].as_py())
            ans = str(tbl["answer"][idx].as_py()).strip().upper()[:1]
            prompt = (
                "Answer the following graduate-level multiple-choice question. "
                "Provide your final choice letter (A, B, C, or D) inside \\boxed{}.\n\n"
                f"{q}"
            )
            items.append({"id": f"gpqa_{idx}", "prompt": prompt, "answer": ans})
    elif name == "livecodebench":
        fp = hf_hub_download(repo_id="livecodebench/code_generation_lite", filename="test6.jsonl", **dl_kw)
        for idx, line in enumerate(Path(fp).read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            pub = _decode_lcb_test_cases(row.get("public_test_cases"))
            priv = _decode_lcb_test_cases(row.get("private_test_cases"))
            all_tcs = pub + priv
            if not all_tcs:
                continue
            meta = {}
            try:
                meta = json.loads(row.get("metadata") or "{}")
            except Exception:
                meta = {}
            starter = str(row.get("starter_code") or "").strip()
            func_name = str(meta.get("func_name") or "")
            if starter:
                fmt_instr = (
                    "Complete the following Python starter code inside a single ```python ... ``` code block:\n\n"
                    f"```python\n{starter}\n```"
                )
            else:
                fmt_instr = (
                    "Write a complete standalone Python 3 program that reads from standard input (stdin) "
                    "and writes the answer to standard output (stdout), enclosed in a single ```python ... ``` code block."
                )
            prompt = (
                f"Problem: {row.get('question_title', '')}\n\n"
                f"{row.get('question_content', '')}\n\n"
                f"{fmt_instr}"
            )
            items.append(
                {
                    "id": str(row.get("question_id", idx)),
                    "difficulty": str(row.get("difficulty", "")),
                    "platform": str(row.get("platform", "")),
                    "prompt": prompt,
                    "test_cases": all_tcs[:lcb_max_tests] if lcb_max_tests > 0 else all_tcs,
                    "starter_code": starter,
                    "func_name": func_name,
                }
            )
    else:
        raise ValueError(f"Unsupported official benchmark: {name!r}")

    if limit > 0:
        items = items[:limit]
    print(f"[bench] Loaded {len(items)} official items for '{name}'", flush=True)
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=GIGACHAT4_DEFAULT_MODEL_BF16)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "auto"])
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--compile-gated-norm", action="store_true")
    ap.add_argument("--adapter", required=True, help="Path to trained ckpt_final.safetensors")
    ap.add_argument("--halting-head", default=None, help="Optional path to halting_head.safetensors")
    ap.add_argument("--halt-threshold", type=float, default=0.70)
    ap.add_argument("--router-entropy-threshold", type=float, default=0.45)
    ap.add_argument(
        "--benchmarks",
        default="aime2025,gpqa_diamond,livecodebench",
        help="Comma-separated official benchmarks: aime2025,gpqa_diamond,livecodebench",
    )
    ap.add_argument(
        "--modes",
        default="reasoning",
        help="Comma-separated GigaChat4 chat modes: reasoning,instant",
    )
    ap.add_argument("--passes", default="1,2,3", help="Comma-separated pass counts (e.g. 1,2,3 or 1,3)")
    ap.add_argument("--loopspec", action="store_true", default=True)
    ap.add_argument("--no-loopspec", dest="loopspec", action="store_false")
    ap.add_argument("--draft-k", type=int, default=4)
    ap.add_argument("--loop-cd-omega", type=float, default=0.15)
    ap.add_argument("--loop-cd-adaptive", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--also-adaptive-halt", action="store_true", default=True)
    ap.add_argument("--no-also-adaptive-halt", dest="also_adaptive_halt", action="store_false")
    ap.add_argument("--limit-aime", type=int, default=30, help="Max AIME 2025 problems (30 = full official set)")
    ap.add_argument("--limit-gpqa", type=int, default=60, help="Max GPQA Diamond problems (0 or 198 = full set)")
    ap.add_argument("--limit-lcb", type=int, default=40, help="Max LiveCodeBench v6 problems (0 = full set)")
    ap.add_argument("--lcb-max-tests", type=int, default=20, help="Max test cases per LiveCodeBench problem (0 = all)")
    ap.add_argument("--max-new-tokens-reasoning", type=int, default=3072)
    ap.add_argument("--max-new-tokens-instant", type=int, default=768)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out-dir", required=True, help="Output directory for scoreboards & incremental resume JSONLs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_list = [b.strip().lower() for b in args.benchmarks.split(",") if b.strip()]
    mode_list = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    pass_list = [int(x.strip()) for x in args.passes.split(",") if x.strip()]

    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta_p = Path(args.adapter).with_suffix(".json")
    cfg = GigaChat4LoopConfig.from_dict(json.loads(meta_p.read_text(encoding="utf-8"))["loop_config"]) if meta_p.exists() else GigaChat4LoopConfig()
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
        vram_headroom_gb=4.0,
    )
    model = LoopedGigaChat4(base, cfg)
    model.load_adapters(args.adapter, strict=False)
    model.eval()

    h_head: Optional[HaltingHead] = None
    if args.halting_head and Path(args.halting_head).exists():
        h_head = HaltingHead.load_checkpoint(args.halting_head, device=device)
        print(f"[bench] Loaded HaltingHead -> {args.halting_head}", flush=True)

    eos_ids = set(LoopedGigaChat4._resolve_eos_ids(None, model.config))
    if getattr(tok, "eos_token_id", None) is not None:
        eos_ids.add(int(tok.eos_token_id))
    if hasattr(tok, "get_added_vocab"):
        added = tok.get_added_vocab()
        for stop_str in ("<|message_sep|>\n\n", "<|message_sep|>", "<|eot_id|>", "<|im_end|>"):
            if stop_str in added:
                eos_ids.add(int(added[stop_str]))
    eos_list = sorted(eos_ids)
    print(f"[bench] Ready | stop_ids={eos_list} | loop_cd_adaptive={eff_cd_adapt}", flush=True)

    configs: List[Tuple[int, str]] = []
    for T in pass_list:
        if args.loopspec and T >= 2:
            configs.append((T, "loopspec"))
        else:
            configs.append((T, "standard"))
    if args.also_adaptive_halt and max(pass_list) >= 2:
        configs.append((max(pass_list), "adaptive"))

    limits = {
        "aime2025": args.limit_aime,
        "gpqa_diamond": args.limit_gpqa,
        "livecodebench": args.limit_lcb,
    }

    scoreboard_path = out_dir / "official_scoreboard.json"
    all_results: Dict[str, Any] = (
        json.loads(scoreboard_path.read_text(encoding="utf-8")) if scoreboard_path.exists() else {}
    )

    for bench in bench_list:
        items = load_official_benchmark(
            bench,
            limit=limits.get(bench, 0),
            lcb_max_tests=args.lcb_max_tests,
            cache_dir=args.cache_dir,
        )
        for mode in mode_list:
            use_reasoning = mode == "reasoning"
            max_toks = args.max_new_tokens_reasoning if use_reasoning else args.max_new_tokens_instant
            bkey = f"{bench}_{mode}"
            bench_res: Dict[str, Any] = {
                "official_gigachat4_37b_ref": OFFICIAL_GIGACHAT4_REF.get(bench, {}).get(mode),
                "n_items": len(items),
                "max_new_tokens": max_toks,
                "runs": {},
            }
            t1_per_item: Optional[List[Dict[str, Any]]] = None

            for T, dec_mode in configs:
                omega = args.loop_cd_omega if T >= 3 else 0.0
                use_ad = dec_mode == "adaptive"
                use_ls = dec_mode == "loopspec"
                tag = f"T{T}_cd{omega:.2f}" if omega > 0 else f"T{T}"
                if eff_cd_adapt and omega > 0:
                    tag += "_adapt"
                if use_ad:
                    tag += "_halting" if h_head is not None else "_rent_halt"
                elif use_ls:
                    tag += f"_loopspecK{args.draft_k}"

                item_log = out_dir / f"{bkey}_{tag}.jsonl"
                done_map: Dict[int, Dict[str, Any]] = {}
                if item_log.exists():
                    for line in item_log.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        try:
                            rec = json.loads(line)
                            done_map[int(rec["idx"])] = rec
                        except Exception:
                            continue

                per_item: List[Dict[str, Any]] = []
                with item_log.open("a", encoding="utf-8") as fh:
                    for idx, prob in enumerate(items):
                        if idx in done_map:
                            per_item.append(done_map[idx])
                            continue
                        t0 = time.time()
                        pids = tok.apply_chat_template(
                            [{"role": "user", "content": prob["prompt"]}],
                            add_generation_prompt=True,
                            tokenize=True,
                            reasoning=use_reasoning,
                        )
                        if hasattr(pids, "input_ids"):
                            pids = pids["input_ids"]
                        elif isinstance(pids, dict) and "input_ids" in pids:
                            pids = pids["input_ids"]
                        inp = torch.tensor([list(pids)], dtype=torch.long, device=device)

                        extra_stats: Dict[str, Any] = {}
                        if use_ad:
                            out_ids, fin, ad_st = model.generate_tokens_adaptive(
                                inp,
                                max_new_tokens=max_toks,
                                max_passes=T,
                                temperature=0.0,
                                eos_token_id=eos_list,
                                loop_cd_omega=omega,
                                loop_cd_adaptive=eff_cd_adapt,
                                halting_head=h_head,
                                halt_threshold=args.halt_threshold,
                                router_entropy_threshold=args.router_entropy_threshold,
                            )
                            extra_stats = {"t1_exits": ad_st["t1_exits"], "deep_exits": ad_st["deep_exits"]}
                        elif use_ls:
                            out_ids, fin, ls_st = model.generate_tokens_loopspec(
                                inp,
                                max_new_tokens=max_toks,
                                num_passes=T,
                                draft_passes=1,
                                draft_k=args.draft_k,
                                temperature=0.0,
                                eos_token_id=eos_list,
                                loop_cd_omega=omega,
                                loop_cd_adaptive=eff_cd_adapt,
                            )
                            extra_stats = {
                                "drafted": ls_st["drafted"],
                                "accepted": ls_st["accepted"],
                                "verify_calls": ls_st["verify_calls"],
                            }
                        else:
                            out_ids, fin = model.generate_tokens(
                                inp,
                                max_new_tokens=max_toks,
                                num_passes=T,
                                temperature=0.0,
                                eos_token_id=eos_list,
                                loop_cd_omega=omega,
                                loop_cd_adaptive=eff_cd_adapt,
                            )

                        gen_ids = out_ids[0, inp.shape[1] :].tolist()
                        text = tok.decode(gen_ids, skip_special_tokens=False)
                        pred = ""
                        if bench == "aime2025":
                            ok, pred, reason, think_c = grade_aime_completion(text, prob["answer"])
                        elif bench == "gpqa_diamond":
                            ok, pred, reason, think_c = grade_gpqa_completion(text, prob["answer"])
                        else:
                            ok, reason, think_c = grade_livecodebench_completion(
                                text,
                                prob["test_cases"],
                                starter_code=prob.get("starter_code", ""),
                                func_name=prob.get("func_name", ""),
                                max_tests=args.lcb_max_tests,
                            )

                        rec = {
                            "idx": idx,
                            "id": prob["id"],
                            "passed": bool(ok),
                            "pred": pred,
                            "gold": prob.get("answer", ""),
                            "reason": reason,
                            "tokens": len(gen_ids),
                            "finish": fin,
                            "think_chars": think_c,
                            "sec": round(time.time() - t0, 1),
                            **extra_stats,
                        }
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        per_item.append(rec)
                        run_pass = sum(1 for r in per_item if r["passed"])
                        print(
                            f"  [{bkey}|{tag}] {idx + 1:3d}/{len(items)} ok={int(ok)} "
                            f"reason={reason} pred={pred or '-'} toks={len(gen_ids)} fin={fin} "
                            f"({rec['sec']:.1f}s) | acc={run_pass}/{len(per_item)} ({100.0 * run_pass / len(per_item):.1f}%)",
                            flush=True,
                        )

                passed_n = sum(1 for r in per_item if r["passed"])
                tot_toks = sum(int(r["tokens"]) for r in per_item)
                caps = sum(1 for r in per_item if r["finish"] != "stop")
                wall = sum(float(r.get("sec", 0.0)) for r in per_item)
                entry: Dict[str, Any] = {
                    "pass_rate": round(100.0 * passed_n / max(1, len(per_item)), 2),
                    "passed": passed_n,
                    "total": len(per_item),
                    "mean_tokens": round(tot_toks / max(1, len(per_item)), 1),
                    "caps": caps,
                    "wall_sec": round(wall, 1),
                }
                if T == 1 and t1_per_item is None:
                    t1_per_item = per_item
                elif t1_per_item is not None:
                    entry.update(_compute_paired_vs_baseline(per_item, t1_per_item))
                if use_ad:
                    t1_ex = sum(int(r.get("t1_exits", 0)) for r in per_item)
                    dp_ex = sum(int(r.get("deep_exits", 0)) for r in per_item)
                    tot_ex = max(1, t1_ex + dp_ex)
                    entry["adaptive_t1_exit_rate"] = round(t1_ex / float(tot_ex), 4)
                    entry["adaptive_avg_passes"] = round((t1_ex + T * dp_ex) / float(tot_ex), 3)
                elif use_ls:
                    dr = sum(int(r.get("drafted", 0)) for r in per_item)
                    ac = sum(int(r.get("accepted", 0)) for r in per_item)
                    vc = sum(int(r.get("verify_calls", 0)) for r in per_item)
                    entry["loopspec_accept_rate"] = round(ac / max(1, dr), 4)
                    entry["loopspec_tokens_per_verify"] = round(tot_toks / max(1, vc), 3)

                bench_res["runs"][tag] = entry
                all_results[bkey] = bench_res
                scoreboard_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
                print(f"[{bkey}|{tag}] SUMMARY -> {entry}", flush=True)

    print(f"\n[bench] ALL OFFICIAL BENCHMARKS COMPLETE -> {scoreboard_path}", flush=True)


if __name__ == "__main__":
    main()
