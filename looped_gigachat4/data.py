"""Verified coding, bug-fix, latent reasoning, and GigaChat4 chat-template data pipeline.

Key GigaChat4-specific detail (verified from ``ai-sage/GigaChat4-37B-A4B/chat_template.jinja``):
  - GigaChat4 uses ``reasoning=True/False`` (NOT Qwen's ``enable_thinking``!)
  - Reasoning traces go in ``assistant["reasoning_content"]``, emitted as
    ``<think>{reasoning}</think>\n\n{content}`` when ``reasoning=True`` and
    ``<think></think>\n\n{content}`` when ``reasoning=False`` (Direct mode).
  - Special tokens: ``<s>`` = 1, ``</s>`` = 2, ``<think>`` = 128014, ``</think>`` = 128015.

All programmatic coding & bug-fix tasks execute their unit test suites at build time
(verifying ``buggy_code`` FAILS and ``gold_code`` PASSES 100%), mirroring
``jasontitus/loopedqwen``'s verified task methodology.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "Exception": Exception,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "ord": ord,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "ValueError": ValueError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "TypeError": TypeError,
    "zip": zip,
}


def run_code_tests(code: str, tests: str) -> bool:
    """Execute ``code`` + ``tests`` in a restricted Python namespace."""
    ns: Dict[str, Any] = {"__builtins__": dict(SAFE_BUILTINS)}
    try:
        exec(code, ns, ns)
        exec(tests, ns, ns)
        return True
    except Exception:
        return False


def _verify_pair(buggy: str, gold: str, tests: str) -> None:
    if run_code_tests(buggy, tests):
        raise AssertionError("Buggy code unexpectedly passed tests")
    if not run_code_tests(gold, tests):
        raise AssertionError("Gold code failed tests")


# ---------------------------------------------------------------------------
# Family 1: Invariant-preserving validator bugfix (Flask-5014 family)
# ---------------------------------------------------------------------------
def _gen_invariant_validator(rng: random.Random) -> Dict[str, Any]:
    fn = rng.choice(["validate_route_name", "validate_plugin_id", "validate_namespace", "validate_metric_key"])
    forbid = rng.choice([".", "/", ":", "@"])
    max_len = rng.choice([16, 24, 32])
    bug_mode = rng.choice(["missing_empty", "dropped_forbid", "off_by_one"])

    gold = (
        f"def {fn}(name: str) -> str:\n"
        f"    if not isinstance(name, str) or not name:\n"
        f"        raise ValueError('name must be a non-empty string')\n"
        f"    if len(name) > {max_len}:\n"
        f"        raise ValueError('name exceeds maximum length')\n"
        f"    if {forbid!r} in name:\n"
        f"        raise ValueError('forbidden character')\n"
        f"    if name[0].isdigit():\n"
        f"        raise ValueError('cannot start with digit')\n"
        f"    return name\n"
    )
    if bug_mode == "missing_empty":
        buggy = gold.replace("if not isinstance(name, str) or not name:", "if not isinstance(name, str):")
        symptom = "empty strings raise IndexError instead of ValueError"
    elif bug_mode == "dropped_forbid":
        buggy = gold.replace(f"    if {forbid!r} in name:\n        raise ValueError('forbidden character')\n", "")
        symptom = f"names containing {forbid!r} are mistakenly accepted"
    else:
        buggy = gold.replace(f"if len(name) > {max_len}:", f"if len(name) >= {max_len}:")
        symptom = f"valid names of exact length {max_len} are rejected"

    valid_exact = "a" * max_len
    too_long = "a" * (max_len + 1)
    tests = (
        f"assert {fn}('alpha_1') == 'alpha_1'\n"
        f"assert {fn}({valid_exact!r}) == {valid_exact!r}\n"
        f"for bad in ['', '1abc', 'a{forbid}b', {too_long!r}]:\n"
        f"    try:\n"
        f"        {fn}(bad)\n"
        f"        assert False, f'should reject {{bad!r}}'\n"
        f"    except ValueError:\n"
        f"        pass\n"
    )
    _verify_pair(buggy, gold, tests)

    prompt = (
        f"Fix the bug in `{fn}` below. Currently {symptom}. "
        f"Preserve all other invariants (non-empty string, max length {max_len}, "
        f"no `{forbid}` character, cannot start with a digit).\n\n"
        f"```python\n{buggy}```\n\nReturn the corrected function inside a ```python``` block."
    )
    reasoning = (
        f"Let's check every invariant of `{fn}`:\n"
        f"1. Reject non-str or empty string with ValueError (before indexing `name[0]`).\n"
        f"2. Allow lengths up to and including `{max_len}` (`len(name) > {max_len}`).\n"
        f"3. Reject `{forbid}` anywhere in `name`.\n"
        f"4. Reject leading digits.\n"
        f"The bug is that {symptom}. Fixing that while keeping all four checks satisfies every edge case."
    )
    return {
        "task": "coding_bugfix",
        "prompt": prompt,
        "reasoning": reasoning,
        "answer": f"```python\n{gold}```",
        "tests": tests,
        "entry_fn": fn,
    }


# ---------------------------------------------------------------------------
# Family 2: Interval merge / range coalescing bugfix
# ---------------------------------------------------------------------------
def _gen_interval_merge(rng: random.Random) -> Dict[str, Any]:
    fn = rng.choice(["merge_intervals", "coalesce_ranges", "merge_windows"])
    touch_merges = rng.choice([True, False])
    op_gold = "<=" if touch_merges else "<"
    op_bug = "<" if touch_merges else "<="
    rule_txt = "touching endpoints (e.g. [1,3] and [3,5]) MUST merge" if touch_merges else "strictly overlapping intervals merge, while touching endpoints [1,3] and [3,5] stay separate"

    gold = (
        f"def {fn}(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        f"    if not intervals:\n"
        f"        return []\n"
        f"    pts = sorted((int(a), int(b)) for a, b in intervals)\n"
        f"    out = [pts[0]]\n"
        f"    for s, e in pts[1:]:\n"
        f"        ps, pe = out[-1]\n"
        f"        if s {op_gold} pe:\n"
        f"            out[-1] = (ps, max(pe, e))\n"
        f"        else:\n"
        f"            out.append((s, e))\n"
        f"    return out\n"
    )
    bug_variant = rng.choice(["boundary", "overwrite_end", "unsorted"])
    if bug_variant == "boundary":
        buggy = gold.replace(f"if s {op_gold} pe:", f"if s {op_bug} pe:")
    elif bug_variant == "overwrite_end":
        buggy = gold.replace("out[-1] = (ps, max(pe, e))", "out[-1] = (ps, e)")
    else:
        buggy = gold.replace("pts = sorted((int(a), int(b)) for a, b in intervals)", "pts = [(int(a), int(b)) for a, b in intervals]")

    expected_touch = "[(1, 5)]" if touch_merges else "[(1, 3), (3, 5)]"
    tests = (
        f"assert {fn}([]) == []\n"
        f"assert {fn}([(5, 8), (1, 4), (2, 3)]) == [(1, 4), (5, 8)]\n"
        f"assert {fn}([(1, 10), (2, 5)]) == [(1, 10)]\n"
        f"assert {fn}([(1, 3), (3, 5)]) == {expected_touch}\n"
    )
    _verify_pair(buggy, gold, tests)

    prompt = (
        f"Debug and fix `{fn}` so it handles unsorted inputs, nested intervals, and boundary rules: {rule_txt}.\n\n"
        f"```python\n{buggy}```\n\nReturn the fixed function in a ```python``` block."
    )
    reasoning = (
        f"Trace three edge cases on `{fn}`:\n"
        f"1. Unsorted intervals `[(5,8),(1,4),(2,3)]` require sorting first.\n"
        f"2. Nested interval `[(1,10),(2,5)]` requires `max(pe, e)` so the outer end is not shrunk.\n"
        f"3. Touching boundary `[(1,3),(3,5)]`: since {rule_txt}, condition must be `s {op_gold} pe`."
    )
    return {
        "task": "coding_bugfix",
        "prompt": prompt,
        "reasoning": reasoning,
        "answer": f"```python\n{gold}```",
        "tests": tests,
        "entry_fn": fn,
    }


# ---------------------------------------------------------------------------
# Family 3: Sliding window / prefix-sum / monotonic algorithmic tasks
# ---------------------------------------------------------------------------
def _gen_subarray_sum_k(rng: random.Random) -> Dict[str, Any]:
    fn = rng.choice(["count_subarrays_with_sum", "subarray_sum_count"])
    k_ex = rng.choice([0, 3, 5, -2])
    gold = (
        f"def {fn}(nums: list[int], target: int) -> int:\n"
        f"    seen = {{0: 1}}\n"
        f"    pref = 0\n"
        f"    ans = 0\n"
        f"    for x in nums:\n"
        f"        pref += x\n"
        f"        ans += seen.get(pref - target, 0)\n"
        f"        seen[pref] = seen.get(pref, 0) + 1\n"
        f"    return ans\n"
    )
    buggy = gold.replace("seen = {0: 1}", "seen = {}")
    tests = (
        f"assert {fn}([1, 2, 3], 3) == 2\n"
        f"assert {fn}([0, 0, 0], 0) == 6\n"
        f"assert {fn}([-1, -1, 1], -1) == 3\n"
        f"assert {fn}([{k_ex}], {k_ex}) == 1\n"
    )
    _verify_pair(buggy, gold, tests)

    prompt = (
        f"Fix `{fn}(nums, target)` to count all contiguous subarrays summing to `target` in O(n) time "
        f"(including negative numbers and subarrays starting at index 0).\n\n"
        f"```python\n{buggy}```\n\nReturn the fixed function in a ```python``` block."
    )
    reasoning = (
        "Using prefix sums, a subarray `nums[i..j]` sums to `target` iff `pref[j] - pref[i-1] == target`. "
        "To include prefixes starting at index 0 (`i = 0`), the empty prefix sum `0` must be seeded once: `seen = {0: 1}`. "
        "Also update `ans` before incrementing `seen[pref]` so `target == 0` doesn't double-count the empty subarray."
    )
    return {
        "task": "coding_algo",
        "prompt": prompt,
        "reasoning": reasoning,
        "answer": f"```python\n{gold}```",
        "tests": tests,
        "entry_fn": fn,
    }


# ---------------------------------------------------------------------------
# Family 4: Graph Topological Sort with Cycle Detection & Deterministic Order
# ---------------------------------------------------------------------------
def _gen_toposort_bugfix(rng: random.Random) -> Dict[str, Any]:
    fn = rng.choice(["topo_sort", "resolve_build_order", "schedule_tasks"])
    bug_mode = rng.choice(["missing_cycle_check", "wrong_order", "missing_isolated"])
    gold = (
        f"def {fn}(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:\n"
        f"    adj = {{n: [] for n in nodes}}\n"
        f"    indeg = {{n: 0 for n in nodes}}\n"
        f"    for u, v in edges:\n"
        f"        adj[u].append(v)\n"
        f"        indeg[v] += 1\n"
        f"    ready = sorted(n for n, d in indeg.items() if d == 0)\n"
        f"    out = []\n"
        f"    while ready:\n"
        f"        cur = ready.pop(0)\n"
        f"        out.append(cur)\n"
        f"        for nxt in adj[cur]:\n"
        f"            indeg[nxt] -= 1\n"
        f"            if indeg[nxt] == 0:\n"
        f"                ready.append(nxt)\n"
        f"                ready.sort()\n"
        f"    if len(out) != len(nodes):\n"
        f"        raise ValueError('cycle detected')\n"
        f"    return out\n"
    )
    if bug_mode == "missing_cycle_check":
        buggy = gold.replace("    if len(out) != len(nodes):\n        raise ValueError('cycle detected')\n", "")
        symptom = "cyclic graphs return a partial list instead of raising ValueError"
    elif bug_mode == "wrong_order":
        buggy = gold.replace("                ready.sort()\n", "")
        symptom = "lexicographical tie-breaking is broken when new nodes become ready"
    else:
        buggy = gold.replace("    indeg = {n: 0 for n in nodes}\n", "    indeg = {v: 0 for _, v in edges}\n    for u, _ in edges:\n        indeg.setdefault(u, 0)\n")
        symptom = "isolated nodes without edges are dropped"

    tests = (
        f"assert {fn}(['c', 'a', 'b'], [('b', 'a')]) == ['b', 'a', 'c']\n"
        f"assert {fn}(['a', 'b', 'c', 'd'], [('a', 'c'), ('b', 'c'), ('c', 'd')]) == ['a', 'b', 'c', 'd']\n"
        f"assert {fn}(['z', 'a'], []) == ['a', 'z']\n"
        f"try:\n"
        f"    {fn}(['a', 'b'], [('a', 'b'), ('b', 'a')])\n"
        f"    assert False, 'cycle must raise ValueError'\n"
        f"except ValueError:\n"
        f"    pass\n"
    )
    _verify_pair(buggy, gold, tests)
    prompt = (
        f"Fix the bug in `{fn}(nodes, edges)` below (currently {symptom}). "
        f"Return the lexicographically smallest valid topological order (using Kahn's algorithm) "
        f"including isolated nodes, and raise `ValueError` on cycles.\n\n"
        f"```python\n{buggy}```\n\nReturn the fixed function in a ```python``` block."
    )
    reasoning = (
        f"Inspecting `{fn}` for all topological-sort invariants:\n"
        f"1. Initialize `adj` and `indeg` for EVERY node in `nodes` so isolated nodes are kept.\n"
        f"2. Keep `ready` sorted whenever a new zero-indegree node is pushed so lexicographical order holds.\n"
        f"3. After the loop, verify `len(out) == len(nodes)` and raise `ValueError` if any cycle remained.\n"
        f"The current implementation fails because {symptom}."
    )
    return {
        "task": "coding_bugfix",
        "prompt": prompt,
        "reasoning": reasoning,
        "answer": f"```python\n{gold}```",
        "tests": tests,
        "entry_fn": fn,
    }


# ---------------------------------------------------------------------------
# Family 5: Stateful Snapshot / Nested Config Aliasing Bugs
# ---------------------------------------------------------------------------
def _gen_aliasing_bugfix(rng: random.Random) -> Dict[str, Any]:
    fn = rng.choice(["merge_configs", "overlay_settings", "apply_config_patch"])
    gold = (
        f"def {fn}(base: dict, override: dict) -> dict:\n"
        f"    def _clone(v):\n"
        f"        if isinstance(v, dict):\n"
        f"            return {{k: _clone(val) for k, val in v.items()}}\n"
        f"        if isinstance(v, list):\n"
        f"            return [_clone(x) for x in v]\n"
        f"        return v\n"
        f"    out = _clone(base)\n"
        f"    for k, v in override.items():\n"
        f"        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n"
        f"            out[k] = {fn}(out[k], v)\n"
        f"        else:\n"
        f"            out[k] = _clone(v)\n"
        f"    return out\n"
    )
    bug_mode = rng.choice(["shallow_copy", "overwrite_nested_dict"])
    if bug_mode == "shallow_copy":
        buggy = (
            f"def {fn}(base: dict, override: dict) -> dict:\n"
            f"    out = dict(base)\n"
            f"    for k, v in override.items():\n"
            f"        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n"
            f"            out[k] = {fn}(out[k], v)\n"
            f"        else:\n"
            f"            out[k] = v\n"
            f"    return out\n"
        )
        symptom = "mutating nested lists/dicts in the returned config corrupts `base` or `override`"
    else:
        buggy = (
            f"def {fn}(base: dict, override: dict) -> dict:\n"
            f"    out = dict(base)\n"
            f"    out.update(override)\n"
            f"    return out\n"
        )
        symptom = "nested dicts are replaced completely instead of recursively merged, and values alias inputs"

    tests = (
        f"b = {{'db': {{'host': 'localhost', 'port': 5432}}, 'tags': ['a']}}\n"
        f"o = {{'db': {{'port': 6432}}, 'extra': ['x']}}\n"
        f"res = {fn}(b, o)\n"
        f"assert res == {{'db': {{'host': 'localhost', 'port': 6432}}, 'tags': ['a'], 'extra': ['x']}}\n"
        f"res['tags'].append('mut')\n"
        f"res['extra'].append('mut')\n"
        f"res['db']['host'] = 'hacked'\n"
        f"assert b['tags'] == ['a'] and o['extra'] == ['x'] and b['db']['host'] == 'localhost'\n"
    )
    _verify_pair(buggy, gold, tests)
    prompt = (
        f"Fix `{fn}(base, override)` so nested dicts merge recursively AND the result shares zero mutable "
        f"list/dict references with `base` or `override` (currently {symptom}).\n\n"
        f"```python\n{buggy}```\n\nReturn the fixed function in a ```python``` block."
    )
    reasoning = (
        f"Check both recursive merge and deep isolation:\n"
        f"1. A shallow `dict(base)` leaves nested lists (`tags`) and non-overridden nested dicts aliased.\n"
        f"2. Directly assigning `out[k] = v` aliases mutable values from `override` (`extra`).\n"
        f"3. Cloning recursively with `_clone` on both `base` and `override` values plus recursing when both sides are dicts fixes {symptom}."
    )
    return {
        "task": "coding_bugfix",
        "prompt": prompt,
        "reasoning": reasoning,
        "answer": f"```python\n{gold}```",
        "tests": tests,
        "entry_fn": fn,
    }


# ---------------------------------------------------------------------------
# Family 6: Binary Search / Lower-Bound & Rotated Array Bugs
# ---------------------------------------------------------------------------
def _gen_binary_search_bugfix(rng: random.Random) -> Dict[str, Any]:
    fn = rng.choice(["search_rotated", "find_in_rotated"])
    gold = (
        f"def {fn}(nums: list[int], target: int) -> int:\n"
        f"    lo, hi = 0, len(nums) - 1\n"
        f"    while lo <= hi:\n"
        f"        mid = (lo + hi) // 2\n"
        f"        if nums[mid] == target:\n"
        f"            return mid\n"
        f"        if nums[lo] <= nums[mid]:\n"
        f"            if nums[lo] <= target < nums[mid]:\n"
        f"                hi = mid - 1\n"
        f"            else:\n"
        f"                lo = mid + 1\n"
        f"        else:\n"
        f"            if nums[mid] < target <= nums[hi]:\n"
        f"                lo = mid + 1\n"
        f"            else:\n"
        f"                hi = mid - 1\n"
        f"    return -1\n"
    )
    bug_mode = rng.choice(["strict_left_half", "exclusive_lo_hi"])
    if bug_mode == "strict_left_half":
        buggy = gold.replace("if nums[lo] <= nums[mid]:", "if nums[lo] < nums[mid]:")
        symptom = "fails on 2-element rotated arrays like `[3, 1]` when searching for `1`"
    else:
        buggy = gold.replace("if nums[lo] <= target < nums[mid]:", "if nums[lo] < target < nums[mid]:")
        symptom = "misses the target when it sits at `nums[lo]`"

    tests = (
        f"assert {fn}([4, 5, 6, 7, 0, 1, 2], 0) == 4\n"
        f"assert {fn}([4, 5, 6, 7, 0, 1, 2], 4) == 0\n"
        f"assert {fn}([3, 1], 1) == 1\n"
        f"assert {fn}([3, 1], 3) == 0\n"
        f"assert {fn}([1], 1) == 0\n"
        f"assert {fn}([], 5) == -1\n"
        f"assert {fn}([4, 5, 6, 7, 0, 1, 2], 3) == -1\n"
    )
    _verify_pair(buggy, gold, tests)
    prompt = (
        f"Fix `{fn}(nums, target)` to search a rotated sorted list of unique integers in O(log n) time "
        f"(currently {symptom}).\n\n```python\n{buggy}```\n\nReturn the fixed function in a ```python``` block."
    )
    reasoning = (
        "Check rotated binary search boundary conditions:\n"
        "1. When `lo == mid` (e.g. `[3, 1]`, `lo=0, hi=1, mid=0`), the left half `[lo..mid]` has 1 element and IS sorted (`nums[lo] <= nums[mid]`). Using strict `<` misclassifies it.\n"
        "2. Range checks must include `nums[lo]` (`nums[lo] <= target < nums[mid]`) and `nums[hi]` (`nums[mid] < target <= nums[hi]`)."
    )
    return {
        "task": "coding_bugfix",
        "prompt": prompt,
        "reasoning": reasoning,
        "answer": f"```python\n{gold}```",
        "tests": tests,
        "entry_fn": fn,
    }


# ---------------------------------------------------------------------------
# Family 4: Latent multi-step execution tracing & state tracking
# ---------------------------------------------------------------------------
def _gen_latent_trace(rng: random.Random) -> Dict[str, Any]:
    n_ops = rng.randint(5, 9)
    reg = {"a": rng.randint(1, 9), "b": rng.randint(1, 9), "c": rng.randint(1, 9)}
    init_reg = dict(reg)
    ops: List[str] = []
    trace_lines = [f"Init: a={reg['a']}, b={reg['b']}, c={reg['c']}"]
    keys = ["a", "b", "c"]
    for step in range(n_ops):
        kind = rng.choice(["add", "sub", "mul_mod", "swap_if"])
        x, y = rng.sample(keys, 2)
        if kind == "add":
            k = rng.randint(1, 7)
            reg[x] = reg[x] + reg[y] + k
            ops.append(f"{x} = {x} + {y} + {k}")
        elif kind == "sub":
            reg[x] = reg[x] - reg[y]
            ops.append(f"{x} = {x} - {y}")
        elif kind == "mul_mod":
            m = rng.choice([7, 11, 13, 17])
            reg[x] = (reg[x] * 2 + reg[y]) % m
            ops.append(f"{x} = ({x} * 2 + {y}) % {m}")
        else:
            if reg[x] > reg[y]:
                reg[x], reg[y] = reg[y], reg[x]
            ops.append(f"if {x} > {y}: {x}, {y} = {y}, {x}")
        trace_lines.append(f"Step {step+1} ({ops[-1]}): a={reg['a']}, b={reg['b']}, c={reg['c']}")

    target_var = rng.choice(keys)
    code_txt = f"a, b, c = {init_reg['a']}, {init_reg['b']}, {init_reg['c']}\n" + "\n".join(ops)
    prompt = (
        f"Execute the following Python statements step by step and give the final integer value of `{target_var}`.\n\n"
        f"```python\n{code_txt}\n```\n\nWrite the final answer as `FINAL: <integer>`."
    )
    return {
        "task": "latent_trace",
        "prompt": prompt,
        "reasoning": "\n".join(trace_lines),
        "answer": f"FINAL: {reg[target_var]}",
        "expected_int": reg[target_var],
    }


# ---------------------------------------------------------------------------
# Family 5: Clean Direct-Mode Retention Prompts (prevents Direct regression)
# ---------------------------------------------------------------------------
DIRECT_RETENTION_ITEMS: List[Dict[str, Any]] = [
    {
        "task": "ret",
        "prompt": "Write a concise Python function `is_palindrome(s: str) -> bool` ignoring case and non-alphanumeric characters.",
        "reasoning": "",
        "answer": (
            "```python\n"
            "def is_palindrome(s: str) -> bool:\n"
            "    \"\"\"Return True if alphanumeric chars of s read identically forwards and backwards.\"\"\"\n"
            "    cleaned = [ch.lower() for ch in s if ch.isalnum()]\n"
            "    return cleaned == cleaned[::-1]\n"
            "```"
        ),
    },
    {
        "task": "ret",
        "prompt": "Explain the difference between a process and a thread in three crisp bullet points.",
        "reasoning": "",
        "answer": (
            "- **Memory isolation:** Processes have separate virtual address spaces; threads within a process share heap and globals.\n"
            "- **Overhead:** Creating and context-switching threads is much cheaper than spawning processes.\n"
            "- **Fault & concurrency behavior:** A crash in one thread can terminate the whole process, whereas process crashes stay isolated."
        ),
    },
    {
        "task": "ret",
        "prompt": "Write a Python function `binary_search(arr: list[int], target: int) -> int` returning the index or -1.",
        "reasoning": "",
        "answer": (
            "```python\n"
            "def binary_search(arr: list[int], target: int) -> int:\n"
            "    \"\"\"Return index of target in sorted arr, or -1 if absent.\"\"\"\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        if arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
            "```"
        ),
    },
    {
        "task": "ret",
        "prompt": "Write a Python function `flatten_once(nested: list[list[int]]) -> list[int]`.",
        "reasoning": "",
        "answer": (
            "```python\n"
            "def flatten_once(nested: list[list[int]]) -> list[int]:\n"
            "    \"\"\"Flatten a single level of nested lists.\"\"\"\n"
            "    return [item for sub in nested for item in sub]\n"
            "```"
        ),
    },
]


def _gen_latent_graph(rng: random.Random) -> Dict[str, Any]:
    """Multi-hop directed graph traversal with deterministic conditional transitions."""
    n_nodes = rng.randint(6, 9)
    nodes = [f"N{i}" for i in range(n_nodes)]
    edges_0 = {u: rng.choice(nodes) for u in nodes}
    edges_1 = {u: rng.choice(nodes) for u in nodes}
    cur = rng.choice(nodes)
    bits = [rng.randint(0, 1) for _ in range(rng.randint(6, 10))]
    trace = [f"Start: {cur}"]
    for step, b in enumerate(bits):
        nxt = edges_1[cur] if b == 1 else edges_0[cur]
        trace.append(f"Step {step+1} (bit={b}): {cur} -> {nxt}")
        cur = nxt
    table = "\n".join(f"  {u}: 0->{edges_0[u]}, 1->{edges_1[u]}" for u in nodes)
    prompt = (
        f"Starting at node `{trace[0].split(': ')[1]}`, follow the bit sequence `{bits}` on the transition table below:\n"
        f"{table}\n\nWhat is the final node? Write `FINAL: <node>`."
    )
    return {
        "task": "latent_graph",
        "prompt": prompt,
        "reasoning": "\n".join(trace),
        "answer": f"FINAL: {cur}",
    }


def build_verified_coding_split(n: int = 400, seed: int = 10_000) -> List[Dict[str, Any]]:
    """Build ``n`` unit-test-verified Python bugfix & algorithmic items across all 6 families."""
    rng = random.Random(seed)
    gens = [
        _gen_invariant_validator,
        _gen_interval_merge,
        _gen_subarray_sum_k,
        _gen_toposort_bugfix,
        _gen_aliasing_bugfix,
        _gen_binary_search_bugfix,
    ]
    return [gens[i % len(gens)](rng) for i in range(n)]


def _gen_latent_stack_machine(rng: random.Random) -> Dict[str, Any]:
    """Multi-step register/stack VM execution (forces internal multi-pass state tracking)."""
    mod = rng.choice([97, 101, 107, 113])
    stack: List[int] = [rng.randint(2, 19), rng.randint(2, 19)]
    init_vals = list(stack)
    ops_desc: List[str] = []
    trace = [f"Init stack (bottom->top): {list(stack)} (mod {mod})"]
    n_steps = rng.randint(6, 9)
    for st in range(n_steps):
        op = rng.choice(["PUSH", "ADD", "SUB", "SWAP", "MUL_TOP", "COND_ADD"])
        if op == "PUSH" or len(stack) < 2:
            v = rng.randint(1, 25)
            stack.append(v)
            ops_desc.append(f"{st+1}. PUSH {v}")
        elif op == "ADD":
            b, a = stack.pop(), stack.pop()
            stack.append((a + b) % mod)
            ops_desc.append(f"{st+1}. ADD (pop b, a -> push (a+b)%{mod})")
        elif op == "SUB":
            b, a = stack.pop(), stack.pop()
            stack.append((a - b) % mod)
            ops_desc.append(f"{st+1}. SUB (pop b, a -> push (a-b)%{mod})")
        elif op == "SWAP":
            stack[-1], stack[-2] = stack[-2], stack[-1]
            ops_desc.append(f"{st+1}. SWAP top two")
        elif op == "MUL_TOP":
            k = rng.randint(2, 5)
            stack[-1] = (stack[-1] * k) % mod
            ops_desc.append(f"{st+1}. MUL_TOP {k} (top = (top*{k})%{mod})")
        else:
            d = rng.randint(3, 17)
            if stack[-1] % 2 == 0:
                stack[-1] = (stack[-1] + d) % mod
            else:
                stack[-1] = (stack[-1] - d) % mod
            ops_desc.append(f"{st+1}. IF top even: top=(top+{d})%{mod} ELSE top=(top-{d})%{mod}")
        trace.append(f"After {ops_desc[-1]}: {list(stack)}")
    final_val = stack[-1]
    prompt = (
        f"Execute this stack machine modulo {mod}. Initial stack (bottom to top): `{init_vals}`.\n"
        + "\n".join(ops_desc)
        + "\n\nWhat is the final top-of-stack integer? Write `FINAL: <int>`."
    )
    return {
        "task": "latent_stack_vm",
        "difficulty": "medium",
        "prompt": prompt,
        "reasoning": "\n".join(trace),
        "answer": f"FINAL: {final_val}",
    }


def _gen_latent_modular_chain(rng: random.Random) -> Dict[str, Any]:
    """Multi-hop conditional modular recurrence (no-CoT latent depth signal)."""
    mod = rng.choice([73, 89, 97, 101])
    x = rng.randint(3, 40)
    y = rng.randint(3, 40)
    x0, y0 = x, y
    n_hops = rng.randint(6, 9)
    rules: List[str] = []
    trace = [f"Init: x={x}, y={y} (mod {mod})"]
    for i in range(n_hops):
        c1, c2 = rng.randint(2, 7), rng.randint(1, 15)
        if i % 2 == 0:
            if (x + y) % 2 == 0:
                x = (x * c1 + y + c2) % mod
            else:
                x = (x + y * c1 + c2) % mod
            rules.append(f"Step {i+1}: if (x+y) even: x=(x*{c1}+y+{c2})%{mod} else x=(x+y*{c1}+{c2})%{mod}")
        else:
            if x >= y:
                y = (y * c1 + x - c2) % mod
            else:
                y = (x * c1 + y + c2) % mod
            rules.append(f"Step {i+1}: if x>=y: y=(y*{c1}+x-{c2})%{mod} else y=(x*{c1}+y+{c2})%{mod}")
        trace.append(f"After step {i+1}: x={x}, y={y}")
    ans = (x + y) % mod
    prompt = (
        f"Starting with `x = {x0}`, `y = {y0}` (all arithmetic modulo `{mod}`), apply:\n"
        + "\n".join(rules)
        + f"\n\nReturn `(x + y) % {mod}` as `FINAL: <int>`."
    )
    return {
        "task": "latent_mod_chain",
        "difficulty": "medium",
        "prompt": prompt,
        "reasoning": "\n".join(trace),
        "answer": f"FINAL: {ans}",
    }


def build_latent_tasks(n: int = 200, seed: int = 20_000) -> List[Dict[str, Any]]:
    """Build ``n`` multi-step execution tracing, graph traversal, stack VM & modular chain items."""
    rng = random.Random(seed)
    gens = [_gen_latent_trace, _gen_latent_graph, _gen_latent_stack_machine, _gen_latent_modular_chain]
    return [gens[i % len(gens)](rng) for i in range(n)]


def load_external_jsonl_or_parquet(path: str) -> List[Dict[str, Any]]:
    """Load external coding/reasoning JSONL or Parquet traces (OpenCodeReasoning, KodCode, v3 curated, etc.)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"External dataset not found: {p}")
    rows: List[Dict[str, Any]] = []
    if p.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        raw = pq.read_table(str(p)).to_pylist()
    else:
        raw = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    raw.append(json.loads(line))
    for r in raw:
        if "messages" in r and isinstance(r["messages"], list) and len(r["messages"]) >= 2:
            rows.append(r)
        elif "prompt" in r and ("answer" in r or "response" in r or "output" in r):
            rec: Dict[str, Any] = {
                "task": r.get("task", "ext_coding"),
                "prompt": str(r["prompt"]),
                "reasoning": str(r.get("reasoning") or r.get("reasoning_content") or ""),
                "answer": str(r.get("answer") or r.get("response") or r.get("output") or ""),
                "tests": r.get("tests", ""),
                "is_direct": bool(r.get("is_direct", False)),
                "difficulty": str(r.get("difficulty", "medium")),
            }
            if "input_ids" in r and "prompt_len" in r and isinstance(r["input_ids"], list):
                rec["input_ids"] = r["input_ids"]
                rec["prompt_len"] = int(r["prompt_len"])
            rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# GigaChat4 chat-template tokenization (reasoning=True/False + reasoning_content)
# ---------------------------------------------------------------------------
def _apply_gigachat4_template(
    tok: Any,
    messages: List[Dict[str, Any]],
    *,
    add_generation_prompt: bool,
    reasoning: bool,
) -> List[int]:
    """Apply GigaChat4's chat_template.jinja using its native ``reasoning`` kwarg."""
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        for extra_kw in ({"reasoning": reasoning}, {"enable_thinking": reasoning}, {}):
            try:
                out = tok.apply_chat_template(
                    messages,
                    add_generation_prompt=add_generation_prompt,
                    tokenize=True,
                    **extra_kw,
                )
                if hasattr(out, "input_ids"):
                    out = out["input_ids"]
                return [int(x) for x in out]
            except TypeError:
                continue

    # Minimal fallback for dummy unit-test tokenizers without Jinja chat_template
    parts: List[str] = []
    for m in messages:
        role = m["role"]
        content = m.get("content") or ""
        rc = m.get("reasoning_content") or ""
        if role == "assistant":
            think = f"<think>{rc if reasoning else ''}</think>\n\n"
            parts.append(f"assistant\n{think}{content}</s>")
        else:
            parts.append(f"{role}\n{content}\n")
    if add_generation_prompt:
        parts.append("assistant\n<think>" if reasoning else "assistant\n<think></think>\n\n")
    text = "".join(parts)
    return [int(x) for x in tok.encode(text, add_special_tokens=False)]


def encode_supervised(
    tok: Any,
    item: Dict[str, Any],
    seq_len: int,
    *,
    enable_thinking: bool = True,
    drop_truncated: bool = True,
) -> Optional[Tuple[torch.LongTensor, int]]:
    """Encode a supervised ``(prompt[, reasoning], answer)`` item for GigaChat4.

    Supports zero-overhead pre-tokenized rows (``input_ids`` + ``prompt_len`` from
    ``build_dataset_v3.py``) when the row's stored ``is_direct`` matches ``enable_thinking``.
    Returns ``(input_ids_[1, L], prompt_len)`` or ``None`` if truncated or fewer than
    4 supervised assistant tokens fit inside ``seq_len``.
    """
    # Fast pre-tokenized path (0 ms Jinja/BPE overhead during GPU training!)
    if "input_ids" in item and "prompt_len" in item:
        row_is_direct = bool(item.get("is_direct", False)) or (not bool(item.get("reasoning")))
        want_direct = (not enable_thinking) or row_is_direct
        if want_direct == row_is_direct:
            full_ids = list(item["input_ids"])
            prompt_len = int(item["prompt_len"])
            if drop_truncated and len(full_ids) > seq_len:
                return None
            full_ids = full_ids[:seq_len]
            prompt_len = min(prompt_len, len(full_ids))
            if len(full_ids) - prompt_len < 4 or prompt_len < 1:
                return None
            return torch.tensor([full_ids], dtype=torch.long), prompt_len

    if "messages" in item and isinstance(item["messages"], list) and len(item["messages"]) >= 2:
        msgs = item["messages"]
        prefix_msgs = msgs[:-1]
        full_ids = _apply_gigachat4_template(tok, msgs, add_generation_prompt=False, reasoning=enable_thinking)
        prompt_ids = _apply_gigachat4_template(tok, prefix_msgs, add_generation_prompt=True, reasoning=enable_thinking)
    else:
        user_msgs = [{"role": "user", "content": str(item["prompt"])}]
        use_think = bool(enable_thinking and item.get("reasoning"))
        prompt_ids = _apply_gigachat4_template(tok, user_msgs, add_generation_prompt=True, reasoning=use_think)
        asst: Dict[str, Any] = {"role": "assistant", "content": str(item.get("answer") or "")}
        if use_think:
            asst["reasoning_content"] = str(item["reasoning"])
        full_ids = _apply_gigachat4_template(tok, user_msgs + [asst], add_generation_prompt=False, reasoning=use_think)

    if drop_truncated and len(full_ids) > seq_len:
        return None
    full_ids = full_ids[:seq_len]
    prompt_len = min(len(prompt_ids), len(full_ids))
    if len(full_ids) - prompt_len < 4 or prompt_len < 1:
        return None
    return torch.tensor([full_ids], dtype=torch.long), int(prompt_len)


def encode_retention(
    tok: Any,
    item: Dict[str, Any],
    seq_len: int,
    *,
    enable_thinking: bool = False,
) -> torch.LongTensor:
    """Encode an item for KL-retention anchoring across full/tail token window."""
    sup = encode_supervised(tok, item, seq_len, enable_thinking=enable_thinking, drop_truncated=False)
    if sup is not None:
        return sup[0]
    msgs = [{"role": "user", "content": str(item["prompt"])}]
    pids = _apply_gigachat4_template(tok, msgs, add_generation_prompt=True, reasoning=enable_thinking)
    return torch.tensor([pids[-seq_len:]], dtype=torch.long)
