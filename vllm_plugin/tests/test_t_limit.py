"""T > max_passes is rejected; T=1 leaves extra-pass keys unused on purpose."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

PLUGIN = Path(__file__).resolve().parents[1]
if str(PLUGIN) not in sys.path:
    sys.path.insert(0, str(PLUGIN))

from vllm_looped_gigachat4.adapters import expected_asserts, load_loop_runtime  # noqa: E402

CKPT = Path(r"E:\looped-gigachat4\trained_bf16_v2\export_v2\ckpt_final.safetensors")


def test_t_above_max_passes_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_LOOPED_CKPT", str(CKPT))
    monkeypatch.setenv("VLLM_LOOPED_NUM_PASSES", "99")
    with pytest.raises(ValueError, match="exceeds checkpoint max_passes"):
        load_loop_runtime()


def test_t1_runtime_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_LOOPED_CKPT", str(CKPT))
    rt = load_loop_runtime(num_passes=1)
    assert rt.num_passes == 1
    expected_asserts(rt.loop_config)
    assert json.loads(CKPT.with_suffix(".json").read_text(encoding="utf-8"))["loop_config"]["max_passes"] >= 3
