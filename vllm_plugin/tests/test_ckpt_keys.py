"""Every checkpoint key must have a sink in the plugin loader."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from safetensors import safe_open

PLUGIN = Path(__file__).resolve().parents[1]
if str(PLUGIN) not in sys.path:
    sys.path.insert(0, str(PLUGIN))

from vllm_looped_gigachat4.adapters import expected_asserts  # noqa: E402

CKPT = Path(r"E:\looped-gigachat4\trained_bf16_v2\export_v2\ckpt_final.safetensors")
META = CKPT.with_suffix(".json")


def test_ckpt_loop_config_matches_handoff() -> None:
    cfg = json.loads(META.read_text(encoding="utf-8"))["loop_config"]
    expected_asserts(cfg)


def test_all_keys_are_classified() -> None:
    f = safe_open(str(CKPT), framework="pt", device="cpu")
    keys = list(f.keys())
    prefixes = (
        "workspace_entry.",
        "depth_attn.",
        "mhc_mixer.",
        "core_steps.",
        "core_loras.",
        "coda_loras.",
        "dflash_bridges.",
    )
    unknown = [k for k in keys if not any(k.startswith(p) for p in prefixes)]
    assert unknown == []
    assert any(k.startswith("core_loras.3.self_attn.q_a_proj.") for k in keys)
    assert any(k.startswith("core_loras.0.self_attn.in_proj_qkvz.") for k in keys)
    assert any(k.endswith("pass_lora_a") for k in keys)
    assert any("pass_router_bias" in k for k in keys)
