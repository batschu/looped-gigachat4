"""Load ckpt_final.safetensors and fold pass/rem LoRA gates for a fixed T."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set, Tuple

import torch
from safetensors.torch import load_file

from vllm_looped_gigachat4.layers import clamp_slot


def _k(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


@dataclass
class LoopRuntime:
    loop_config: Dict[str, Any]
    num_passes: int
    max_slot: Optional[int]
    tensors: Dict[str, torch.Tensor]
    consumed: Set[str]


def _require_ckpt_path() -> Tuple[Path, Path]:
    spec = os.environ.get("VLLM_LOOPED_CKPT", "").strip()
    if not spec:
        raise ValueError("VLLM_LOOPED_CKPT must point at ckpt_final.safetensors")
    if ":" in spec and not Path(spec).exists():
        raise ValueError(f"Hub specs are not used at runtime; pass a local path, got {spec!r}")
    ckpt = Path(spec)
    meta = ckpt.with_suffix(".json")
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    if not meta.is_file():
        raise FileNotFoundError(meta)
    return ckpt, meta


def load_loop_runtime(*, num_passes: Optional[int] = None) -> LoopRuntime:
    ckpt, meta_path = _require_ckpt_path()
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = dict(payload["loop_config"])
    env_t = os.environ.get("VLLM_LOOPED_NUM_PASSES", "").strip()
    t = int(num_passes) if num_passes is not None else (int(env_t) if env_t else 2)
    max_passes = int(cfg.get("max_passes", max(2, int(cfg.get("num_passes", 2)))))
    if t < 1:
        raise ValueError(f"VLLM_LOOPED_NUM_PASSES must be >= 1, got {t}")
    if t > max_passes:
        raise ValueError(f"VLLM_LOOPED_NUM_PASSES={t} exceeds checkpoint max_passes={max_passes}")
    t_max = cfg.get("t_max")
    max_slot = (int(t_max) - 2) if t_max is not None else None
    tensors = load_file(str(ckpt), device="cpu")
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    return LoopRuntime(
        loop_config=cfg,
        num_passes=t,
        max_slot=max_slot,
        tensors=tensors,
        consumed=set(),
    )


def expected_asserts(cfg: Dict[str, Any]) -> None:
    """Handoff numbers are asserts, not silent defaults."""
    checks = {
        "core_start": 8,
        "core_end": 20,
        "mode": "gated_workspace",
        "mixer_rank": 128,
        "entry_rank": 128,
        "lora_rank": 16,
        "lora_alpha": 32.0,
        "lora_targets": "routing_and_out",
        "router_lora_rank": 16,
        "coda_lora_rank": 16,
        "coda_lora_layers": 8,
        "per_pass_conditioning": True,
        "token_adaptive_gates": True,
        "enable_depth_attn": True,
        "depth_attn_rank": 32,
        "mhc_num_streams": 2,
        "mhc_sinkhorn_iters": 20,
        "pass_specific_lora_rank": 4,
        "router_pass_bias": True,
        "loop_cd_thinking": True,
        "think_start_id": 128014,
        "think_end_id": 128015,
    }
    for key, want in checks.items():
        got = cfg.get(key)
        if got != want:
            raise ValueError(f"checkpoint loop_config.{key}={got!r} != expected {want!r}")


def fold_linear_lora(
    tensors: Dict[str, torch.Tensor],
    prefix: str,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    max_slot: Optional[int],
    *,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    a = tensors[_k(prefix, "lora_a")]
    b = tensors[_k(prefix, "lora_b")]
    rank = int(a.shape[0])
    scale = (float(alpha) / float(rank)) if rank > 0 and alpha > 0.0 else 1.0
    if p_idx is not None and rem_idx is not None and _k(prefix, "pass_delta") in tensors:
        cap = int(tensors[_k(prefix, "pass_delta")].shape[0])
        pi = clamp_slot(p_idx, cap, max_slot)
        ri = clamp_slot(rem_idx, cap, max_slot)
        gate = 1.0 + tensors[_k(prefix, "pass_delta")][pi] + tensors[_k(prefix, "rem_delta")][ri]
        b = b * gate.unsqueeze(0)
    b = b * scale
    a_ps = b_ps = None
    if p_idx is not None and _k(prefix, "pass_lora_a") in tensors:
        cap = int(tensors[_k(prefix, "pass_lora_a")].shape[0])
        pi_s = clamp_slot(p_idx, cap, max_slot)
        a_ps = tensors[_k(prefix, "pass_lora_a")][pi_s]
        ps_rank = int(a_ps.shape[0])
        ps_scale = (float(alpha) / float(ps_rank)) if ps_rank > 0 and alpha > 0.0 else 1.0
        b_ps = tensors[_k(prefix, "pass_lora_b")][pi_s] * ps_scale
    return a, b, a_ps, b_ps


def apply_folded_lora(
    x: torch.Tensor,
    y: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    lora_a_ps: Optional[torch.Tensor] = None,
    lora_b_ps: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    dt = y.dtype
    xf = x.to(dtype=dt)
    delta = F_linear(xf, lora_a.to(dtype=dt), lora_b.to(dtype=dt))
    if lora_a_ps is not None and lora_b_ps is not None:
        delta = delta + F_linear(xf, lora_a_ps.to(dtype=dt), lora_b_ps.to(dtype=dt))
    return y + delta.to(dtype=y.dtype)


def F_linear(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.linear(torch.nn.functional.linear(x, a), b)


def fold_router(
    tensors: Dict[str, torch.Tensor],
    prefix: str,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    max_slot: Optional[int],
    *,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    a = tensors[_k(prefix, "lora_a")]
    b = tensors[_k(prefix, "lora_b")]
    rank = int(a.shape[0])
    scale = (float(alpha) / float(rank)) if rank > 0 and alpha > 0.0 else 1.0
    pi = ri = None
    if p_idx is not None and rem_idx is not None and _k(prefix, "pass_delta") in tensors:
        cap = int(tensors[_k(prefix, "pass_delta")].shape[0])
        pi = clamp_slot(p_idx, cap, max_slot)
        ri = clamp_slot(rem_idx, cap, max_slot)
        gate = 1.0 + tensors[_k(prefix, "pass_delta")][pi] + tensors[_k(prefix, "rem_delta")][ri]
        b = b * gate.unsqueeze(0)
    b = b * scale
    bias = None
    if pi is not None and _k(prefix, "pass_router_bias") in tensors:
        bias = tensors[_k(prefix, "pass_router_bias")][pi] + tensors[_k(prefix, "rem_router_bias")][ri]
    return a, b, bias


def mark_consumed(runtime: LoopRuntime, keys: Iterable[str]) -> None:
    runtime.consumed.update(keys)


def unused_keys(runtime: LoopRuntime) -> Set[str]:
    return set(runtime.tensors) - runtime.consumed


def consume_prefix(runtime: LoopRuntime, prefix: str) -> None:
    runtime.consumed.update(k for k in runtime.tensors if k == prefix or k.startswith(prefix + "."))
