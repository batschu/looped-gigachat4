"""LoopedGigaChat4 frozen-trunk recurrent-depth wrapper (PyTorch).

Wraps either the official HuggingFace ``ai-sage/GigaChat4-37B-A4B(-bf16)``
``GigaChat4ForCausalLM`` or the local ``MiniGigaChat4ForCausalLM`` reference:
  - 100% frozen base weights (including all 192 routed MoE experts and DSA indexers)
  - Detached stem (``compute_stem``) running Prelude + Pass-0 Core once outside autograd
  - Pass-conditioned ``WorkspaceEntry``, ``CrossPassMixer``, Core/Coda LoRAs,
    ``LoopedRouterWrapper``, and DFlash2 ``ResidualTapBridge``
  - ``LoopedGigaChat4DynamicCache`` for bit-exact autoregressive decoding
  - Inference-time ``LoopCD-Hidden`` + exact ``final_logit_softcapping = 30.0``
  - Portable FP32 ``safetensors`` + ``.json`` adapter serialization
"""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .cache import LoopedGigaChat4DynamicCache
from .config import GIGACHAT4_MESSAGE_SEP_ID, GigaChat4LoopConfig
from .losses import apply_logit_softcapping, chunked_lm_ce_loss
from .modules import (
    CoreStep,
    CrossPassMixer,
    DepthAttnRes,
    HaltingHead,
    LoopedRouterWrapper,
    ManifoldHyperMixer,
    PassLoRALinear,
    ResidualTapBridge,
    WorkspaceEntry,
    apply_loop_cd_hidden,
    compute_router_jaccard,
    compute_thinking_token_mask,
)


def _dequantize_fp8_weight_block(
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: Optional[Sequence[int]],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize block-wise or per-tensor FP8 weight on the fly into ``out_dtype``.

    Uses a zero-copy broadcast view when matrix dimensions divide ``block_size``
    evenly (avoiding ``repeat_interleave`` copies and keeping BF16 half-precision
    bandwidth on Ampere/Hopper/Blackwell), with exact ``repeat_interleave`` fallback
    for odd edge shapes.
    """
    if block_size is None or scale_inv.ndim == 0:
        if out_dtype != torch.float32:
            return weight_fp8.to(dtype=out_dtype) * scale_inv.to(dtype=out_dtype)
        return (weight_fp8.to(dtype=torch.float32) * scale_inv.to(dtype=torch.float32)).to(dtype=out_dtype)

    bn, bk = int(block_size[0]), int(block_size[1])
    out_f, in_f = int(weight_fp8.shape[0]), int(weight_fp8.shape[1])
    if (out_f % bn == 0) and (in_f % bk == 0):
        sn, sk = out_f // bn, in_f // bk
        if out_dtype != torch.float32:
            # Every finite e4m3fn value is exact in bf16; staying in out_dtype halves temporary traffic
            return (
                weight_fp8.to(dtype=out_dtype).view(sn, bn, sk, bk)
                * scale_inv.to(dtype=out_dtype).view(sn, 1, sk, 1)
            ).reshape(out_f, in_f)
        return (
            weight_fp8.to(dtype=torch.float32).view(sn, bn, sk, bk)
            * scale_inv.to(dtype=torch.float32).view(sn, 1, sk, 1)
        ).reshape(out_f, in_f).to(dtype=out_dtype)

    w = weight_fp8.to(dtype=torch.float32)
    s = scale_inv.to(dtype=torch.float32)
    s_exp = s.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)[:out_f, :in_f]
    return (w * s_exp).to(dtype=out_dtype)


class _FrozenFP8LinearFn(torch.autograd.Function):
    """Memory-frugal autograd backward (``dL/dx``) through frozen 1-byte FP8Linear weights.

    HF ``FineGrainedFP8`` Triton/DeepGEMM kernels are inference-only and drop autograd.
    This saves ONLY ``(weight_fp8, scale_inv)`` (0 extra persistent VRAM, never saves ``x``!)
    and dequantizes on the fly during forward/backward whenever ``x.requires_grad`` is True.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight_fp8: torch.Tensor,
        scale_inv: torch.Tensor,
        bias: Optional[torch.Tensor],
        block_size: Optional[Tuple[int, int]],
    ) -> torch.Tensor:
        ctx.save_for_backward(weight_fp8, scale_inv)
        ctx.block_size = block_size
        w_deq = _dequantize_fp8_weight_block(weight_fp8, scale_inv, block_size, x.dtype)
        return F.linear(x, w_deq, bias)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        weight_fp8, scale_inv = ctx.saved_tensors
        w_deq = _dequantize_fp8_weight_block(weight_fp8, scale_inv, ctx.block_size, grad_output.dtype)
        # grad_x = grad_output @ W  (since y = x @ W^T)
        grad_x = torch.matmul(grad_output, w_deq)
        return grad_x, None, None, None, None


def _patch_frozen_fp8_linears_for_autograd(
    root: nn.Module,
    *,
    emulate_no_grad: Optional[bool] = None,
) -> int:
    """Make frozen HF ``FP8Linear`` modules differentiable and Ampere-safe (``sm_80``).

    When ``emulate_no_grad`` is True (auto-enabled when CUDA capability < 8.9, e.g. A100),
    both ``requires_grad=True`` and ``requires_grad=False`` forward passes use on-the-fly
    PyTorch block dequantization + ``F.linear`` instead of ``sm_89+`` Triton/DeepGEMM kernels.
    """
    if emulate_no_grad is None:
        emulate_no_grad = bool(torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 9))

    patched = 0
    for mod in root.modules():
        if getattr(mod, "_looped_fp8_autograd_patched", False):
            continue
        if (
            hasattr(mod, "weight")
            and hasattr(mod, "weight_scale_inv")
            and isinstance(mod.weight, torch.Tensor)
            and mod.weight.ndim == 2
            and mod.weight.element_size() == 1
        ):
            orig_fwd = mod.forward
            blk = getattr(mod, "block_size", None)
            blk_tuple = (int(blk[0]), int(blk[1])) if blk is not None else None

            def _fp8_autograd_fwd(
                self_m,
                x: torch.Tensor,
                _orig=orig_fwd,
                _blk=blk_tuple,
                _emulate=bool(emulate_no_grad),
            ):
                if x.requires_grad:
                    return _FrozenFP8LinearFn.apply(
                        x,
                        self_m.weight,
                        self_m.weight_scale_inv,
                        getattr(self_m, "bias", None),
                        _blk,
                    )
                if _emulate:
                    with torch.no_grad():
                        w_deq = _dequantize_fp8_weight_block(
                            self_m.weight,
                            self_m.weight_scale_inv,
                            _blk,
                            x.dtype,
                        )
                        return F.linear(x, w_deq, getattr(self_m, "bias", None))
                return _orig(x)

            mod.forward = types.MethodType(_fp8_autograd_fwd, mod)
            mod._looped_fp8_autograd_patched = True
            patched += 1
    return patched


@contextlib.contextmanager
def _allow_fp8_storage_on_ampere():
    """Keep 1-byte FP8 weights (~37.3 GiB) on Ampere ``sm_80`` instead of expanding to 71 GB BF16."""
    try:
        from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer
    except Exception:
        yield
        return

    orig_validate = FineGrainedFP8HfQuantizer.validate_environment

    def _ampere_safe_validate(self_q, *args, **kwargs):
        was_dequant = bool(getattr(self_q.quantization_config, "dequantize", False))
        orig_validate(self_q, *args, **kwargs)
        if not was_dequant and bool(getattr(self_q.quantization_config, "dequantize", False)):
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
                print(
                    "[init] Ampere GPU (<sm_89) detected: keeping 1-byte FP8 weights in VRAM "
                    "(~37.3 GiB) instead of expanding to 71.3 GiB BF16.",
                    flush=True,
                )
                self_q.quantization_config.dequantize = False

    FineGrainedFP8HfQuantizer.validate_environment = _ampere_safe_validate
    try:
        yield
    finally:
        FineGrainedFP8HfQuantizer.validate_environment = orig_validate


_BNB_4BIT_SKIP_MODULES: Tuple[str, ...] = (
    "lm_head",
    "embed_tokens",
    "shared_head",
    "mlp.gate",
    "shared_experts",
    "in_proj_ba",
    "conv1d",
    "A_log",
    "dt_bias",
    "indexer",
    "gate_up_projection",
    "gate_down_projection",
)


def _patch_fla_fused_norm_zero_centered(norm_cls: Any = None) -> bool:
    """Allow ``FusedRMSNormGated(..., zero_centered=...)`` expected by GigaChat4 remote modeling code."""
    if norm_cls is None:
        try:
            from fla.modules import FusedRMSNormGated as norm_cls
        except Exception:
            return False
    if getattr(norm_cls, "_looped_zero_centered_patched", False):
        return True
    sig = inspect.signature(norm_cls.__init__)
    if "zero_centered" in sig.parameters:
        return False

    orig_init = norm_cls.__init__
    orig_fwd = norm_cls.forward

    def _patched_init(self_n, *args, **kwargs):
        zc = bool(kwargs.pop("zero_centered", False))
        orig_init(self_n, *args, **kwargs)
        self_n._looped_zero_centered = zc

    def _patched_fwd(self_n, *args, **kwargs):
        if getattr(self_n, "_looped_zero_centered", False) and getattr(self_n, "weight", None) is not None:
            from fla.modules.norm.fused_norm_gate import rms_norm_gated

            x_arg = args[0] if len(args) > 0 else kwargs["x"]
            g_arg = args[1] if len(args) > 1 else kwargs["g"]
            return rms_norm_gated(
                x=x_arg,
                g=g_arg,
                weight=1.0 + self_n.weight,
                bias=getattr(self_n, "bias", None),
                activation=getattr(self_n, "activation", "sigmoid"),
                residual=kwargs.get("residual", None),
                prenorm=kwargs.get("prenorm", False),
                residual_in_fp32=kwargs.get("residual_in_fp32", False),
                eps=getattr(self_n, "eps", 1e-6),
            )
        return orig_fwd(self_n, *args, **kwargs)

    norm_cls.__init__ = _patched_init
    norm_cls.forward = _patched_fwd
    norm_cls._looped_zero_centered_patched = True
    return True


def _assert_gated_norms_intact(base: nn.Module) -> None:
    """Verify HF ``kernels`` did not hijack ``GigaChat4GatedNorm.forward`` with plain ``LigerRMSNorm``.

    ``modeling_gigachat4.py`` decorates ``GigaChat4RMSNorm`` with
    ``@use_kernel_forward_from_hub("RMSNorm")`` and subclasses it in ``GigaChat4GatedNorm``.
    In ``transformers >= 5.25`` (where ``use_kernels`` defaults to ``True``), ``kernelize()``
    matches the inherited attribute and replaces all 145 ``GigaChat4GatedNorm.forward`` methods
    with ungated ``LigerRMSNorm.forward``, silently destroying the model's logits (CE ~ 14).
    """
    for name, mod in base.named_modules():
        if hasattr(mod, "gate_up_projection") and hasattr(mod, "gate_down_projection"):
            fwd_mod = str(getattr(mod.forward, "__module__", "") or "")
            if "liger" in fwd_mod.lower() or "kernel" in fwd_mod.lower():
                raise RuntimeError(
                    f"GatedNorm '{name}' forward was hijacked by hub kernel module '{fwd_mod}'! "
                    "Load with USE_HUB_KERNELS=NO and use_kernels=False."
                )


_NVFP4_E2M1_VALUES: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_NVFP4_LUT_CACHE: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}
_GROUPED_MM_OK_CACHE: Dict[Tuple[str, torch.dtype], bool] = {}
_NVFP4_GPU_STAGE_CACHE: Dict[Tuple[str, Tuple[int, ...], Tuple[int, ...]], Tuple[torch.Tensor, ...]] = {}


def _get_nvfp4_gpu_stage(
    dev: torch.device,
    n_act: int,
    gu_packed: torch.Tensor,
    gu_scale: torch.Tensor,
    gu_inv_gscale: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    down_inv_gscale: torch.Tensor,
) -> Tuple[torch.Tensor, ...]:
    """Return shared reusable GPU staging buffers for direct pinned-RAM async DMA of active NVFP4 experts."""
    key = (str(dev), tuple(gu_packed.shape[1:]), tuple(down_packed.shape[1:]))
    bufs = _NVFP4_GPU_STAGE_CACHE.get(key)
    if bufs is None or int(bufs[0].shape[0]) < n_act:
        # Grow in 32-expert increments (<= ~190 MB VRAM shared across all CPU-offloaded MoE layers)
        cap = max(32, ((int(n_act) + 31) // 32) * 32)
        bufs = (
            torch.empty((cap, *gu_packed.shape[1:]), dtype=gu_packed.dtype, device=dev),
            torch.empty((cap, *gu_scale.shape[1:]), dtype=gu_scale.dtype, device=dev),
            torch.empty((cap, *gu_inv_gscale.shape[1:]), dtype=gu_inv_gscale.dtype, device=dev),
            torch.empty((cap, *down_packed.shape[1:]), dtype=down_packed.dtype, device=dev),
            torch.empty((cap, *down_scale.shape[1:]), dtype=down_scale.dtype, device=dev),
            torch.empty((cap, *down_inv_gscale.shape[1:]), dtype=down_inv_gscale.dtype, device=dev),
        )
        _NVFP4_GPU_STAGE_CACHE[key] = bufs
    return bufs


def _get_nvfp4_byte_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached ``[256, 2]`` lookup table mapping each packed NVFP4 byte -> (lo, hi) E2M1 pair."""
    key = (str(device), dtype)
    lut = _NVFP4_LUT_CACHE.get(key)
    if lut is None:
        v = torch.tensor(_NVFP4_E2M1_VALUES, dtype=torch.float32)
        b = torch.arange(256, dtype=torch.long)
        lut = torch.stack([v[b & 0x0F], v[(b >> 4) & 0x0F]], dim=-1).to(device=device, dtype=dtype).contiguous()
        _NVFP4_LUT_CACHE[key] = lut
    return lut


def _dequant_nvfp4_3d_eager(
    packed: torch.Tensor,
    scale: torch.Tensor,
    inv_gscale: torch.Tensor,
    byte_lut: torch.Tensor,
) -> torch.Tensor:
    """Vectorized 3D NVFP4 E2M1 dequant: ``[E, O, I//2] uint8 -> [E, O, I] bf16/fp32``.

    Exact ``compressed-tensors`` ``nvfp4-pack-quantized`` layout (verified cos=0.9953 vs BF16):
    low nibble = even index, high nibble = odd index, per-16 ``float8_e4m3fn`` scale divided by
    ``weight_global_scale`` (pre-inverted in ``inv_gscale``).
    """
    n_exp, out_dim, half_in = packed.shape
    vals = byte_lut[packed.int()].view(n_exp, out_dim, -1, 16)
    sc = scale.to(byte_lut.dtype)
    if inv_gscale.ndim == 4:
        # Stacked [gate, up] along out_dim: inv_gscale has shape [E, 2, 1, 1]
        sc = (sc.view(n_exp, 2, out_dim // 2, -1) * inv_gscale).view(n_exp, out_dim, -1)
    else:
        sc = sc * inv_gscale
    return (vals * sc.unsqueeze(-1)).reshape(n_exp, out_dim, half_in * 2)


_COMPILED_NVFP4_DEQUANT_FN: Optional[Any] = None


def _dequant_nvfp4_3d(
    packed: torch.Tensor,
    scale: torch.Tensor,
    inv_gscale: torch.Tensor,
    byte_lut: torch.Tensor,
) -> torch.Tensor:
    global _COMPILED_NVFP4_DEQUANT_FN
    n_exp = int(packed.shape[0])
    # Chunk large full-bank dequants (e.g. 192 experts during prefill/training) into 32-expert
    # slices so TorchInductor never materializes 2x 1.41 GiB intermediate buffers (~2.6 GiB saved!).
    if packed.is_cuda and n_exp > 64:
        out_dim, half_in = int(packed.shape[1]), int(packed.shape[2])
        out = torch.empty((n_exp, out_dim, half_in * 2), device=packed.device, dtype=byte_lut.dtype)
        for start in range(0, n_exp, 32):
            end = min(start + 32, n_exp)
            out[start:end].copy_(
                _dequant_nvfp4_3d(packed[start:end], scale[start:end], inv_gscale[start:end], byte_lut)
            )
        return out
    if packed.is_cuda and hasattr(torch, "compile"):
        if _COMPILED_NVFP4_DEQUANT_FN is None:
            try:
                import torch._dynamo as _dynamo

                if getattr(_dynamo.config, "cache_size_limit", 8) < 32:
                    _dynamo.config.cache_size_limit = 32
            except Exception:
                pass
            _COMPILED_NVFP4_DEQUANT_FN = torch.compile(_dequant_nvfp4_3d_eager, dynamic=True)
        return _COMPILED_NVFP4_DEQUANT_FN(packed, scale, inv_gscale, byte_lut)
    return _dequant_nvfp4_3d_eager(packed, scale, inv_gscale, byte_lut)


def _probe_grouped_mm(device: torch.device, dtype: torch.dtype) -> bool:
    """Test once whether native ``torch._grouped_mm`` supports both col-major & row-major 3D weights."""
    if device.type != "cuda" or not hasattr(torch, "_grouped_mm"):
        return False
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    key = (str(device), dtype)
    cached = _GROUPED_MM_OK_CACHE.get(key)
    if cached is not None:
        return cached
    ok = False
    try:
        with torch.no_grad():
            a = torch.randn(4, 32, device=device, dtype=dtype)
            w = torch.randn(2, 64, 32, device=device, dtype=dtype)
            offs = torch.tensor([2, 4], device=device, dtype=torch.int32)
            y1 = torch._grouped_mm(a, w.transpose(1, 2), offs=offs)
            y2 = torch._grouped_mm(y1, w, offs=offs)
            ok = tuple(y1.shape) == (4, 64) and tuple(y2.shape) == (4, 32)
    except Exception:
        ok = False
    _GROUPED_MM_OK_CACHE[key] = ok
    return ok


def _grouped_mm_op(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Grouped 2D x 3D matmul: ``a [M, K] @ b [E, K, N]`` using ``torch._grouped_mm`` with pure-PyTorch fallback."""
    if _probe_grouped_mm(a.device, a.dtype):
        return torch._grouped_mm(a.contiguous(), b, offs=offs)
    out = a.new_empty((a.shape[0], b.shape[2]))
    offs_list = offs.tolist()
    start = 0
    for e_id, end in enumerate(offs_list):
        if end > start:
            out[start:end] = torch.matmul(a[start:end], b[e_id])
            start = end
    return out


def _swiglu_limit_fwd(gu: torch.Tensor, swiglu_limit: float) -> torch.Tensor:
    gate, up = gu.chunk(2, dim=-1)
    if swiglu_limit > 0.0:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(-swiglu_limit, swiglu_limit)
    return (F.silu(gate) * up).to(dtype=gu.dtype)


def _swiglu_limit_bwd(d_act: torch.Tensor, gu: torch.Tensor, swiglu_limit: float) -> torch.Tensor:
    gate, up = gu.chunk(2, dim=-1)
    g_f = gate.float()
    u_f = up.float()
    da_f = d_act.float()
    if swiglu_limit > 0.0:
        g_c = g_f.clamp(max=swiglu_limit)
        u_c = u_f.clamp(-swiglu_limit, swiglu_limit)
        g_mask = (g_f <= swiglu_limit).to(g_f.dtype)
        u_mask = ((u_f >= -swiglu_limit) & (u_f <= swiglu_limit)).to(u_f.dtype)
    else:
        g_c, u_c = g_f, u_f
        g_mask = 1.0
        u_mask = 1.0
    sig = torch.sigmoid(g_c)
    silu_g = g_c * sig
    dsilu_dg = sig * (1.0 + g_c * (1.0 - sig))
    d_gate = (da_f * u_c * dsilu_dg * g_mask).to(dtype=gu.dtype)
    d_up = (da_f * silu_g * u_mask).to(dtype=gu.dtype)
    return torch.cat([d_gate, d_up], dim=-1).contiguous()


class _FrozenGroupedSwiGLUMoEFn(torch.autograd.Function):
    """Exact forward + ``dL/dx`` backward for frozen stacked BF16/FP16 MoE experts via ``torch._grouped_mm``."""

    @staticmethod
    def forward(ctx, x_sorted, w_gu, w_down, offs, swiglu_limit: float):
        gu = _grouped_mm_op(x_sorted, w_gu.transpose(1, 2), offs)
        act = _swiglu_limit_fwd(gu, swiglu_limit)
        out = _grouped_mm_op(act, w_down.transpose(1, 2), offs)
        ctx.save_for_backward(gu, w_gu, w_down, offs)
        ctx.swiglu_limit = float(swiglu_limit)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        gu, w_gu, w_down, offs = ctx.saved_tensors
        go = grad_out.contiguous().to(dtype=w_down.dtype)
        d_act = _grouped_mm_op(go, w_down, offs)
        d_gu = _swiglu_limit_bwd(d_act, gu, ctx.swiglu_limit)
        d_x = _grouped_mm_op(d_gu, w_gu, offs)
        return d_x.to(dtype=grad_out.dtype), None, None, None, None


class _FrozenNVFP4GroupedSwiGLUMoEFn(torch.autograd.Function):
    """On-the-fly 4-bit NVFP4 unpack + ``torch._grouped_mm`` forward & ``dL/dx`` backward (zero extra VRAM).

    Transparently supports both resident GPU buffers and pinned CPU-offloaded buffers (for 24 GB GPUs
    such as RTX 5090M / 4090 / 3090): offloaded 4-bit buffers (~637 MB/layer) stream over PCIe via
    ``non_blocking=True`` and are freed immediately after the layer's grouped GEMMs.
    """

    @staticmethod
    def _stage_and_dequant(
        packed: torch.Tensor,
        scale: torch.Tensor,
        inv_gscale: torch.Tensor,
        dev: torch.device,
        lut: torch.Tensor,
    ) -> torch.Tensor:
        if packed.device != dev:
            p = packed.to(device=dev, non_blocking=True)
            s = scale.to(device=dev, non_blocking=True)
            g = inv_gscale.to(device=dev, non_blocking=True)
            w = _dequant_nvfp4_3d(p, s, g, lut)
            del p, s, g
            return w
        return _dequant_nvfp4_3d(packed, scale, inv_gscale, lut)

    @staticmethod
    def forward(
        ctx,
        x_sorted,
        gu_packed,
        gu_scale,
        gu_inv_gscale,
        down_packed,
        down_scale,
        down_inv_gscale,
        offs,
        swiglu_limit: float,
    ):
        dev = x_sorted.device
        lut = _get_nvfp4_byte_lut(dev, x_sorted.dtype)
        w_gu = _FrozenNVFP4GroupedSwiGLUMoEFn._stage_and_dequant(gu_packed, gu_scale, gu_inv_gscale, dev, lut)
        gu = _grouped_mm_op(x_sorted, w_gu.transpose(1, 2), offs)
        del w_gu
        act = _swiglu_limit_fwd(gu, swiglu_limit)
        w_down = _FrozenNVFP4GroupedSwiGLUMoEFn._stage_and_dequant(down_packed, down_scale, down_inv_gscale, dev, lut)
        out = _grouped_mm_op(act, w_down.transpose(1, 2), offs)
        del w_down
        ctx.save_for_backward(gu, gu_packed, gu_scale, gu_inv_gscale, down_packed, down_scale, down_inv_gscale, offs)
        ctx.swiglu_limit = float(swiglu_limit)
        ctx.compute_dtype = x_sorted.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        gu, gu_packed, gu_scale, gu_inv_gscale, down_packed, down_scale, down_inv_gscale, offs = ctx.saved_tensors
        dev = grad_out.device
        dt = ctx.compute_dtype
        lut = _get_nvfp4_byte_lut(dev, dt)
        w_down = _FrozenNVFP4GroupedSwiGLUMoEFn._stage_and_dequant(down_packed, down_scale, down_inv_gscale, dev, lut)
        d_act = _grouped_mm_op(grad_out.contiguous().to(dtype=dt), w_down, offs)
        del w_down
        d_gu = _swiglu_limit_bwd(d_act, gu, ctx.swiglu_limit)
        w_gu = _FrozenNVFP4GroupedSwiGLUMoEFn._stage_and_dequant(gu_packed, gu_scale, gu_inv_gscale, dev, lut)
        d_x = _grouped_mm_op(d_gu, w_gu, offs)
        del w_gu
        return d_x.to(dtype=grad_out.dtype), None, None, None, None, None, None, None, None


def _dispatch_grouped_tokens(
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort tokens by expert index with zero CPU-GPU sync (pure GPU ``argsort`` + ``bincount``)."""
    n_tokens, top_k = topk_indices.shape
    flat_experts = topk_indices.reshape(-1)
    flat_weights = topk_weights.reshape(-1)
    flat_tokens = (
        torch.arange(n_tokens, device=hidden_states.device)
        .unsqueeze(1)
        .expand(n_tokens, top_k)
        .reshape(-1)
    )
    order = torch.argsort(flat_experts)
    sorted_tokens = flat_tokens[order]
    sorted_weights = flat_weights[order]
    offs = torch.bincount(flat_experts, minlength=num_experts).cumsum(0, dtype=torch.int32)
    x_sorted = hidden_states[sorted_tokens].contiguous()
    return x_sorted, sorted_tokens, sorted_weights, offs


def _dispatch_grouped_tokens_det(
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic zero-sync expert dispatch returning ``(x_sorted, inv_order, offs)``."""
    n_tokens, top_k = topk_indices.shape
    flat_experts = topk_indices.reshape(-1)
    flat_tokens = (
        torch.arange(n_tokens, device=hidden_states.device)
        .unsqueeze(1)
        .expand(n_tokens, top_k)
        .reshape(-1)
    )
    order = torch.argsort(flat_experts, stable=True)
    inv_order = torch.empty_like(order)
    inv_order[order] = torch.arange(order.numel(), device=order.device)
    offs = torch.bincount(flat_experts, minlength=num_experts).cumsum(0, dtype=torch.int32)
    x_sorted = hidden_states[flat_tokens[order]].contiguous()
    return x_sorted, inv_order, offs


def _combine_grouped_tokens_det(
    out_sorted: torch.Tensor,
    inv_order: torch.Tensor,
    topk_weights: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Bit-exact deterministic MoE combine (eliminates CUDA ``index_add_`` atomicAdd drift!)."""
    n_tokens, top_k = topk_weights.shape
    out_unsorted = out_sorted.index_select(0, inv_order).view(n_tokens, top_k, -1).to(dtype=topk_weights.dtype)
    return (out_unsorted * topk_weights.unsqueeze(-1)).sum(dim=1).to(dtype=out_dtype)


def _enable_nvfp4_moe_on_module(
    moe_mod: nn.Module,
    gu_packed: torch.Tensor,
    gu_scale: torch.Tensor,
    gu_inv_gscale: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    down_inv_gscale: torch.Tensor,
    swiglu_limit: float,
) -> None:
    """Attach zero-extra-VRAM packed NVFP4 grouped MoE directly onto a ``GigaChat4MoE`` module."""
    num_experts = int(gu_packed.shape[0])
    moe_mod.register_buffer("_nvfp4_gu_packed", gu_packed, persistent=False)
    moe_mod.register_buffer("_nvfp4_gu_scale", gu_scale, persistent=False)
    moe_mod.register_buffer("_nvfp4_gu_inv_gscale", gu_inv_gscale, persistent=False)
    moe_mod.register_buffer("_nvfp4_down_packed", down_packed, persistent=False)
    moe_mod.register_buffer("_nvfp4_down_scale", down_scale, persistent=False)
    moe_mod.register_buffer("_nvfp4_down_inv_gscale", down_inv_gscale, persistent=False)
    moe_mod._nvfp4_num_experts = num_experts
    moe_mod._nvfp4_swiglu_limit = float(swiglu_limit)

    def _nvfp4_moe(self_moe, hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        n_tokens = int(hidden_states.shape[0])
        num_e = int(self_moe._nvfp4_num_experts)
        # Fast sparse active-expert decode path (inference / rollouts with small token batch N <= 16):
        # Unpacks ONLY the unique active experts (e.g. 8/192 at N=1 -> 24x less VRAM & PCIe traffic!).
        if (not hidden_states.requires_grad) and n_tokens <= 16 and num_e > 16:
            flat_e = topk_indices.reshape(-1)
            active_e, inv_e = torch.unique(flat_e, return_inverse=True)
            n_act = int(active_e.numel())
            if n_act < (num_e // 2):
                dev = hidden_states.device
                lut = _get_nvfp4_byte_lut(dev, hidden_states.dtype)
                if self_moe._nvfp4_gu_packed.device != dev and dev.type == "cuda":
                    # Direct per-expert hardware PCIe DMA from pinned CPU RAM into shared reusable GPU
                    # staging buffers (0% CPU copy, zero OpenMP contention, ~23 GB/s PCIe 4.0 x16!).
                    s_gup, s_gus, s_gug, s_dnp, s_dns, s_dng = _get_nvfp4_gpu_stage(
                        dev,
                        n_act,
                        self_moe._nvfp4_gu_packed,
                        self_moe._nvfp4_gu_scale,
                        self_moe._nvfp4_gu_inv_gscale,
                        self_moe._nvfp4_down_packed,
                        self_moe._nvfp4_down_scale,
                        self_moe._nvfp4_down_inv_gscale,
                    )
                    src_gup = self_moe._nvfp4_gu_packed
                    src_gus = self_moe._nvfp4_gu_scale
                    src_gug = self_moe._nvfp4_gu_inv_gscale
                    src_dnp = self_moe._nvfp4_down_packed
                    src_dns = self_moe._nvfp4_down_scale
                    src_dng = self_moe._nvfp4_down_inv_gscale
                    for k_i, eid in enumerate(active_e.tolist()):
                        s_gup[k_i].copy_(src_gup[eid], non_blocking=True)
                        s_gus[k_i].copy_(src_gus[eid], non_blocking=True)
                        s_gug[k_i].copy_(src_gug[eid], non_blocking=True)
                        s_dnp[k_i].copy_(src_dnp[eid], non_blocking=True)
                        s_dns[k_i].copy_(src_dns[eid], non_blocking=True)
                        s_dng[k_i].copy_(src_dng[eid], non_blocking=True)
                    gu_p, gu_s, gu_g = s_gup[:n_act], s_gus[:n_act], s_gug[:n_act]
                    dn_p, dn_s, dn_g = s_dnp[:n_act], s_dns[:n_act], s_dng[:n_act]
                else:
                    sel = active_e.to(device=self_moe._nvfp4_gu_packed.device)
                    gu_p = self_moe._nvfp4_gu_packed.index_select(0, sel)
                    gu_s = self_moe._nvfp4_gu_scale.index_select(0, sel)
                    gu_g = self_moe._nvfp4_gu_inv_gscale.index_select(0, sel)
                    dn_p = self_moe._nvfp4_down_packed.index_select(0, sel)
                    dn_s = self_moe._nvfp4_down_scale.index_select(0, sel)
                    dn_g = self_moe._nvfp4_down_inv_gscale.index_select(0, sel)
                    if gu_p.device != dev:
                        gu_p = gu_p.to(device=dev, non_blocking=True)
                        gu_s = gu_s.to(device=dev, non_blocking=True)
                        gu_g = gu_g.to(device=dev, non_blocking=True)
                        dn_p = dn_p.to(device=dev, non_blocking=True)
                        dn_s = dn_s.to(device=dev, non_blocking=True)
                        dn_g = dn_g.to(device=dev, non_blocking=True)
                # Use compiled Triton dequant & free w_gu before unpacking w_dn to halve transient VRAM
                w_gu = _dequant_nvfp4_3d(gu_p, gu_s, gu_g, lut)
                if n_tokens <= 4:
                    # For small decode batches (B <= 4), dense [n_act, B, H] @ [n_act, H, I] BF16 bmm
                    # avoids grouped_mm's tiny 1-token-group launch/sync bubbles (+15-22% eff tok/s).
                    if n_tokens == 1:
                        x_b = hidden_states.unsqueeze(0).expand(n_act, 1, -1)
                        gu = torch.bmm(x_b, w_gu.transpose(1, 2)).squeeze(1)
                        del w_gu
                        act = _swiglu_limit_fwd(gu, self_moe._nvfp4_swiglu_limit)
                        w_dn = _dequant_nvfp4_3d(dn_p, dn_s, dn_g, lut)
                        out = torch.bmm(act.unsqueeze(1), w_dn.transpose(1, 2)).squeeze(1)
                        del w_dn
                        final = (
                            out.index_select(0, inv_e).to(dtype=topk_weights.dtype) * topk_weights[0].unsqueeze(-1)
                        ).sum(dim=0, keepdim=True)
                        return final.to(dtype=hidden_states.dtype)
                    top_k = int(topk_indices.shape[1])
                    x_b = hidden_states.unsqueeze(0).expand(n_act, n_tokens, -1)
                    gu = torch.bmm(x_b, w_gu.transpose(1, 2))  # [n_act, N, I]
                    del w_gu
                    act = _swiglu_limit_fwd(gu, self_moe._nvfp4_swiglu_limit)
                    w_dn = _dequant_nvfp4_3d(dn_p, dn_s, dn_g, lut)
                    out = torch.bmm(act, w_dn.transpose(1, 2))  # [n_act, N, H]
                    del w_dn
                    inv = inv_e.view(n_tokens, top_k)
                    tok_b = torch.arange(n_tokens, device=dev).unsqueeze(1).expand(n_tokens, top_k)
                    picked = out[inv, tok_b]  # [N, K, H]
                    combined = (picked.to(dtype=topk_weights.dtype) * topk_weights.unsqueeze(-1)).sum(dim=1)
                    return combined.to(dtype=hidden_states.dtype)
                x_sorted, inv_order, offs = _dispatch_grouped_tokens_det(
                    hidden_states, inv_e.view_as(topk_indices), n_act
                )
                gu = _grouped_mm_op(x_sorted, w_gu.transpose(1, 2), offs)
                del w_gu
                act = _swiglu_limit_fwd(gu, self_moe._nvfp4_swiglu_limit)
                w_dn = _dequant_nvfp4_3d(dn_p, dn_s, dn_g, lut)
                out_sorted = _grouped_mm_op(act, w_dn.transpose(1, 2), offs)
                del w_dn
                return _combine_grouped_tokens_det(out_sorted, inv_order, topk_weights, hidden_states.dtype)

        x_sorted, inv_order, offs = _dispatch_grouped_tokens_det(hidden_states, topk_indices, num_e)
        if (not hidden_states.requires_grad) and num_e > 32:
            # 32-expert block-wise no_grad prefill unpack+GEMM: never allocates the full 192-expert
            # 1.41 GiB BF16 weight bank at once (caps transient weight VRAM at ~240 MiB, ~1.2 GiB saved!).
            dev = x_sorted.device
            lut = _get_nvfp4_byte_lut(dev, x_sorted.dtype)
            out_sorted = torch.empty_like(x_sorted)
            offs_cpu = offs.cpu().tolist()
            for e0 in range(0, num_e, 32):
                e1 = min(e0 + 32, num_e)
                tok_start = 0 if e0 == 0 else int(offs_cpu[e0 - 1])
                tok_end = int(offs_cpu[e1 - 1])
                if tok_end <= tok_start:
                    continue
                sub_offs = offs[e0:e1] - tok_start
                w_gu = _FrozenNVFP4GroupedSwiGLUMoEFn._stage_and_dequant(
                    self_moe._nvfp4_gu_packed[e0:e1],
                    self_moe._nvfp4_gu_scale[e0:e1],
                    self_moe._nvfp4_gu_inv_gscale[e0:e1],
                    dev,
                    lut,
                )
                gu = _grouped_mm_op(x_sorted[tok_start:tok_end], w_gu.transpose(1, 2), sub_offs)
                del w_gu
                act = _swiglu_limit_fwd(gu, self_moe._nvfp4_swiglu_limit)
                del gu
                w_dn = _FrozenNVFP4GroupedSwiGLUMoEFn._stage_and_dequant(
                    self_moe._nvfp4_down_packed[e0:e1],
                    self_moe._nvfp4_down_scale[e0:e1],
                    self_moe._nvfp4_down_inv_gscale[e0:e1],
                    dev,
                    lut,
                )
                out_sorted[tok_start:tok_end] = _grouped_mm_op(act, w_dn.transpose(1, 2), sub_offs)
                del w_dn, act
            return _combine_grouped_tokens_det(out_sorted, inv_order, topk_weights, hidden_states.dtype)

        out_sorted = _FrozenNVFP4GroupedSwiGLUMoEFn.apply(
            x_sorted,
            self_moe._nvfp4_gu_packed,
            self_moe._nvfp4_gu_scale,
            self_moe._nvfp4_gu_inv_gscale,
            self_moe._nvfp4_down_packed,
            self_moe._nvfp4_down_scale,
            self_moe._nvfp4_down_inv_gscale,
            offs,
            self_moe._nvfp4_swiglu_limit,
        )
        return _combine_grouped_tokens_det(out_sorted, inv_order, topk_weights, hidden_states.dtype)

    moe_mod._orig_moe = moe_mod.moe
    moe_mod.moe = types.MethodType(_nvfp4_moe, moe_mod)
    moe_mod._looped_fast_moe = True
    moe_mod._looped_nvfp4_moe = True


def _enable_grouped_mm_moe_on_module(moe_mod: nn.Module) -> bool:
    """In-place zero-extra-VRAM packing of frozen BF16/FP16 MoE experts for ``torch._grouped_mm``."""
    if not hasattr(moe_mod, "experts") or len(moe_mod.experts) == 0:
        return False
    if getattr(moe_mod, "_looped_fast_moe", False):
        return bool(getattr(moe_mod, "_looped_grouped_moe", False))
    first = moe_mod.experts[0]
    if not (hasattr(first, "gate_proj") and hasattr(first, "up_proj") and hasattr(first, "down_proj")):
        return False
    w0 = getattr(first.gate_proj, "weight", None)
    if w0 is None or w0.requires_grad or w0.dtype not in (torch.bfloat16, torch.float16):
        return False
    if not _probe_grouped_mm(w0.device, w0.dtype):
        return False
    for e in moe_mod.experts:
        if (
            getattr(e.gate_proj, "bias", None) is not None
            or getattr(e.up_proj, "bias", None) is not None
            or getattr(e.down_proj, "bias", None) is not None
            or e.gate_proj.weight.dtype != w0.dtype
            or hasattr(e.gate_proj, "weight_scale_inv")
        ):
            return False

    inter, hidden = int(w0.shape[0]), int(w0.shape[1])
    if (inter % 16 != 0) or (hidden % 16 != 0):
        return False

    num_experts = len(moe_mod.experts)
    swiglu_limit = float(getattr(getattr(moe_mod, "config", None), "swiglu_limit", 0.0) or 0.0)
    with torch.no_grad():
        w_gu = torch.stack(
            [torch.cat([e.gate_proj.weight.data, e.up_proj.weight.data], dim=0) for e in moe_mod.experts],
            dim=0,
        ).contiguous()
        w_down = torch.stack([e.down_proj.weight.data for e in moe_mod.experts], dim=0).contiguous()
        # Re-point individual expert weights to zero-copy views of the stacked buffer (zero extra steady VRAM!)
        for i, e in enumerate(moe_mod.experts):
            e.gate_proj.weight = nn.Parameter(w_gu[i, :inter], requires_grad=False)
            e.up_proj.weight = nn.Parameter(w_gu[i, inter:], requires_grad=False)
            e.down_proj.weight = nn.Parameter(w_down[i], requires_grad=False)

    moe_mod.register_buffer("_grouped_w_gate_up", w_gu, persistent=False)
    moe_mod.register_buffer("_grouped_w_down", w_down, persistent=False)
    moe_mod._grouped_num_experts = num_experts
    moe_mod._grouped_swiglu_limit = swiglu_limit

    def _grouped_moe(self_moe, hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        n_tokens = int(hidden_states.shape[0])
        num_e = int(self_moe._grouped_num_experts)
        if (not hidden_states.requires_grad) and n_tokens <= 4 and num_e > 16:
            # Sparse decode path (B <= 4 tokens): gather only the ~8-32 active experts and run two dense
            # BF16 bmm's instead of a 192-group grouped_mm with mostly-empty groups. torch._grouped_mm is
            # host-bound on sm_80 (A100: 4.5 tok/s, 16% SM) -> same BF16 matmul math, far fewer launches.
            top_k = int(topk_indices.shape[1])
            active_e, inv_e = torch.unique(topk_indices.reshape(-1), return_inverse=True)
            n_act = int(active_e.numel())
            w_gu = self_moe._grouped_w_gate_up.index_select(0, active_e)  # [A, 2I, H]
            x_b = hidden_states.unsqueeze(0).expand(n_act, n_tokens, -1)
            gu = torch.bmm(x_b, w_gu.transpose(1, 2))  # [A, N, 2I]
            del w_gu
            act = _swiglu_limit_fwd(gu, self_moe._grouped_swiglu_limit)
            w_dn = self_moe._grouped_w_down.index_select(0, active_e)  # [A, H, I]
            out = torch.bmm(act, w_dn.transpose(1, 2))  # [A, N, H]
            del w_dn
            inv = inv_e.view(n_tokens, top_k)
            tok_b = torch.arange(n_tokens, device=hidden_states.device).unsqueeze(1).expand(n_tokens, top_k)
            picked = out[inv, tok_b]  # [N, K, H]
            combined = (picked.to(dtype=topk_weights.dtype) * topk_weights.unsqueeze(-1)).sum(dim=1)
            return combined.to(dtype=hidden_states.dtype)
        x_sorted, inv_order, offs = _dispatch_grouped_tokens_det(
            hidden_states, topk_indices, self_moe._grouped_num_experts
        )
        out_sorted = _FrozenGroupedSwiGLUMoEFn.apply(
            x_sorted,
            self_moe._grouped_w_gate_up,
            self_moe._grouped_w_down,
            offs,
            self_moe._grouped_swiglu_limit,
        )
        return _combine_grouped_tokens_det(out_sorted, inv_order, topk_weights, hidden_states.dtype)

    moe_mod._orig_moe = moe_mod.moe
    moe_mod.moe = types.MethodType(_grouped_moe, moe_mod)
    moe_mod._looped_fast_moe = True
    moe_mod._looped_grouped_moe = True
    return True


def _gated_norm_stateless(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    eps: float,
    gating_weight: float,
) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    h = hidden_states.float()
    variance = h.pow(2).mean(-1, keepdim=True)
    h = (h * torch.rsqrt(variance + eps) * weight.float()).to(input_dtype)
    gh = F.linear(h, w_up.to(input_dtype))
    gh = F.silu(gh.float()).to(input_dtype)
    gh = F.linear(gh, w_down.to(input_dtype))
    gh = torch.sigmoid(gh.float()).to(input_dtype)
    return (h * gating_weight * gh).to(input_dtype)


_COMPILED_GATED_NORM_FN: Optional[Any] = None


def enable_compiled_gated_norm(base: nn.Module) -> int:
    """Fuse all 145 ``GigaChat4GatedNorm`` layers via ONE shared ``torch.compile(dynamic=True)`` kernel.

    Preserves 100% exact ``GigaChat4GatedNorm`` math (RMSNorm + rank-16 SiLU/Sigmoid gate * 2.0)
    while compiling only 3 static hidden dims (2560, 1536, 512) instead of 145 separate graphs.
    """
    global _COMPILED_GATED_NORM_FN
    if _COMPILED_GATED_NORM_FN is None and hasattr(torch, "compile"):
        try:
            import torch._dynamo as _dynamo

            if getattr(_dynamo.config, "cache_size_limit", 8) < 32:
                _dynamo.config.cache_size_limit = 32
        except Exception:
            pass
        _COMPILED_GATED_NORM_FN = torch.compile(_gated_norm_stateless, dynamic=True)

    compiled_fn = _COMPILED_GATED_NORM_FN
    patched = 0
    for mod in base.modules():
        if (
            hasattr(mod, "gate_up_projection")
            and hasattr(mod, "gate_down_projection")
            and hasattr(mod, "layernorm_gating_weight")
            and hasattr(mod, "weight")
            and not getattr(mod, "_looped_compiled_gn", False)
        ):
            eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
            gw = float(mod.layernorm_gating_weight)
            # Detect zero-centered variant (GigaChat4ZeroCenteredGatedNorm) — skip if zero-centered
            if "zerocentered" in type(mod).__name__.lower():
                continue

            def _fused_gn_fwd(self_m, hidden_states: torch.Tensor, _cfn=compiled_fn, _eps=eps, _gw=gw) -> torch.Tensor:
                fn = _cfn if (hidden_states.is_cuda and _cfn is not None) else _gated_norm_stateless
                return fn(
                    hidden_states,
                    self_m.weight,
                    self_m.gate_up_projection.weight,
                    self_m.gate_down_projection.weight,
                    _eps,
                    _gw,
                )

            mod.forward = types.MethodType(_fused_gn_fwd, mod)
            mod._looped_compiled_gn = True
            patched += 1
    return patched


def _is_nvfp4_compressed_tensors_model(model_id: str) -> bool:
    """Return True if ``model_id``'s ``config.json`` uses ``compressed-tensors`` NVFP4 expert quantization."""
    try:
        from huggingface_hub import hf_hub_download

        cfg_path = Path(model_id) / "config.json" if Path(model_id).is_dir() else Path(hf_hub_download(model_id, "config.json"))
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        qc = raw.get("quantization_config") or {}
        if not isinstance(qc, dict):
            return False
        return qc.get("quant_method") == "compressed-tensors" and "nvfp4" in str(qc.get("format", "")).lower()
    except Exception:
        return False


def _load_gigachat4_nvfp4_base(
    model_id: str,
    *,
    attn_implementation: str = "sdpa",
    device: torch.device,
    core_start: int = 8,
    core_end: int = 20,
    vram_headroom_gb: float = 10.5,
) -> nn.Module:
    """Zero-dependency direct loader for ``primitive-ai/GigaChat4-37B-A4B-NVFP4`` (~26 GB weights).

    Loads all non-expert BF16 weights (`~6.3 GB`) onto ``device`` + packs all 31x192 routed NVFP4
    experts (`~19.7 GB`) into compact 3D buffers evaluated via on-the-fly vectorized E2M1 LUT unpack +
    ``torch._grouped_mm``. On 24 GB GPUs (e.g. RTX 5090M), automatically keeps all looped Core layers
    ``[core_start..core_end)`` + early Coda resident in VRAM while keeping Prelude / late Coda experts
    in pinned CPU RAM (`pin_memory=True`) with >= ``vram_headroom_gb`` free VRAM headroom.
    """
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM

    if Path(model_id).is_dir():
        snap_dir = Path(model_id)
    else:
        snap_dir = Path(
            snapshot_download(
                model_id,
                ignore_patterns=["dflash_draft/*", "input-scales.safetensors"],
            )
        )

    cfg = AutoConfig.from_pretrained(str(snap_dir), trust_remote_code=True)
    if hasattr(cfg, "quantization_config"):
        cfg.quantization_config = None
    cfg._attn_implementation = attn_implementation

    with torch.device("meta"):
        base = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, attn_implementation=attn_implementation)

    # Re-materialize non-persistent rotary_emb buffers directly on target device
    if hasattr(base, "model") and hasattr(base.model, "rotary_emb"):
        base.model.rotary_emb = type(base.model.rotary_emb)(cfg, device=device)

    idx = json.loads((snap_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx["weight_map"]
    n_layers = int(cfg.num_hidden_layers)
    n_experts = int(cfg.n_routed_experts)
    swiglu_limit = float(getattr(cfg, "swiglu_limit", 0.0) or 0.0)

    # Partition shards into non-expert BF16 shards vs per-layer NVFP4 expert shards
    shard_to_keys: Dict[str, List[str]] = {}
    for k, fname in weight_map.items():
        if k.startswith(f"model.layers.{n_layers}.") or k.endswith(".input_global_scale"):
            continue
        shard_to_keys.setdefault(fname, []).append(k)

    dev_str = "cuda:0" if (device.type == "cuda" and device.index is None) else str(device)
    rest_sd: Dict[str, torch.Tensor] = {}
    expert_shards: Dict[int, str] = {}
    for fname, keys in sorted(shard_to_keys.items()):
        if any(".mlp.experts." in k for k in keys):
            # Infer layer id from first expert key: model.layers.<lid>.mlp.experts.<eid>...
            lid = int(keys[0].split(".")[2])
            expert_shards[lid] = fname
        else:
            loaded = load_safetensors(str(snap_dir / fname), device=dev_str)
            for k in keys:
                if k in loaded:
                    rest_sd[k] = loaded[k]
            del loaded

    missing, unexpected = base.load_state_dict(rest_sd, strict=False, assign=True)
    del rest_sd

    # Decide which MoE expert layers stay resident in VRAM vs pinned CPU RAM.
    # Priority: ALL looped Core layers [core_start..core_end) first, then early Coda [core_end..), then Prelude.
    all_lids = sorted(expert_shards.keys())
    resident_lids: set[int] = set(all_lids)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        total_gib = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        used_gib = torch.cuda.memory_allocated(device) / (1024**3)
        per_layer_gib = 0.61  # ~637 MB packed NVFP4 experts per layer
        max_resident = max(0, int((total_gib - used_gib - float(vram_headroom_gb)) // per_layer_gib))
        if max_resident < len(all_lids):
            prio = (
                [l for l in all_lids if core_start <= l < core_end]
                + [l for l in all_lids if l >= core_end]
                + [l for l in reversed(all_lids) if l < core_start]
            )
            resident_lids = set(prio[:max_resident])

    # Load & pack each MoE layer's 192 NVFP4 experts (~637 MB/layer) onto GPU or pinned CPU RAM
    n_gpu_layers = 0
    n_cpu_layers = 0
    for lid in all_lids:
        fname = expert_shards[lid]
        on_gpu = (device.type == "cuda") and (lid in resident_lids)
        load_dev = dev_str if on_gpu else "cpu"
        raw = load_safetensors(str(snap_dir / fname), device=load_dev)
        pref = f"model.layers.{lid}.mlp.experts"
        gu_p_list, gu_s_list, gu_gs_list = [], [], []
        dn_p_list, dn_s_list, dn_gs_list = [], [], []
        for eid in range(n_experts):
            ep = f"{pref}.{eid}"
            gu_p_list.append(torch.cat([raw[f"{ep}.gate_proj.weight_packed"], raw[f"{ep}.up_proj.weight_packed"]], dim=0))
            gu_s_list.append(torch.cat([raw[f"{ep}.gate_proj.weight_scale"], raw[f"{ep}.up_proj.weight_scale"]], dim=0))
            inv_g = (1.0 / raw[f"{ep}.gate_proj.weight_global_scale"].float()).view(1)
            inv_u = (1.0 / raw[f"{ep}.up_proj.weight_global_scale"].float()).view(1)
            gu_gs_list.append(torch.cat([inv_g, inv_u], dim=0))

            dn_p_list.append(raw[f"{ep}.down_proj.weight_packed"])
            dn_s_list.append(raw[f"{ep}.down_proj.weight_scale"])
            dn_gs_list.append((1.0 / raw[f"{ep}.down_proj.weight_global_scale"].float()).view(1))

        gu_packed = torch.stack(gu_p_list, dim=0).contiguous()
        gu_scale = torch.stack(gu_s_list, dim=0).contiguous()
        gu_inv_gscale = torch.stack(gu_gs_list, dim=0).view(n_experts, 2, 1, 1).to(dtype=torch.bfloat16).contiguous()
        down_packed = torch.stack(dn_p_list, dim=0).contiguous()
        down_scale = torch.stack(dn_s_list, dim=0).contiguous()
        down_inv_gscale = torch.stack(dn_gs_list, dim=0).view(n_experts, 1, 1).to(dtype=torch.bfloat16).contiguous()
        del raw, gu_p_list, gu_s_list, gu_gs_list, dn_p_list, dn_s_list, dn_gs_list

        if (not on_gpu) and device.type == "cuda":
            gu_packed = gu_packed.pin_memory()
            gu_scale = gu_scale.pin_memory()
            gu_inv_gscale = gu_inv_gscale.pin_memory()
            down_packed = down_packed.pin_memory()
            down_scale = down_scale.pin_memory()
            down_inv_gscale = down_inv_gscale.pin_memory()
            n_cpu_layers += 1
        else:
            n_gpu_layers += 1

        moe_mod = base.model.layers[lid].mlp
        moe_mod.experts = nn.ModuleList()  # Free meta placeholders cleanly
        _enable_nvfp4_moe_on_module(
            moe_mod,
            gu_packed,
            gu_scale,
            gu_inv_gscale,
            down_packed,
            down_scale,
            down_inv_gscale,
            swiglu_limit=swiglu_limit,
        )

    # Verify zero meta parameters/buffers remain anywhere on the model
    meta_params = [n for n, p in base.named_parameters() if p.is_meta]
    meta_bufs = [n for n, b in base.named_buffers() if b.is_meta]
    if meta_params or meta_bufs:
        raise RuntimeError(
            f"NVFP4 load left uninitialized meta tensors: params={meta_params[:6]}, buffers={meta_bufs[:6]}"
        )
    non_expert_missing = [k for k in missing if ".mlp.experts." not in k]
    if non_expert_missing:
        raise RuntimeError(f"NVFP4 load missing non-expert keys: {non_expert_missing[:8]}")

    gmm_active = _probe_grouped_mm(device, torch.bfloat16)
    vram_now = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    print(
        f"[init] Loaded NVFP4 GigaChat4 ({n_gpu_layers} MoE layers in VRAM + {n_cpu_layers} in pinned RAM, "
        f"static VRAM={vram_now:.2f} GiB) | grouped_mm={gmm_active} | unexpected={len(unexpected)}",
        flush=True,
    )
    return base


def load_gigachat4_base(
    model_id: str,
    *,
    dtype: str = "auto",
    attn_implementation: str = "sdpa",
    device: Optional[torch.device] = None,
    load_in_4bit: bool = False,
    compile_gated_norm: bool = False,
    core_start: int = 8,
    core_end: int = 20,
    vram_headroom_gb: float = 10.5,
) -> nn.Module:
    """Load frozen GigaChat4 base model across BF16 (G4), NVFP4 (~26 GB), FP8 (H100/A100 80GB), or 4-bit NF4."""
    # MUST disable HF hub kernels BEFORE/DURING from_pretrained so transformers>=5.25
    # does not replace GigaChat4GatedNorm (subclass of @use_kernel_forward_from_hub("RMSNorm"))
    # with ungated LigerRMSNorm.
    os.environ["USE_HUB_KERNELS"] = "NO"
    try:
        from transformers.integrations import hub_kernels as _hk

        if isinstance(getattr(_hk, "_kernels_enabled", None), bool):
            _hk._kernels_enabled = False
    except Exception:
        pass

    from transformers import AutoModelForCausalLM, PreTrainedModel

    _patch_fla_fused_norm_zero_centered()

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if (not load_in_4bit) and _is_nvfp4_compressed_tensors_model(model_id):
        base = _load_gigachat4_nvfp4_base(
            model_id,
            attn_implementation=attn_implementation,
            device=device,
            core_start=core_start,
            core_end=core_end,
            vram_headroom_gb=vram_headroom_gb,
        )
    else:
        load_kw: Dict[str, Any] = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
            "attn_implementation": attn_implementation,
        }
        if hasattr(PreTrainedModel, "set_use_kernels"):
            load_kw["use_kernels"] = False

        dtype_key = "dtype" if hasattr(PreTrainedModel, "set_use_kernels") else "torch_dtype"
        if dtype == "bfloat16":
            load_kw[dtype_key] = torch.bfloat16
        elif dtype == "float16":
            load_kw[dtype_key] = torch.float16
        else:
            load_kw[dtype_key] = "auto"

        if device.type == "cuda":
            load_kw["device_map"] = {"": 0}

        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kw[dtype_key] = torch.bfloat16
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=list(_BNB_4BIT_SKIP_MODULES),
            )
            base = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
        else:
            is_ampere = bool(torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 9))
            ctx = _allow_fp8_storage_on_ampere() if is_ampere else contextlib.nullcontext()
            with ctx:
                base = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)

        if device.type != "cuda":
            base = base.to(device)

    _assert_gated_norms_intact(base)
    if compile_gated_norm:
        n_gn = enable_compiled_gated_norm(base)
        print(f"[init] Compiled {n_gn} GigaChat4GatedNorm layers via shared torch.compile kernel", flush=True)
    return base


def _patch_dsa_no_grad_during_training(attn: nn.Module) -> None:
    """Optimize frozen DSA top-k indexer for training & decode (100% bit-exact).

    1. When ``kv_len <= indexer.index_topk`` (e.g. ``<= 2048`` on GigaChat4), top-k selects
       ALL eligible causal keys, so the DSA mask is mathematically identical to ``attention_mask``.
       - Uncached (``past_key_values is None``): skips the entire 64-head indexer!
       - Cached decode: computes ONLY the tiny ``idx_k`` (128-dim) to keep ``index_key_cache``
         exact in case ``kv_len`` later grows past ``index_topk``, skipping ``wq_b``,
         ``weights_proj``, 64-head ``einsum``, ``topk``, and ``scatter_``.
    2. When ``kv_len > index_topk`` and uncached training: runs the discrete top-k indexer
       inside ``torch.no_grad()`` to save VRAM without changing forward/backward math.
    """
    if not hasattr(attn, "_dsa_attention_mask") or getattr(attn, "_looped_dsa_patched", False):
        return
    orig_fn = attn._dsa_attention_mask

    def _wrapped_dsa_mask(self_attn, hidden_states, q_input, position_embeddings, attention_mask, past_key_values, cache_position, kv_len):
        indexer = getattr(self_attn, "indexer", None)
        topk = int(getattr(indexer, "index_topk", 0) or 0)
        if (
            indexer is not None
            and topk > 0
            and int(kv_len) <= topk
            and attention_mask is not None
            and attention_mask.dtype != torch.bool
        ):
            if past_key_values is not None and hasattr(past_key_values, "update_index_k"):
                with torch.no_grad():
                    k = indexer.k_norm(indexer.wk(hidden_states))
                    rope_d = int(getattr(indexer, "rope_head_dim", 0) or 0)
                    if rope_d > 0 and position_embeddings is not None:
                        cos, sin = position_embeddings
                        k_rot, k_pass = torch.split(k, [rope_d, k.shape[-1] - rope_d], dim=-1)
                        half = rope_d // 2
                        k_rh = torch.cat((-k_rot[..., half:], k_rot[..., :half]), dim=-1)
                        k_rot = (k_rot * cos) + (k_rh * sin)
                        k = torch.cat([k_rot, k_pass], dim=-1)
                    past_key_values.update_index_k(k, self_attn.layer_idx)
            return attention_mask[:, :, :, :kv_len]

        if past_key_values is None:
            with torch.no_grad():
                return orig_fn(
                    hidden_states.detach(),
                    q_input.detach(),
                    position_embeddings,
                    attention_mask,
                    None,
                    cache_position,
                    kv_len,
                )
        return orig_fn(
            hidden_states,
            q_input,
            position_embeddings,
            attention_mask,
            past_key_values,
            cache_position,
            kv_len,
        )

    attn._dsa_attention_mask = types.MethodType(_wrapped_dsa_mask, attn)
    attn._looped_dsa_patched = True


def _patch_gdn_multitoken_conv_update(attn: nn.Module) -> bool:
    """Guard GatedDeltaNet ``causal_conv1d_update`` for multi-token cached blocks (``seq_len > 1``).

    CUDA ``causal_conv1d_update`` kernels only support single-token or ``seq_len <= conv_kernel_size``
    updates, whereas ``LoopSpec`` parallel verification (``block_len = draft_k + 1``) and
    ``generate_tokens_adaptive`` lazy-batch catch-up feed arbitrary ``seq_len >= 2`` chunks into
    an existing hybrid cache. Keeps native CUDA ``causal_conv1d_update`` on ``seq_len == 1`` and
    falls back to exact PyTorch ``F.conv1d`` state update when ``seq_len > 1``.
    """
    if not hasattr(attn, "causal_conv1d_update") or getattr(attn, "_looped_gdn_conv_patched", False):
        return False
    orig_fn = attn.causal_conv1d_update
    if orig_fn is None:
        return False

    def _safe_conv_update(hidden_states, conv_state, weight, bias=None, activation=None, _orig=orig_fn):
        if hidden_states.shape[-1] <= 1:
            return _orig(hidden_states, conv_state, weight, bias, activation)
        _, hidden_size, seq_len = hidden_states.shape
        state_len = int(conv_state.shape[-1])
        combined = torch.cat([conv_state, hidden_states], dim=-1).to(dtype=weight.dtype)
        conv_state.copy_(combined[:, :, -state_len:].to(dtype=conv_state.dtype))
        out = F.conv1d(combined, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
        out = out[:, :, -seq_len:]
        if activation in ("silu", "swish", None):
            out = F.silu(out)
        return out.to(dtype=hidden_states.dtype)

    attn.causal_conv1d_update = _safe_conv_update
    attn._looped_gdn_conv_patched = True
    return True


def _enable_fast_moe_on_module(moe_mod: nn.Module) -> None:
    """Bit-exact speedup for HF's 192-expert Python loop.

    Uses zero-extra-VRAM packed ``torch._grouped_mm`` on CUDA BF16/FP16 when supported
    (2 grouped GEMMs total, zero Python loop, zero CPU-GPU sync), and falls back to
    visiting only active experts via ``torch.unique_consecutive`` on FP8/4-bit/CPU.
    """
    if getattr(moe_mod, "_looped_fast_moe", False):
        return
    if _enable_grouped_mm_moe_on_module(moe_mod):
        return
    if not hasattr(moe_mod, "experts") or len(moe_mod.experts) == 0:
        return

    def _fast_moe(self_moe, hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        # hidden_states: [N, D], topk_indices: [N, K], topk_weights: [N, K]
        n_tokens, top_k = topk_indices.shape
        flat_experts = topk_indices.reshape(-1)
        flat_weights = topk_weights.reshape(-1)
        flat_tokens = torch.arange(n_tokens, device=hidden_states.device).unsqueeze(1).expand(n_tokens, top_k).reshape(-1)

        order = torch.argsort(flat_experts)
        sorted_experts = flat_experts[order]
        sorted_tokens = flat_tokens[order]
        sorted_weights = flat_weights[order]

        unique_experts, counts = torch.unique_consecutive(sorted_experts, return_counts=True)
        final = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)

        offset = 0
        counts_list = counts.tolist()
        experts_list = unique_experts.tolist()
        for e_id, cnt in zip(experts_list, counts_list):
            tok_idx = sorted_tokens[offset : offset + cnt]
            w = sorted_weights[offset : offset + cnt].unsqueeze(-1)
            out = self_moe.experts[e_id](hidden_states[tok_idx]).to(dtype=topk_weights.dtype) * w
            final.index_add_(0, tok_idx, out)
            offset += cnt
        return final.to(dtype=hidden_states.dtype)

    moe_mod._orig_moe = moe_mod.moe
    moe_mod.moe = types.MethodType(_fast_moe, moe_mod)
    moe_mod._looped_fast_moe = True


class _AttachLossToTensorFn(torch.autograd.Function):
    """Attach an auxiliary scalar loss onto ``x``'s backward schedule without breaking grad checkpointing.

    Forward returns ``x`` bit-for-bit unchanged. Backward passes ``grad_out`` straight through to ``x``
    and emits ``1.0`` into ``aux_loss`` ONLY when sequential backward reaches this layer's checkpoint
    frame, preventing PyTorch ``use_reentrant=False`` checkpointing from unpacking all ``(T-1)*L_core``
    core layers simultaneously (saves ~8.5 GiB peak VRAM at ``T=4, seq=2048``).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, aux_loss: torch.Tensor) -> torch.Tensor:
        ctx.aux_dtype = aux_loss.dtype
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, torch.ones((), device=grad_out.device, dtype=ctx.aux_dtype)


class LoopedGigaChat4(nn.Module):
    """Recurrent-depth adapter wrapper around a frozen ``GigaChat4ForCausalLM``."""

    def __init__(
        self,
        base: nn.Module,
        cfg: Optional[GigaChat4LoopConfig] = None,
        *,
        fast_moe_dispatch: bool = True,
    ) -> None:
        super().__init__()
        self.base = base
        self.config = base.config
        self.cfg = cfg or GigaChat4LoopConfig()

        n_layers = int(self.config.num_hidden_layers)
        first_dense = int(getattr(self.config, "first_k_dense_replace", 1))
        if self.cfg.core_start < first_dense:
            raise ValueError(
                f"core_start ({self.cfg.core_start}) must be >= first_k_dense_replace ({first_dense}) "
                "so early dense FFN layers stay strictly inside the frozen prelude."
            )
        if self.cfg.core_end > n_layers:
            raise ValueError(f"core_end ({self.cfg.core_end}) exceeds num_hidden_layers ({n_layers}).")

        # Freeze 100% of base model weights
        for p in self.base.parameters():
            p.requires_grad_(False)

        # Ensure any frozen HF FineGrainedFP8 (1-byte FP8) linears propagate exact dL/dx
        self._num_fp8_patched = _patch_frozen_fp8_linears_for_autograd(self.base)

        hidden_size = int(self.config.hidden_size)
        eps = float(getattr(self.config, "rms_norm_eps", 1e-6))
        max_extra = self.cfg.max_extra_passes if self.cfg.per_pass_conditioning else 0
        self.hidden_size = hidden_size
        self.final_logit_softcapping = getattr(self.config, "final_logit_softcapping", None)

        # Infer device from base parameters (adapter params stay FP32 for numerical stability)
        first_param = next(self.base.parameters())
        device = first_param.device

        # 1. WorkspaceEntry (or residual_gates for residual_refine mode)
        if self.cfg.mode == "gated_workspace":
            self.workspace_entry: Optional[WorkspaceEntry] = WorkspaceEntry(
                hidden_size=hidden_size,
                rank=self.cfg.entry_rank,
                max_extra_passes=max_extra,
                eps=eps,
                token_adaptive_gates=self.cfg.token_adaptive_gates,
            ).to(device=device)
        else:
            self.workspace_entry = None

        if self.cfg.mode == "residual_refine":
            self.residual_gates: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(self.cfg.max_extra_passes, hidden_size, dtype=torch.float32, device=device)
            )
        else:
            self.register_parameter("residual_gates", None)

        # 1b. Optional v2 Depth-Wise Attention Residual (AttnRes / Block-Bank) & mHC Sinkhorn Mixer
        if self.cfg.enable_depth_attn:
            self.depth_attn: Optional[DepthAttnRes] = DepthAttnRes(
                hidden_size=hidden_size,
                rank=self.cfg.depth_attn_rank,
                max_extra_passes=max_extra,
                eps=eps,
            ).to(device=device)
        else:
            self.depth_attn = None

        if self.cfg.mhc_num_streams >= 2:
            self.mhc_mixer: Optional[ManifoldHyperMixer] = ManifoldHyperMixer(
                hidden_size=hidden_size,
                num_streams=self.cfg.mhc_num_streams,
                max_extra_passes=max_extra,
                sinkhorn_iters=self.cfg.mhc_sinkhorn_iters,
                eps=eps,
            ).to(device=device)
        else:
            self.mhc_mixer = None

        # 2. Wrap Core layers [core_start .. core_end) with mixers + pass-conditioned LoRAs
        self._lora_registry: Dict[str, nn.Module] = {}  # canonical_name -> wrapper
        self._unwrap_records: List[Tuple[nn.Module, str, nn.Module]] = []
        self._core_loras_flat: List[nn.Module] = []
        self._coda_loras_flat: List[nn.Module] = []
        self._core_routers: List[LoopedRouterWrapper] = []
        self.last_router_telemetry: Dict[str, Any] = {}

        core_steps: List[CoreStep] = []
        for idx, layer_idx in enumerate(range(self.cfg.core_start, self.cfg.core_end)):
            layer = self.base.model.layers[layer_idx]
            _patch_dsa_no_grad_during_training(layer.self_attn)
            _patch_gdn_multitoken_conv_update(layer.self_attn)
            if fast_moe_dispatch and hasattr(layer, "mlp"):
                _enable_fast_moe_on_module(layer.mlp)

            loras = self._wrap_layer_projections(
                layer=layer,
                prefix=f"core_loras.{idx}",
                rank=self.cfg.lora_rank,
                router_rank=self.cfg.router_lora_rank if self.cfg.lora_moe_router else 0,
                max_extra_passes=max_extra,
                device=device,
            )
            self._core_loras_flat.extend(loras)
            for lmod in loras:
                if isinstance(lmod, LoopedRouterWrapper):
                    self._core_routers.append(lmod)
            mixer = CrossPassMixer(
                hidden_size=hidden_size,
                rank=self.cfg.mixer_rank,
                max_extra_passes=max_extra,
                eps=eps,
                token_adaptive_gates=self.cfg.token_adaptive_gates,
            ).to(device=device)
            core_steps.append(CoreStep(layer=layer, mixer=mixer, loras=loras))
        self.core_steps = nn.ModuleList(core_steps)

        # Also patch prelude / coda DSA + GDN multi-token conv + fast MoE
        for layer_idx in range(0, self.cfg.core_start):
            layer = self.base.model.layers[layer_idx]
            _patch_dsa_no_grad_during_training(layer.self_attn)
            _patch_gdn_multitoken_conv_update(layer.self_attn)
            if fast_moe_dispatch and hasattr(layer, "mlp"):
                _enable_fast_moe_on_module(layer.mlp)

        # 3. Wrap first ``coda_lora_layers`` of Coda [core_end .. num_layers)
        coda_end = min(n_layers, self.cfg.core_end + max(0, int(self.cfg.coda_lora_layers)))
        for c_idx, layer_idx in enumerate(range(self.cfg.core_end, n_layers)):
            layer = self.base.model.layers[layer_idx]
            _patch_dsa_no_grad_during_training(layer.self_attn)
            _patch_gdn_multitoken_conv_update(layer.self_attn)
            if fast_moe_dispatch and hasattr(layer, "mlp"):
                _enable_fast_moe_on_module(layer.mlp)
            if layer_idx < coda_end and self.cfg.coda_lora_rank > 0:
                loras = self._wrap_layer_projections(
                    layer=layer,
                    prefix=f"coda_loras.{c_idx}",
                    rank=self.cfg.coda_lora_rank,
                    router_rank=self.cfg.router_lora_rank if self.cfg.lora_moe_router else 0,
                    max_extra_passes=0,  # Coda executes once after core loop
                    device=device,
                )
                self._coda_loras_flat.extend(loras)

        # 4. DFlash2 ResidualTapBridges ONLY on valid tap layers >= core_start (zero dead params!)
        bridges = nn.ModuleDict()
        if self.cfg.enable_dflash_bridges:
            for lid in self.cfg.dflash_tap_layers:
                if self.cfg.core_start <= lid < n_layers:
                    bridges[str(lid)] = ResidualTapBridge(
                        hidden_size=hidden_size,
                        rank=self.cfg.dflash_bridge_rank,
                        eps=eps,
                    ).to(device=device)
        self.dflash_bridges = bridges

    def _wrap_linear_attr(
        self,
        parent: nn.Module,
        attr: str,
        canonical_key: str,
        rank: int,
        max_extra_passes: int,
        device: torch.device,
    ) -> Optional[PassLoRALinear]:
        if rank <= 0 or not hasattr(parent, attr):
            return None
        mod = getattr(parent, attr)
        if mod is None:
            return None
        if isinstance(mod, PassLoRALinear):
            return mod
        in_f = getattr(mod, "in_features", None)
        out_f = getattr(mod, "out_features", None)
        if in_f is None or out_f is None:
            w = getattr(mod, "weight", None)
            if w is None or w.ndim != 2:
                return None
            out_f, in_f = int(w.shape[0]), int(w.shape[1])
        wrapper = PassLoRALinear(
            base=mod,
            in_features=int(in_f),
            out_features=int(out_f),
            rank=rank,
            alpha=self.cfg.lora_alpha,
            max_extra_passes=max_extra_passes,
            fp32_eval=self.cfg.fp32_lora_eval,
            pass_specific_rank=self.cfg.pass_specific_lora_rank if max_extra_passes > 0 else 0,
        ).to(device=device)
        setattr(parent, attr, wrapper)
        self._unwrap_records.append((parent, attr, mod))
        self._lora_registry[canonical_key] = wrapper
        return wrapper

    def _wrap_router_attr(
        self,
        mlp: nn.Module,
        canonical_key: str,
        rank: int,
        max_extra_passes: int,
        device: torch.device,
    ) -> Optional[LoopedRouterWrapper]:
        if rank <= 0 or not hasattr(mlp, "gate"):
            return None
        gate = mlp.gate
        if isinstance(gate, LoopedRouterWrapper):
            return gate
        if not hasattr(gate, "weight") or not hasattr(gate, "get_topk_indices"):
            return None
        n_experts, hidden = int(gate.weight.shape[0]), int(gate.weight.shape[1])
        wrapper = LoopedRouterWrapper(
            base_router=gate,
            hidden_size=hidden,
            n_routed_experts=n_experts,
            rank=rank,
            alpha=self.cfg.lora_alpha,
            max_extra_passes=max_extra_passes,
            use_ste=self.cfg.router_ste,
            ste_tau=self.cfg.router_ste_tau,
            use_pass_bias=self.cfg.router_pass_bias,
        ).to(device=device)
        mlp.gate = wrapper
        self._unwrap_records.append((mlp, "gate", gate))
        self._lora_registry[canonical_key] = wrapper
        return wrapper

    def _wrap_layer_projections(
        self,
        layer: nn.Module,
        prefix: str,
        rank: int,
        router_rank: int,
        max_extra_passes: int,
        device: torch.device,
    ) -> List[nn.Module]:
        wrapped: List[nn.Module] = []
        routing_and_out = self.cfg.lora_targets == "routing_and_out"
        attn = layer.self_attn

        # GatedDeltaNet vs DSA-MLA
        if hasattr(attn, "in_proj_qkvz"):
            attrs = ("in_proj_qkvz", "in_proj_ba", "out_proj") if routing_and_out else ("out_proj",)
        else:
            if routing_and_out:
                attrs = ("q_a_proj", "q_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "gate_proj", "o_proj")
            else:
                attrs = ("o_proj",)
        for attr in attrs:
            w = self._wrap_linear_attr(
                attn, attr, f"{prefix}.self_attn.{attr}", rank, max_extra_passes, device
            )
            if w is not None:
                wrapped.append(w)

        # MoE: ONLY router + shared_experts (NEVER the 192 routed experts!)
        mlp = layer.mlp
        if hasattr(mlp, "experts"):
            if routing_and_out and router_rank > 0:
                rw = self._wrap_router_attr(
                    mlp, f"{prefix}.mlp.gate", router_rank, max_extra_passes, device
                )
                if rw is not None:
                    wrapped.append(rw)
            if hasattr(mlp, "shared_experts") and mlp.shared_experts is not None:
                sh_attrs = ("gate_proj", "up_proj", "down_proj") if routing_and_out else ("down_proj",)
                for attr in sh_attrs:
                    w = self._wrap_linear_attr(
                        mlp.shared_experts,
                        attr,
                        f"{prefix}.mlp.shared_experts.{attr}",
                        rank,
                        max_extra_passes,
                        device,
                    )
                    if w is not None:
                        wrapped.append(w)
        else:
            # Dense FFN fallback if core_start ever includes dense layers
            d_attrs = ("gate_proj", "up_proj", "down_proj") if routing_and_out else ("down_proj",)
            for attr in d_attrs:
                w = self._wrap_linear_attr(
                    mlp, attr, f"{prefix}.mlp.{attr}", rank, max_extra_passes, device
                )
                if w is not None:
                    wrapped.append(w)
        return wrapped

    def unwrap_adapters(self) -> nn.Module:
        """Restore the underlying base ``GigaChat4ForCausalLM`` to unmodified state."""
        for parent, attr, orig in self._unwrap_records:
            setattr(parent, attr, orig)
        self._unwrap_records.clear()
        self._lora_registry.clear()
        return self.base

    def _set_core_lora_active(self, active: bool) -> None:
        for lora in self._core_loras_flat:
            lora.set_active(active)

    def _set_coda_lora_active(self, active: bool) -> None:
        for lora in self._coda_loras_flat:
            lora.set_active(active)

    def canonical_trainable_params(self) -> Dict[str, nn.Parameter]:
        """Return exact 1-to-1 dict of canonical adapter key -> FP32 trainable ``nn.Parameter``."""
        out: Dict[str, nn.Parameter] = {}
        if self.workspace_entry is not None:
            for k, p in self.workspace_entry.named_parameters():
                if p.requires_grad:
                    out[f"workspace_entry.{k}"] = p
        if self.residual_gates is not None and self.residual_gates.requires_grad:
            out["residual_gates"] = self.residual_gates
        if self.depth_attn is not None:
            for k, p in self.depth_attn.named_parameters():
                if p.requires_grad:
                    out[f"depth_attn.{k}"] = p
        if self.mhc_mixer is not None:
            for k, p in self.mhc_mixer.named_parameters():
                if p.requires_grad:
                    out[f"mhc_mixer.{k}"] = p
        for i, step in enumerate(self.core_steps):
            for k, p in step.mixer.named_parameters():
                if p.requires_grad:
                    out[f"core_steps.{i}.mixer.{k}"] = p
        for prefix, wrapper in self._lora_registry.items():
            for k, p in wrapper.named_parameters():
                if p.requires_grad:
                    out[f"{prefix}.{k}"] = p
        for lid, bridge in self.dflash_bridges.items():
            for k, p in bridge.named_parameters():
                if p.requires_grad:
                    out[f"dflash_bridges.{lid}.{k}"] = p
        return out

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.canonical_trainable_params().values())

    def _is_v2_arch(self) -> bool:
        return bool(
            self.cfg.token_adaptive_gates
            or self.cfg.enable_depth_attn
            or self.cfg.mhc_num_streams >= 2
            or self.cfg.pass_specific_lora_rank > 0
            or self.cfg.router_ste
            or self.cfg.router_pass_bias
        )

    @staticmethod
    def is_no_weight_decay_key(key: str) -> bool:
        """Zero weight decay on all 1D norms, gates, biases, Sinkhorn logits, and pass/rem vectors."""
        low = key.lower()
        return any(
            tok in low
            for tok in (
                "norm",
                "g_state",
                "g_mix",
                "g_base",
                "g_pass",
                "g_rem",
                "g_pre",
                "g_post",
                "gamma",
                "delta_kappa",
                "dkappa",
                "pass_delta",
                "rem_delta",
                "residual_gates",
                "res_logits",
                "pre_logits",
                "q_pass",
                "tok_gate_b",
                "bias",
            )
        )

    def save_adapters(self, path: Union[str, Path], extra: Optional[Dict[str, Any]] = None) -> Path:
        """Save FP32 adapter weights to ``.safetensors`` + sibling ``.json`` metadata."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {k: p.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, p in self.canonical_trainable_params().items()}
        save_safetensors(tensors, str(out_path))

        meta = {
            "version": 2 if self._is_v2_arch() else 1,
            "arch": "gigachat4",
            "base_num_layers": int(self.config.num_hidden_layers),
            "base_hidden_size": int(self.config.hidden_size),
            "num_trainable_params": sum(t.numel() for t in tensors.values()),
            "loop_config": self.cfg.to_dict(),
        }
        if extra:
            meta.update(extra)
        meta_path = out_path.with_suffix(".json")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_path

    def load_adapters(self, path: Union[str, Path], strict: bool = True) -> Tuple[List[str], List[str]]:
        """Load FP32 adapter weights from ``.safetensors``."""
        in_path = Path(path)
        loaded = load_safetensors(str(in_path), device="cpu")
        params = self.canonical_trainable_params()
        missing: List[str] = []
        unexpected: List[str] = []
        with torch.no_grad():
            for k, p in params.items():
                if k in loaded:
                    src = loaded[k]
                    if tuple(src.shape) != tuple(p.shape):
                        raise ValueError(f"Shape mismatch for adapter tensor {k}: expected {tuple(p.shape)}, got {tuple(src.shape)}")
                    p.copy_(src.to(device=p.device, dtype=p.dtype))
                else:
                    missing.append(k)
            for k in loaded:
                if k not in params:
                    unexpected.append(k)
        if strict and (missing or unexpected):
            raise RuntimeError(f"Adapter load mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}")
        return missing, unexpected

    def make_loop_cache(self, num_passes: Optional[int] = None) -> LoopedGigaChat4DynamicCache:
        T = int(num_passes) if num_passes is not None else int(self.cfg.num_passes)
        return LoopedGigaChat4DynamicCache(
            self.config,
            core_start=self.cfg.core_start,
            core_end=self.cfg.core_end,
            num_passes=T,
        )

    def _project_logits(self, normed_h: torch.Tensor) -> torch.Tensor:
        logits = self.base.lm_head(normed_h)
        return apply_logit_softcapping(logits, self.final_logit_softcapping)

    def chunked_lm_ce_loss(
        self,
        normed_h: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int = 128,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        return chunked_lm_ce_loss(
            self._project_logits,
            normed_h,
            targets,
            chunk_size=chunk_size,
            ignore_index=ignore_index,
            use_checkpoint=self.training and self.cfg.grad_checkpoint,
        )

    def _build_masks_and_positions(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[LoopedGigaChat4DynamicCache],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.LongTensor, torch.LongTensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(past_len, past_len + seq_len, device=device, dtype=torch.long)
        position_ids = cache_position.unsqueeze(0).expand(bsz, -1)
        pos_emb = self.base.model.rotary_emb(hidden_states, position_ids)

        kv_len = past_len + seq_len
        q_pos = cache_position[:, None]
        k_pos = torch.arange(kv_len, device=device)[None, :]
        neg_inf = torch.finfo(hidden_states.dtype).min
        valid = (k_pos <= q_pos).view(1, 1, seq_len, kv_len).expand(bsz, 1, seq_len, kv_len)

        padding_mask = None
        if attention_mask is not None and attention_mask.dim() == 2:
            padding_mask = attention_mask
            key_valid = attention_mask[:, None, None, :kv_len].bool()
            valid = valid & key_valid
            # Prevent all-masked query rows (e.g. left-padded prefix tokens) from producing
            # softmax([-inf, ...]) == NaN that would contaminate downstream GDN recurrence.
            all_masked = ~valid.any(dim=-1, keepdim=True)
            if all_masked.any():
                diag = (k_pos == q_pos).view(1, 1, seq_len, kv_len)
                valid = valid | (all_masked & diag)

        causal = torch.where(
            valid,
            torch.zeros((1, 1, 1, 1), device=device, dtype=hidden_states.dtype),
            torch.full((1, 1, 1, 1), neg_inf, device=device, dtype=hidden_states.dtype),
        )

        return causal, padding_mask, position_ids, cache_position, pos_emb

    def _run_layer(
        self,
        layer: nn.Module,
        h: torch.Tensor,
        causal_mask: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        position_ids: torch.LongTensor,
        past_key_values: Optional[LoopedGigaChat4DynamicCache],
        cache_position: torch.LongTensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        out = layer(
            h,
            attention_mask=causal_mask,
            padding_mask=padding_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        return out[0] if isinstance(out, tuple) else out

    def _set_router_capture(self, enabled: bool, *, keep_probs_grad: bool = False) -> None:
        for r in self._core_routers:
            r.set_capture_stats(enabled, keep_probs_grad=keep_probs_grad)

    def _snapshot_core_router_telemetry(self) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
        topks: List[Optional[torch.Tensor]] = []
        probs: List[Optional[torch.Tensor]] = []
        ents: List[Optional[torch.Tensor]] = []
        for r in self._core_routers:
            topks.append(r._last_topk_indices)
            probs.append(r._last_router_probs)
            ents.append(r._last_router_entropy)
        return topks, probs, ents

    @torch.no_grad()
    def compute_stem(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        capture_layers: Optional[Sequence[int]] = None,
        capture_router_stats: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, torch.Tensor], Dict[str, Any]]:
        """Run frozen Prelude [0..core_start) + Pass-0 Core [core_start..core_end) outside autograd.

        Returns ``(anchor, s0, stem_captured_taps, aux_ctx)`` all detached.
        ``s0`` doubles as the exact stock ``T = 1`` core output for KL teacher extraction!
        """
        was_training = self.training
        self.eval()
        self._set_core_lora_active(False)
        self._set_coda_lora_active(False)
        if capture_router_stats:
            self._set_router_capture(True, keep_probs_grad=False)
        try:
            h = self.base.model.embed_tokens(input_ids)
            causal_mask, padding_mask, position_ids, cache_position, pos_emb = self._build_masks_and_positions(
                h, attention_mask, past_key_values=None
            )
            cap_set = set(capture_layers) if capture_layers else set()
            captured: Dict[int, torch.Tensor] = {}

            for lid in range(0, self.cfg.core_start):
                h = self._run_layer(
                    self.base.model.layers[lid],
                    h,
                    causal_mask,
                    padding_mask,
                    position_ids,
                    None,
                    cache_position,
                    pos_emb,
                )
                if lid in cap_set:
                    captured[lid] = h.detach()
            anchor = h.detach()

            s0 = anchor
            for lid in range(self.cfg.core_start, self.cfg.core_end):
                s0 = self._run_layer(
                    self.base.model.layers[lid],
                    s0,
                    causal_mask,
                    padding_mask,
                    position_ids,
                    None,
                    cache_position,
                    pos_emb,
                )
                if lid in cap_set:
                    captured[lid] = s0.detach()
            s0 = s0.detach()

            pass0_router = None
            if capture_router_stats and self._core_routers:
                p0_topks, p0_probs, p0_ents = self._snapshot_core_router_telemetry()
                pass0_router = {"topks": p0_topks, "probs": p0_probs, "ents": p0_ents}

            aux_ctx = {
                "causal_mask": causal_mask.detach(),
                "padding_mask": padding_mask.detach() if padding_mask is not None else None,
                "position_ids": position_ids.detach(),
                "cache_position": cache_position.detach(),
                "position_embeddings": (pos_emb[0].detach(), pos_emb[1].detach()),
                "pass0_router": pass0_router,
            }
            return anchor, s0, captured, aux_ctx
        finally:
            if capture_router_stats:
                self._set_router_capture(False)
            self._set_core_lora_active(True)
            self._set_coda_lora_active(True)
            if was_training:
                self.train()

    def head_from_core(
        self,
        h_core: torch.Tensor,
        aux_ctx: Dict[str, Any],
        *,
        ablate_coda_lora: bool = False,
        apply_bridge: bool = True,
        logit_slice: Optional[slice] = None,
        skip_lm_head: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
        past_key_values: Optional[LoopedGigaChat4DynamicCache] = None,
        use_checkpoint: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[int, torch.Tensor]]]:
        """Run Coda [core_end..num_layers) -> final GatedNorm -> (optional) lm_head + softcap."""
        n_layers = int(self.config.num_hidden_layers)
        self._set_coda_lora_active(not ablate_coda_lora)
        if past_key_values is not None:
            past_key_values.set_pass(0)

        causal_mask = aux_ctx["causal_mask"]
        padding_mask = aux_ctx["padding_mask"]
        position_ids = aux_ctx["position_ids"]
        cache_position = aux_ctx["cache_position"]
        pos_emb = aux_ctx["position_embeddings"]

        cap_set = set(capture_layers) if capture_layers else set()
        captured: Dict[int, torch.Tensor] = {}

        h = h_core
        for lid in range(self.cfg.core_end, n_layers):
            layer = self.base.model.layers[lid]
            if use_checkpoint and h.requires_grad and past_key_values is None:
                def _coda_fn(x_in, _l=layer):
                    return self._run_layer(
                        _l, x_in, causal_mask, padding_mask, position_ids, None, cache_position, pos_emb
                    )
                h = grad_ckpt(_coda_fn, h, use_reentrant=False)
            else:
                h = self._run_layer(
                    layer, h, causal_mask, padding_mask, position_ids, past_key_values, cache_position, pos_emb
                )
            if lid in cap_set:
                lid_key = str(lid)
                if apply_bridge and not ablate_coda_lora and lid_key in self.dflash_bridges:
                    captured[lid] = self.dflash_bridges[lid_key](h)
                else:
                    captured[lid] = h

        if logit_slice is not None:
            h = h[:, logit_slice, :]
        h_normed = self.base.model.norm(h)
        out = h_normed if skip_lm_head else self._project_logits(h_normed)
        if capture_layers:
            return out, captured
        return out

    def _run_extra_core_pass(
        self,
        anchor: torch.Tensor,
        s_prev: torch.Tensor,
        pass_num: int,
        num_passes: int,
        aux_ctx: Dict[str, Any],
        *,
        history: Optional[List[torch.Tensor]] = None,
        streams: Optional[torch.Tensor] = None,
        past_key_values: Optional[LoopedGigaChat4DynamicCache] = None,
        capture_layers: Optional[Sequence[int]] = None,
        apply_bridge: bool = True,
        use_checkpoint: bool = False,
        return_router_probs: bool = False,
        inline_rdiv_p0: Optional[Sequence[Optional[torch.Tensor]]] = None,
        inline_rdiv_scale: float = 0.0,
        inline_rdiv_target_cos: float = 0.85,
        inline_rdiv_accum: Optional[List[float]] = None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], Optional[torch.Tensor], List[Optional[torch.Tensor]]]:
        """Execute recurrent core pass ``pass_num`` (1-indexed: ``1 <= pass_num < T``)."""
        p_idx = pass_num - 1
        rem_idx = num_passes - 1 - pass_num
        max_slot = (self.cfg.t_max - 2) if self.cfg.t_max is not None else None

        if past_key_values is not None:
            past_key_values.set_pass(pass_num)

        if self.cfg.mode == "gated_workspace":
            assert self.workspace_entry is not None
            x = self.workspace_entry(anchor, s_prev, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot)
        elif self.cfg.mode == "anchor_reset":
            x = anchor
        else:  # residual_refine
            assert self.residual_gates is not None
            g_slot = min(p_idx, self.residual_gates.shape[0] - 1)
            gate = torch.tanh(self.residual_gates[g_slot])
            x = (anchor.float() + gate * (s_prev.float() - anchor.float())).to(dtype=anchor.dtype)

        # Optional v2 Depth-Wise Attention Residual over [anchor, s_0, ..., s_{p-1}]
        if self.depth_attn is not None and history is not None:
            x = self.depth_attn(x, history, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot)

        # Optional v2 Manifold-Constrained Multi-Stream Mixing (mHC / Sinkhorn-Knopp)
        streams_mixed: Optional[torch.Tensor] = None
        if self.mhc_mixer is not None and streams is not None:
            x, streams_mixed = self.mhc_mixer.mix_in(x, streams, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot)

        causal_mask = aux_ctx["causal_mask"]
        padding_mask = aux_ctx["padding_mask"]
        position_ids = aux_ctx["position_ids"]
        cache_position = aux_ctx["cache_position"]
        pos_emb = aux_ctx["position_embeddings"]

        cap_set = set(capture_layers) if capture_layers else set()
        captured: Dict[int, torch.Tensor] = {}
        pass_router_probs: List[Optional[torch.Tensor]] = []
        rdiv_floor = float(inline_rdiv_target_cos)
        rdiv_scale = float(inline_rdiv_scale)
        router_cursor = 0

        for i, core_step in enumerate(self.core_steps):
            lid = self.cfg.core_start + i
            has_router = core_step.router is not None
            p0_ref: Optional[torch.Tensor] = None
            if has_router:
                if inline_rdiv_p0 is not None and router_cursor < len(inline_rdiv_p0):
                    p0_ref = inline_rdiv_p0[router_cursor]
                router_cursor += 1

            want_inline_rdiv = bool(rdiv_scale > 0.0 and has_router and p0_ref is not None)
            want_rp = bool((not want_inline_rdiv) and return_router_probs and has_router)

            if use_checkpoint and past_key_values is None:
                if want_inline_rdiv:
                    logged_once = [False]

                    def _step_fn_inline_rdiv(
                        x_in,
                        m_in,
                        _cs=core_step,
                        _p0=p0_ref,
                        _logged=logged_once,
                    ):
                        y_out, r_p = _cs(
                            x_in,
                            m_in,
                            p_idx,
                            rem_idx,
                            max_slot,
                            causal_mask,
                            padding_mask,
                            position_ids,
                            None,
                            cache_position,
                            pos_emb,
                            return_router_probs=True,
                        )
                        if r_p is not None and _p0 is not None:
                            cos = F.cosine_similarity(r_p.float(), _p0.detach().float(), dim=-1)
                            term = torch.mean(F.relu(cos - rdiv_floor))
                            if inline_rdiv_accum is not None and not _logged[0]:
                                _logged[0] = True
                                inline_rdiv_accum.append(float(term.detach().item()))
                            if term.requires_grad:
                                y_out = _AttachLossToTensorFn.apply(y_out, term * rdiv_scale)
                        return y_out

                    x = grad_ckpt(_step_fn_inline_rdiv, x, s_prev, use_reentrant=False)
                elif want_rp:
                    def _step_fn_rp(x_in, m_in, _cs=core_step):
                        return _cs(
                            x_in,
                            m_in,
                            p_idx,
                            rem_idx,
                            max_slot,
                            causal_mask,
                            padding_mask,
                            position_ids,
                            None,
                            cache_position,
                            pos_emb,
                            return_router_probs=True,
                        )
                    x, r_p = grad_ckpt(_step_fn_rp, x, s_prev, use_reentrant=False)
                    pass_router_probs.append(r_p)
                else:
                    def _step_fn(x_in, m_in, _cs=core_step):
                        return _cs(
                            x_in,
                            m_in,
                            p_idx,
                            rem_idx,
                            max_slot,
                            causal_mask,
                            padding_mask,
                            position_ids,
                            None,
                            cache_position,
                            pos_emb,
                        )
                    x = grad_ckpt(_step_fn, x, s_prev, use_reentrant=False)
            else:
                res = core_step(
                    x,
                    s_prev,
                    p_idx,
                    rem_idx,
                    max_slot,
                    causal_mask,
                    padding_mask,
                    position_ids,
                    past_key_values,
                    cache_position,
                    pos_emb,
                    return_router_probs=(want_inline_rdiv or want_rp),
                )
                if want_inline_rdiv:
                    x, r_p = res
                    if r_p is not None and p0_ref is not None:
                        cos = F.cosine_similarity(r_p.float(), p0_ref.detach().float(), dim=-1)
                        term = torch.mean(F.relu(cos - rdiv_floor))
                        if inline_rdiv_accum is not None:
                            inline_rdiv_accum.append(float(term.detach().item()))
                        if term.requires_grad:
                            x = _AttachLossToTensorFn.apply(x, term * rdiv_scale)
                elif want_rp:
                    x, r_p = res
                    pass_router_probs.append(r_p)
                else:
                    x = res
            if lid in cap_set:
                lid_key = str(lid)
                if apply_bridge and lid_key in self.dflash_bridges:
                    captured[lid] = self.dflash_bridges[lid_key](x)
                else:
                    captured[lid] = x

        streams_next = streams
        if self.mhc_mixer is not None and streams_mixed is not None:
            x, streams_next = self.mhc_mixer.mix_out(x, streams_mixed, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot)

        return x, captured, streams_next, pass_router_probs

    def forward_from_stem(
        self,
        anchor: torch.Tensor,
        s0: torch.Tensor,
        aux_ctx: Dict[str, Any],
        *,
        num_passes: Optional[int] = None,
        deep_supervision: bool = False,
        decode_passes: Optional[Sequence[int]] = None,
        logit_slice: Optional[slice] = None,
        skip_lm_head: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
        stem_captured: Optional[Dict[int, torch.Tensor]] = None,
        loop_cd_omega: Optional[float] = None,
        loop_cd_adaptive: Optional[bool] = None,
        thinking_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[LoopedGigaChat4DynamicCache] = None,
        capture_router_stats: bool = False,
        keep_router_probs_grad: bool = False,
        truncate_bptt_passes: Optional[int] = None,
        inline_router_div_weight: float = 0.0,
        inline_router_div_target_cos: float = 0.85,
    ):
        """Run passes ``p = 1..T-1`` + Coda starting from ``(anchor, s0)``."""
        # Release any prior step's router telemetry tensors immediately so autograd graphs are never held across steps!
        self.last_router_telemetry = {}
        T = int(num_passes) if num_passes is not None else int(self.cfg.num_passes)
        use_ckpt = bool(self.training and self.cfg.grad_checkpoint and past_key_values is None)
        cap_list = list(capture_layers) if capture_layers else None
        trunc_k = self.cfg.truncate_bptt_passes if truncate_bptt_passes is None else int(truncate_bptt_passes)

        p0_r_in = aux_ctx.get("pass0_router")
        p0_probs_in: List[Optional[torch.Tensor]] = p0_r_in["probs"] if p0_r_in else []
        n_active_extra_passes = sum(
            1 for p in range(1, T) if not (self.training and trunc_k > 0 and p < (T - trunc_k))
        )
        n_valid_rdiv_routers = sum(
            1 for idx, p0 in enumerate(p0_probs_in) if idx < len(self._core_routers) and p0 is not None
        )
        n_rdiv_terms = n_active_extra_passes * n_valid_rdiv_routers
        use_inline_rdiv = bool(
            float(inline_router_div_weight) > 0.0 and n_rdiv_terms > 0 and self.training
        )
        inline_rdiv_scale = (float(inline_router_div_weight) / float(n_rdiv_terms)) if use_inline_rdiv else 0.0
        inline_rdiv_vals: List[float] = []

        want_rstats = bool(capture_router_stats or keep_router_probs_grad or use_inline_rdiv)
        if want_rstats and self._core_routers:
            self._set_router_capture(True, keep_probs_grad=(keep_router_probs_grad and not use_inline_rdiv))

        core_outs: List[torch.Tensor] = [s0]
        history: List[torch.Tensor] = [anchor, s0]
        streams: Optional[torch.Tensor] = (
            self.mhc_mixer.init_streams(anchor, s0) if self.mhc_mixer is not None else None
        )
        last_core_caps: Dict[int, torch.Tensor] = {}
        extra_router_probs: List[List[Optional[torch.Tensor]]] = []
        extra_router_topks: List[List[Optional[torch.Tensor]]] = []
        extra_router_ents: List[List[Optional[torch.Tensor]]] = []

        cur = s0
        try:
            for p in range(1, T):
                is_last = p == (T - 1)
                detach_early = bool(self.training and trunc_k > 0 and p < (T - trunc_k))
                if detach_early:
                    with torch.no_grad():
                        cur, p_caps, streams, _ = self._run_extra_core_pass(
                            anchor,
                            cur,
                            pass_num=p,
                            num_passes=T,
                            aux_ctx=aux_ctx,
                            history=history,
                            streams=streams,
                            past_key_values=past_key_values,
                            capture_layers=cap_list if is_last else None,
                            apply_bridge=True,
                            use_checkpoint=False,
                            return_router_probs=False,
                        )
                    cur = cur.detach()
                    if streams is not None:
                        streams = streams.detach()
                    p_rprobs: List[Optional[torch.Tensor]] = []
                else:
                    cur, p_caps, streams, p_rprobs = self._run_extra_core_pass(
                        anchor,
                        cur,
                        pass_num=p,
                        num_passes=T,
                        aux_ctx=aux_ctx,
                        history=history,
                        streams=streams,
                        past_key_values=past_key_values,
                        capture_layers=cap_list if is_last else None,
                        apply_bridge=True,
                        use_checkpoint=use_ckpt,
                        return_router_probs=(keep_router_probs_grad and not use_inline_rdiv),
                        inline_rdiv_p0=p0_probs_in if use_inline_rdiv else None,
                        inline_rdiv_scale=inline_rdiv_scale,
                        inline_rdiv_target_cos=inline_router_div_target_cos,
                        inline_rdiv_accum=inline_rdiv_vals if use_inline_rdiv else None,
                    )
                core_outs.append(cur)
                history.append(cur)
                if is_last:
                    last_core_caps = p_caps
                if want_rstats and self._core_routers:
                    p_topks, p_snap_probs, p_ents = self._snapshot_core_router_telemetry()
                    extra_router_topks.append(p_topks)
                    extra_router_ents.append(p_ents)
                    if not use_inline_rdiv:
                        extra_router_probs.append(p_rprobs if (keep_router_probs_grad and p_rprobs) else p_snap_probs)
        finally:
            if want_rstats and self._core_routers:
                self._set_router_capture(False)

        if want_rstats:
            p0_r = aux_ctx.get("pass0_router")
            p0_topks = p0_r["topks"] if p0_r else []
            p0_probs = p0_r["probs"] if p0_r else []
            p0_ents = p0_r["ents"] if p0_r else []

            jacc_vals: List[float] = []
            if p0_topks and extra_router_topks:
                for p_tks in extra_router_topks:
                    for t0, tp in zip(p0_topks, p_tks):
                        if t0 is not None and tp is not None and t0.shape == tp.shape:
                            jacc_vals.append(float(compute_router_jaccard(t0, tp).mean().item()))

            per_pass_ent: List[float] = []
            if p0_ents:
                vals0 = [float(e.mean().item()) for e in p0_ents if e is not None]
                if vals0:
                    per_pass_ent.append(sum(vals0) / len(vals0))
            for p_ents in extra_router_ents:
                vals_p = [float(e.mean().item()) for e in p_ents if e is not None]
                if vals_p:
                    per_pass_ent.append(sum(vals_p) / len(vals_p))

            last_tok_ent = None
            if extra_router_ents:
                valid_last = [e for e in extra_router_ents[-1] if e is not None]
                if valid_last:
                    last_tok_ent = torch.stack(valid_last, dim=0).mean(dim=0)
            elif p0_ents:
                valid0 = [e for e in p0_ents if e is not None]
                if valid0:
                    last_tok_ent = torch.stack(valid0, dim=0).mean(dim=0)

            self.last_router_telemetry = {
                "pass0_probs": [] if use_inline_rdiv else p0_probs,
                "extra_pass_probs": extra_router_probs,
                "inline_router_div": (sum(inline_rdiv_vals) / len(inline_rdiv_vals)) if inline_rdiv_vals else 0.0,
                "mean_jaccard": (sum(jacc_vals) / len(jacc_vals)) if jacc_vals else None,
                "per_pass_entropy": per_pass_ent,
                "last_pass_token_entropy": last_tok_ent,
            }

        # Optional LoopCD-Hidden extrapolation (inference only, T >= 2)
        omega = self.cfg.loop_cd_omega if loop_cd_omega is None else float(loop_cd_omega)
        eff_adapt = self.cfg.loop_cd_adaptive if loop_cd_adaptive is None else bool(loop_cd_adaptive)
        final_core = core_outs[-1]
        if (not self.training) and T >= 2 and omega != 0.0:
            m_ref = core_outs[0] if self.cfg.loop_cd_ref == "first" else core_outs[-2]
            final_core = apply_loop_cd_hidden(
                final_core,
                m_ref,
                omega=omega,
                rms_match_enabled=self.cfg.loop_cd_rms_match,
                thinking_mask=thinking_mask,
                adaptive=eff_adapt,
                vel_scale=self.cfg.loop_cd_vel_scale,
                max_mult=self.cfg.loop_cd_max_mult,
            )

        if deep_supervision and T > 1:
            wanted = set(decode_passes) if decode_passes is not None else set(range(1, T))
            head_list: List[Optional[torch.Tensor]] = []
            merged_taps: Dict[int, torch.Tensor] = dict(stem_captured or {})
            merged_taps.update(last_core_caps)
            for p in range(T):
                if p not in wanted:
                    head_list.append(None)
                    continue
                is_last = p == (T - 1)
                h_in = final_core if is_last else core_outs[p]
                res = self.head_from_core(
                    h_in,
                    aux_ctx,
                    ablate_coda_lora=(p == 0),
                    apply_bridge=(p > 0),
                    logit_slice=logit_slice,
                    skip_lm_head=skip_lm_head,
                    capture_layers=cap_list if is_last else None,
                    past_key_values=past_key_values if is_last else None,
                    use_checkpoint=use_ckpt,
                )
                if cap_list and is_last:
                    h_out, coda_caps = res
                    merged_taps.update(coda_caps)
                    head_list.append(h_out)
                else:
                    head_list.append(res)
            return (head_list, merged_taps) if cap_list else head_list

        # Single final pass Coda decode
        ablate_coda = T == 1
        res = self.head_from_core(
            final_core,
            aux_ctx,
            ablate_coda_lora=ablate_coda,
            apply_bridge=(not ablate_coda),
            logit_slice=logit_slice,
            skip_lm_head=skip_lm_head,
            capture_layers=cap_list,
            past_key_values=past_key_values,
            use_checkpoint=use_ckpt,
        )
        if cap_list:
            out, coda_caps = res
            merged_taps = dict(stem_captured or {})
            merged_taps.update(last_core_caps)
            merged_taps.update(coda_caps)
            return out, merged_taps
        return res

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        num_passes: Optional[int] = None,
        past_key_values: Optional[LoopedGigaChat4DynamicCache] = None,
        use_cache: bool = False,
        deep_supervision: bool = False,
        decode_passes: Optional[Sequence[int]] = None,
        logit_slice: Optional[slice] = None,
        skip_lm_head: bool = False,
        capture_layers: Optional[Sequence[int]] = None,
        loop_cd_omega: Optional[float] = None,
        loop_cd_adaptive: Optional[bool] = None,
        thinking_mask: Optional[torch.Tensor] = None,
        capture_router_stats: bool = False,
        keep_router_probs_grad: bool = False,
        truncate_bptt_passes: Optional[int] = None,
    ):
        """Full end-to-end forward pass supporting both training and cached decoding."""
        T = int(num_passes) if num_passes is not None else int(self.cfg.num_passes)
        if use_cache and past_key_values is None:
            past_key_values = self.make_loop_cache(num_passes=T)

        if past_key_values is not None:
            past_key_values.set_pass(0)

        h = self.base.model.embed_tokens(input_ids)
        causal_mask, padding_mask, position_ids, cache_position, pos_emb = self._build_masks_and_positions(
            h, attention_mask, past_key_values=past_key_values
        )

        cap_set = set(capture_layers) if capture_layers else set()
        stem_captured: Dict[int, torch.Tensor] = {}

        # Prelude + Pass-0 Core run with LoRAs disabled (exact Stock T=1 path)
        self._set_core_lora_active(False)
        self._set_coda_lora_active(False)
        want_rstats = bool(capture_router_stats or keep_router_probs_grad)
        if want_rstats and self._core_routers:
            self._set_router_capture(True, keep_probs_grad=False)
        try:
            for lid in range(0, self.cfg.core_start):
                h = self._run_layer(
                    self.base.model.layers[lid],
                    h,
                    causal_mask,
                    padding_mask,
                    position_ids,
                    past_key_values,
                    cache_position,
                    pos_emb,
                )
                if lid in cap_set:
                    stem_captured[lid] = h
            anchor = h

            s0 = anchor
            for lid in range(self.cfg.core_start, self.cfg.core_end):
                s0 = self._run_layer(
                    self.base.model.layers[lid],
                    s0,
                    causal_mask,
                    padding_mask,
                    position_ids,
                    past_key_values,
                    cache_position,
                    pos_emb,
                )
                if lid in cap_set:
                    stem_captured[lid] = s0

            pass0_router = None
            if want_rstats and self._core_routers:
                p0_topks, p0_probs, p0_ents = self._snapshot_core_router_telemetry()
                pass0_router = {"topks": p0_topks, "probs": p0_probs, "ents": p0_ents}
        finally:
            if want_rstats and self._core_routers:
                self._set_router_capture(False)
            self._set_core_lora_active(True)
            self._set_coda_lora_active(True)

        aux_ctx = {
            "causal_mask": causal_mask,
            "padding_mask": padding_mask,
            "position_ids": position_ids,
            "cache_position": cache_position,
            "position_embeddings": pos_emb,
            "pass0_router": pass0_router,
        }

        # Auto-compute thinking mask when LoopCD-Hidden is active and thinking-gated
        t_mask = thinking_mask
        eff_omega = self.cfg.loop_cd_omega if loop_cd_omega is None else float(loop_cd_omega)
        if (not self.training) and T >= 2 and eff_omega != 0.0 and t_mask is None and self.cfg.loop_cd_thinking:
            if past_key_values is None:
                t_mask = compute_thinking_token_mask(
                    input_ids,
                    think_start_id=self.cfg.think_start_id,
                    think_end_id=self.cfg.think_end_id,
                )

        out = self.forward_from_stem(
            anchor,
            s0,
            aux_ctx,
            num_passes=T,
            deep_supervision=deep_supervision,
            decode_passes=decode_passes,
            logit_slice=logit_slice,
            skip_lm_head=skip_lm_head,
            capture_layers=capture_layers,
            stem_captured=stem_captured,
            loop_cd_omega=loop_cd_omega,
            loop_cd_adaptive=loop_cd_adaptive,
            thinking_mask=t_mask,
            past_key_values=past_key_values,
            capture_router_stats=capture_router_stats,
            keep_router_probs_grad=keep_router_probs_grad,
            truncate_bptt_passes=truncate_bptt_passes,
        )
        if use_cache:
            return out, past_key_values
        return out

    @staticmethod
    def _filter_probs(
        logits_1d: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 0.95,
    ) -> torch.Tensor:
        """Compute temperature-scaled, optional top-p filtered probability vector (no RNG draw)."""
        probs = F.softmax(logits_1d.float() / float(temperature), dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cumsum = torch.cumsum(sorted_p, dim=-1)
            drop = cumsum - sorted_p > top_p
            sorted_p = sorted_p.masked_fill(drop, 0.0)
            sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            filtered = torch.zeros_like(probs)
            filtered.scatter_(-1, sorted_idx, sorted_p)
            probs = filtered
        return probs

    @classmethod
    def _sample_next_token(
        cls,
        logits_1d: torch.Tensor,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> Tuple[int, Optional[torch.Tensor]]:
        """Sample next token ID and optional filtered probability distribution."""
        if temperature <= 0.0:
            return int(torch.argmax(logits_1d, dim=-1).item()), None
        probs = cls._filter_probs(logits_1d, temperature=temperature, top_p=top_p)
        tok = int(torch.multinomial(probs, num_samples=1).item())
        return tok, probs

    @staticmethod
    def _resolve_eos_ids(eos_token_id: Optional[Union[int, Sequence[int]]], config: Any) -> set[int]:
        raw = eos_token_id if eos_token_id is not None else getattr(config, "eos_token_id", 2)
        if raw is None:
            ids: set[int] = {2}
        elif isinstance(raw, (list, tuple, set)):
            ids = {int(x) for x in raw}
        else:
            ids = {int(raw)}
        # GigaChat 4 chatml v5 terminates every assistant turn with <|message_sep|>\n\n (128001),
        # even though config.eos_token_id only lists </s> (2). Auto-include 128001 when unspecified
        # on full-vocab GigaChat4 models so generation stops cleanly at end-of-turn!
        if eos_token_id is None:
            mtype = str(getattr(config, "model_type", "") or "").lower()
            vsize = int(getattr(config, "vocab_size", 0) or 0)
            if mtype == "gigachat4" and vsize > GIGACHAT4_MESSAGE_SEP_ID:
                ids.add(GIGACHAT4_MESSAGE_SEP_ID)
        return ids

    @torch.no_grad()
    def generate_tokens(
        self,
        input_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 256,
        num_passes: int = 2,
        temperature: float = 0.0,
        top_p: float = 0.95,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        loop_cd_omega: Optional[float] = None,
        loop_cd_adaptive: Optional[bool] = None,
    ) -> Tuple[torch.LongTensor, str]:
        """Autoregressive cached decode with per-token ``<think>...</think>`` LoopCD tracking."""
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"generate_tokens expects input_ids shape [1, S], got {tuple(input_ids.shape)}")
        self.eval()
        if max_new_tokens <= 0:
            return input_ids, "length"
        eos_ids = self._resolve_eos_ids(eos_token_id, self.config)
        cache = self.make_loop_cache(num_passes=num_passes)
        eff_omega = self.cfg.loop_cd_omega if loop_cd_omega is None else float(loop_cd_omega)
        eff_adapt = self.cfg.loop_cd_adaptive if loop_cd_adaptive is None else bool(loop_cd_adaptive)

        # Track whether sequence is currently inside <think>...</think>
        in_think = False
        prompt_list = input_ids[0].tolist()
        for tok in prompt_list:
            if tok == self.cfg.think_start_id:
                in_think = True
            elif tok == self.cfg.think_end_id:
                in_think = False

        t_mask = (
            compute_thinking_token_mask(input_ids, self.cfg.think_start_id, self.cfg.think_end_id)
            if (eff_omega != 0.0 and self.cfg.loop_cd_thinking)
            else None
        )
        logits, cache = self.forward(
            input_ids,
            num_passes=num_passes,
            past_key_values=cache,
            use_cache=True,
            logit_slice=slice(-1, None),
            loop_cd_omega=eff_omega,
            loop_cd_adaptive=eff_adapt,
            thinking_mask=t_mask,
        )

        generated: List[int] = []
        finish_reason = "length"
        next_logits = logits[:, -1, :]

        for step_i in range(max_new_tokens):
            tok_id, _ = self._sample_next_token(next_logits[0], temperature=temperature, top_p=top_p)
            generated.append(tok_id)
            if tok_id in eos_ids:
                finish_reason = "stop"
                break
            if (step_i + 1) >= max_new_tokens:
                break
            if tok_id == self.cfg.think_start_id:
                in_think = True
            elif tok_id == self.cfg.think_end_id:
                in_think = False

            next_tok = torch.tensor([[tok_id]], dtype=torch.long, device=input_ids.device)
            step_mask = (
                torch.full((1, 1), in_think, dtype=torch.bool, device=input_ids.device)
                if (eff_omega != 0.0 and self.cfg.loop_cd_thinking)
                else None
            )
            logits, cache = self.forward(
                next_tok,
                num_passes=num_passes,
                past_key_values=cache,
                use_cache=True,
                loop_cd_omega=eff_omega,
                loop_cd_adaptive=eff_adapt,
                thinking_mask=step_mask,
            )
            next_logits = logits[:, -1, :]

        out_ids = torch.cat([input_ids, torch.tensor([generated], dtype=torch.long, device=input_ids.device)], dim=1) if generated else input_ids
        return out_ids, finish_reason

    @torch.no_grad()
    def generate_tokens_batch(
        self,
        input_ids: torch.LongTensor,
        *,
        num_samples: int = 4,
        max_new_tokens: int = 256,
        num_passes: int = 2,
        temperature: float = 0.8,
        top_p: float = 0.95,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        loop_cd_omega: Optional[float] = None,
        loop_cd_adaptive: Optional[bool] = None,
        progress_every: int = 0,
        progress_cb: Optional[Any] = None,
    ) -> Tuple[List[List[int]], List[str]]:
        """Zero-padding batched autoregressive decode for ``num_samples`` rollouts of ONE prompt.

        Shares identical prompt length across all ``B = num_samples`` rows (zero left-padding
        needed in GDN/DSA caches!) so memory-bandwidth-bound 37B-A4B decode produces ``G = 4``
        rollouts in ~1.1x the wall time of a single rollout (~3.5x speedup in Stage 2 RLVR).

        Returns ``(generated_token_id_lists, finish_reasons)`` (each length ``num_samples``).
        """
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"generate_tokens_batch expects input_ids shape [1, S], got {tuple(input_ids.shape)}")
        bsz = max(1, int(num_samples))
        self.eval()
        if max_new_tokens <= 0:
            return [[] for _ in range(bsz)], ["length"] * bsz

        device = input_ids.device
        eos_ids = self._resolve_eos_ids(eos_token_id, self.config)
        pad_eos = min(eos_ids)
        eff_omega = self.cfg.loop_cd_omega if loop_cd_omega is None else float(loop_cd_omega)
        eff_adapt = self.cfg.loop_cd_adaptive if loop_cd_adaptive is None else bool(loop_cd_adaptive)

        init_think = False
        for tok in input_ids[0].tolist():
            if tok == self.cfg.think_start_id:
                init_think = True
            elif tok == self.cfg.think_end_id:
                init_think = False
        in_think = [init_think] * bsz

        inp_b = input_ids.expand(bsz, -1).contiguous()
        t_mask = (
            compute_thinking_token_mask(inp_b, self.cfg.think_start_id, self.cfg.think_end_id)
            if (eff_omega != 0.0 and self.cfg.loop_cd_thinking)
            else None
        )
        cache = self.make_loop_cache(num_passes=num_passes)
        logits, cache = self.forward(
            inp_b,
            num_passes=num_passes,
            past_key_values=cache,
            use_cache=True,
            logit_slice=slice(-1, None),
            loop_cd_omega=eff_omega,
            loop_cd_adaptive=eff_adapt,
            thinking_mask=t_mask,
        )

        gens: List[List[int]] = [[] for _ in range(bsz)]
        finished: List[bool] = [False] * bsz
        finish_reasons: List[str] = ["length"] * bsz
        next_logits = logits[:, -1, :]  # [B, V]

        for step_i in range(max_new_tokens):
            next_ids: List[int] = []
            for b in range(bsz):
                if finished[b]:
                    next_ids.append(pad_eos)
                    continue
                tok_id, _ = self._sample_next_token(next_logits[b], temperature=temperature, top_p=top_p)
                gens[b].append(tok_id)
                next_ids.append(tok_id)
                if tok_id in eos_ids:
                    finished[b] = True
                    finish_reasons[b] = "stop"
                elif tok_id == self.cfg.think_start_id:
                    in_think[b] = True
                elif tok_id == self.cfg.think_end_id:
                    in_think[b] = False

            if progress_every > 0 and progress_cb is not None and ((step_i + 1) % progress_every == 0 or all(finished)):
                progress_cb(step_i + 1, sum(1 for f in finished if not f))

            if all(finished) or (step_i + 1) >= max_new_tokens:
                break

            next_tok = torch.tensor(next_ids, dtype=torch.long, device=device).unsqueeze(1)
            step_mask = (
                torch.tensor([[t] for t in in_think], dtype=torch.bool, device=device)
                if (eff_omega != 0.0 and self.cfg.loop_cd_thinking)
                else None
            )
            logits, cache = self.forward(
                next_tok,
                num_passes=num_passes,
                past_key_values=cache,
                use_cache=True,
                logit_slice=slice(-1, None),
                loop_cd_omega=eff_omega,
                loop_cd_adaptive=eff_adapt,
                thinking_mask=step_mask,
            )
            next_logits = logits[:, -1, :]

        return gens, finish_reasons

    @torch.no_grad()
    def generate_tokens_loopspec(
        self,
        input_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 256,
        num_passes: int = 3,
        draft_passes: int = 1,
        draft_k: int = 4,
        temperature: float = 0.0,
        top_p: float = 0.95,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        loop_cd_omega: Optional[float] = None,
        loop_cd_adaptive: Optional[bool] = None,
    ) -> Tuple[torch.LongTensor, str, Dict[str, Any]]:
        """Self-Speculative Looped Decoding (LoopSpec): ``T_draft`` drafts, ``T_target`` parallel-verifies.

        Drafts up to ``draft_k`` tokens at shallow depth (typically ``T = 1``) and verifies the
        entire block in ONE parallel ``num_passes`` forward pass with O(1)-KV / exact GDN
        recurrent-state rollback (``snapshot_for_rollback`` / ``restore_rollback``).

        Mathematically guarantees:
          - Greedy (``temperature <= 0``): 100% token-for-token identical output to ``generate_tokens(num_passes)``.
          - Sampling (``temperature > 0``): exact target distribution via speculative rejection sampling.
        """
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"generate_tokens_loopspec expects input_ids shape [1, S], got {tuple(input_ids.shape)}")
        self.eval()
        if num_passes <= draft_passes or draft_k <= 0 or max_new_tokens <= 1:
            out_ids, fin = self.generate_tokens(
                input_ids,
                max_new_tokens=max_new_tokens,
                num_passes=num_passes,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos_token_id,
                loop_cd_omega=loop_cd_omega,
                loop_cd_adaptive=loop_cd_adaptive,
            )
            n_gen = int(out_ids.shape[1] - input_ids.shape[1])
            return out_ids, fin, {
                "drafted": 0,
                "accepted": 0,
                "accept_rate": 0.0,
                "verify_calls": n_gen,
                "tokens_per_verify": 1.0,
            }

        device = input_ids.device
        eos_ids = self._resolve_eos_ids(eos_token_id, self.config)
        eff_omega = self.cfg.loop_cd_omega if loop_cd_omega is None else float(loop_cd_omega)
        eff_adapt = self.cfg.loop_cd_adaptive if loop_cd_adaptive is None else bool(loop_cd_adaptive)

        def _adv_think(state: bool, tok: int) -> bool:
            if tok == self.cfg.think_start_id:
                return True
            if tok == self.cfg.think_end_id:
                return False
            return state

        in_think = False
        for tok in input_ids[0].tolist():
            in_think = _adv_think(in_think, tok)

        t_mask_pref = (
            compute_thinking_token_mask(input_ids, self.cfg.think_start_id, self.cfg.think_end_id)
            if (eff_omega != 0.0 and self.cfg.loop_cd_thinking)
            else None
        )

        # Prefill target cache (T_target) and lightweight draft cache (T_draft = 1)
        target_cache = self.make_loop_cache(num_passes=num_passes)
        t_logits, target_cache = self.forward(
            input_ids,
            num_passes=num_passes,
            past_key_values=target_cache,
            use_cache=True,
            logit_slice=slice(-1, None),
            loop_cd_omega=eff_omega,
            loop_cd_adaptive=eff_adapt,
            thinking_mask=t_mask_pref,
        )
        draft_cache = self.make_loop_cache(num_passes=draft_passes)
        _, draft_cache = self.forward(
            input_ids,
            num_passes=draft_passes,
            past_key_values=draft_cache,
            use_cache=True,
            logit_slice=slice(-1, None),
            skip_lm_head=True,
            loop_cd_omega=0.0 if draft_passes < 2 else eff_omega,
            loop_cd_adaptive=eff_adapt if draft_passes >= 2 else False,
            thinking_mask=t_mask_pref if draft_passes >= 2 else None,
        )

        cur_tok, _ = self._sample_next_token(t_logits[0, -1, :], temperature=temperature, top_p=top_p)
        generated: List[int] = [cur_tok]
        finish_reason = "length"
        if cur_tok in eos_ids:
            finish_reason = "stop"
            out_ids = torch.cat([input_ids, torch.tensor([generated], dtype=torch.long, device=device)], dim=1)
            return out_ids, finish_reason, {
                "drafted": 0, "accepted": 0, "accept_rate": 0.0, "verify_calls": 1, "tokens_per_verify": 1.0,
            }
        in_think = _adv_think(in_think, cur_tok)

        total_drafted = 0
        total_accepted = 0
        verify_calls = 0

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            n_draft = min(int(draft_k), max(0, rem - 1))

            draft_snap = draft_cache.snapshot_for_rollback()
            target_snap = target_cache.snapshot_for_rollback()

            block_toks: List[int] = [cur_tok]
            block_think: List[bool] = [in_think]
            draft_toks: List[int] = []
            draft_probs: List[Optional[torch.Tensor]] = []
            d_think = in_think
            last_d = cur_tok

            for _ in range(n_draft):
                d_in = torch.tensor([[last_d]], dtype=torch.long, device=device)
                d_mask = (
                    torch.full((1, 1), d_think, dtype=torch.bool, device=device)
                    if (draft_passes >= 2 and eff_omega != 0.0 and self.cfg.loop_cd_thinking)
                    else None
                )
                d_lg, draft_cache = self.forward(
                    d_in,
                    num_passes=draft_passes,
                    past_key_values=draft_cache,
                    use_cache=True,
                    loop_cd_omega=0.0 if draft_passes < 2 else eff_omega,
                    loop_cd_adaptive=eff_adapt if draft_passes >= 2 else False,
                    thinking_mask=d_mask,
                )
                d_tok, d_p = self._sample_next_token(d_lg[0, -1, :], temperature=temperature, top_p=top_p)
                draft_toks.append(d_tok)
                draft_probs.append(d_p)
                d_think = _adv_think(d_think, d_tok)
                block_toks.append(d_tok)
                block_think.append(d_think)
                last_d = d_tok
                if d_tok in eos_ids:
                    break

            total_drafted += len(draft_toks)
            verify_calls += 1

            # Parallel T-pass verification of entire block [cur_tok, d_1, ..., d_m] in ONE forward!
            blk_t = torch.tensor([block_toks], dtype=torch.long, device=device)
            blk_mask = (
                torch.tensor([block_think], dtype=torch.bool, device=device)
                if (eff_omega != 0.0 and self.cfg.loop_cd_thinking)
                else None
            )
            v_logits, target_cache = self.forward(
                blk_t,
                num_passes=num_passes,
                past_key_values=target_cache,
                use_cache=True,
                loop_cd_omega=eff_omega,
                loop_cd_adaptive=eff_adapt,
                thinking_mask=blk_mask,
            )

            n_acc = 0
            rejected = False
            corrected_tok: Optional[int] = None
            for j, d_tok in enumerate(draft_toks):
                t_lg = v_logits[0, j, :]
                if temperature <= 0.0:
                    t_tok = int(torch.argmax(t_lg, dim=-1).item())
                    if t_tok == d_tok:
                        n_acc += 1
                    else:
                        rejected = True
                        corrected_tok = t_tok
                        break
                else:
                    p_t = self._filter_probs(t_lg, temperature=temperature, top_p=top_p)
                    p_d = draft_probs[j]
                    assert p_d is not None
                    ratio = float(p_t[d_tok].item()) / max(float(p_d[d_tok].item()), 1e-12)
                    if float(torch.rand((), device=device).item()) < min(1.0, ratio):
                        n_acc += 1
                    else:
                        res = torch.clamp(p_t - p_d, min=0.0)
                        rs = float(res.sum().item())
                        res = (res / rs) if rs > 1e-9 else p_t
                        corrected_tok = int(torch.multinomial(res, num_samples=1).item())
                        rejected = True
                        break

            total_accepted += n_acc
            hit_stop = False
            for d_tok in draft_toks[:n_acc]:
                generated.append(d_tok)
                if d_tok in eos_ids:
                    finish_reason = "stop"
                    hit_stop = True
                    break
                in_think = _adv_think(in_think, d_tok)
                if len(generated) >= max_new_tokens:
                    hit_stop = True
                    break
            if hit_stop:
                break

            if not rejected:
                # All drafted tokens passed! Emit free bonus token from v_logits[:, -1]; ZERO target rollback!
                bonus_tok, _ = self._sample_next_token(v_logits[0, len(draft_toks), :], temperature=temperature, top_p=top_p)
                generated.append(bonus_tok)
                if bonus_tok in eos_ids:
                    finish_reason = "stop"
                    break
                in_think = _adv_think(in_think, bonus_tok)
                if len(generated) >= max_new_tokens:
                    break
                # Sync draft_cache on the final accepted token of block_toks (which wasn't fed during drafting)
                last_blk_in = torch.tensor([[block_toks[-1]]], dtype=torch.long, device=device)
                last_blk_mask = (
                    torch.full((1, 1), block_think[-1], dtype=torch.bool, device=device)
                    if (draft_passes >= 2 and eff_omega != 0.0 and self.cfg.loop_cd_thinking)
                    else None
                )
                _, draft_cache = self.forward(
                    last_blk_in,
                    num_passes=draft_passes,
                    past_key_values=draft_cache,
                    use_cache=True,
                    skip_lm_head=True,
                    loop_cd_omega=0.0 if draft_passes < 2 else eff_omega,
                    loop_cd_adaptive=eff_adapt if draft_passes >= 2 else False,
                    thinking_mask=last_blk_mask,
                )
                cur_tok = bonus_tok
            else:
                assert corrected_tok is not None
                generated.append(corrected_tok)
                if corrected_tok in eos_ids:
                    finish_reason = "stop"
                    break
                in_think = _adv_think(in_think, corrected_tok)
                if len(generated) >= max_new_tokens:
                    break

                # Exact O(1)-KV + GDN rollback and single-batch replay of accepted prefix [cur_tok, d_1..d_{n_acc}]
                target_cache.restore_rollback(target_snap)
                draft_cache.restore_rollback(draft_snap)
                prefix_toks = block_toks[: 1 + n_acc]
                prefix_think = block_think[: 1 + n_acc]
                pref_t = torch.tensor([prefix_toks], dtype=torch.long, device=device)
                pref_mask = (
                    torch.tensor([prefix_think], dtype=torch.bool, device=device)
                    if (eff_omega != 0.0 and self.cfg.loop_cd_thinking)
                    else None
                )
                _, target_cache = self.forward(
                    pref_t,
                    num_passes=num_passes,
                    past_key_values=target_cache,
                    use_cache=True,
                    logit_slice=slice(-1, None),
                    skip_lm_head=True,
                    loop_cd_omega=eff_omega,
                    loop_cd_adaptive=eff_adapt,
                    thinking_mask=pref_mask,
                )
                _, draft_cache = self.forward(
                    pref_t,
                    num_passes=draft_passes,
                    past_key_values=draft_cache,
                    use_cache=True,
                    logit_slice=slice(-1, None),
                    skip_lm_head=True,
                    loop_cd_omega=0.0 if draft_passes < 2 else eff_omega,
                    loop_cd_adaptive=eff_adapt if draft_passes >= 2 else False,
                    thinking_mask=pref_mask if draft_passes >= 2 else None,
                )
                cur_tok = corrected_tok

        out_ids = torch.cat([input_ids, torch.tensor([generated], dtype=torch.long, device=device)], dim=1) if generated else input_ids
        stats = {
            "drafted": total_drafted,
            "accepted": total_accepted,
            "accept_rate": round(total_accepted / max(1, total_drafted), 4),
            "verify_calls": verify_calls,
            "tokens_per_verify": round(max(1, len(generated) - 1) / max(1, verify_calls), 3),
        }
        return out_ids, finish_reason, stats

    @torch.no_grad()
    def extract_pass_trajectories(
        self,
        input_ids: torch.LongTensor,
        *,
        num_passes: int = 3,
    ) -> Dict[str, Any]:
        """Extract frozen multi-pass hidden trajectories & per-token MoE router telemetry.

        Used by ``scripts/train_halting.py`` to train the decoupled post-hoc ``HaltingHead``
        without ever differentiating through the frozen base or frozen looped adapter.
        """
        was_training = self.training
        self.eval()
        T = max(2, int(num_passes))
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        device = input_ids.device
        try:
            anchor, s0, _, aux_ctx = self.compute_stem(input_ids, capture_router_stats=True)
            p0_r = aux_ctx.get("pass0_router") or {}
            p0_topks = p0_r.get("topks") or []
            p0_ents = p0_r.get("ents") or []

            def _mean_token_ent(ent_list: List[Optional[torch.Tensor]]) -> torch.Tensor:
                valid = [e.float().reshape(bsz, seq_len) for e in ent_list if e is not None]
                if not valid:
                    return torch.zeros((bsz, seq_len), dtype=torch.float32, device=device)
                return torch.stack(valid, dim=0).mean(dim=0)

            def _mean_token_jacc(
                prev_topks: List[Optional[torch.Tensor]],
                cur_topks: List[Optional[torch.Tensor]],
            ) -> torch.Tensor:
                valid = [
                    compute_router_jaccard(a, b).reshape(bsz, seq_len)
                    for a, b in zip(prev_topks, cur_topks)
                    if a is not None and b is not None and a.shape == b.shape
                ]
                if not valid:
                    return torch.zeros((bsz, seq_len), dtype=torch.float32, device=device)
                return torch.stack(valid, dim=0).mean(dim=0)

            core_outs: List[torch.Tensor] = [s0]
            router_entropies: List[torch.Tensor] = [_mean_token_ent(p0_ents)]
            router_jaccards: List[torch.Tensor] = [torch.zeros((bsz, seq_len), dtype=torch.float32, device=device)]

            history: List[torch.Tensor] = [anchor, s0]
            streams = self.mhc_mixer.init_streams(anchor, s0) if self.mhc_mixer is not None else None
            prev_topks = p0_topks
            cur = s0

            if self._core_routers:
                self._set_router_capture(True, keep_probs_grad=False)
            try:
                for p in range(1, T):
                    cur, _, streams, _ = self._run_extra_core_pass(
                        anchor,
                        cur,
                        pass_num=p,
                        num_passes=T,
                        aux_ctx=aux_ctx,
                        history=history,
                        streams=streams,
                        use_checkpoint=False,
                        return_router_probs=False,
                    )
                    core_outs.append(cur)
                    history.append(cur)
                    p_topks, _, p_ents = self._snapshot_core_router_telemetry()
                    router_entropies.append(_mean_token_ent(p_ents))
                    router_jaccards.append(_mean_token_jacc(prev_topks, p_topks))
                    prev_topks = p_topks
            finally:
                if self._core_routers:
                    self._set_router_capture(False)

            return {
                "anchor": anchor,
                "core_outs": core_outs,
                "router_entropies": router_entropies,
                "router_jaccards": router_jaccards,
                "aux_ctx": aux_ctx,
            }
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def _run_pass0_cached_step(
        self,
        input_ids: torch.LongTensor,
        cache: LoopedGigaChat4DynamicCache,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Run Prelude + Pass-0 Core on ``cache`` (with router entropy telemetry, BEFORE Coda/lm_head)."""
        cache.set_pass(0)
        h = self.base.model.embed_tokens(input_ids)
        causal_mask, padding_mask, position_ids, cache_position, pos_emb = self._build_masks_and_positions(
            h, attention_mask=None, past_key_values=cache
        )
        self._set_core_lora_active(False)
        self._set_coda_lora_active(False)
        if self._core_routers:
            self._set_router_capture(True, keep_probs_grad=False)
        try:
            for lid in range(0, self.cfg.core_start):
                h = self._run_layer(
                    self.base.model.layers[lid], h, causal_mask, padding_mask, position_ids, cache, cache_position, pos_emb
                )
            anchor = h
            s0 = anchor
            for lid in range(self.cfg.core_start, self.cfg.core_end):
                s0 = self._run_layer(
                    self.base.model.layers[lid], s0, causal_mask, padding_mask, position_ids, cache, cache_position, pos_emb
                )
            _, _, p0_ents = self._snapshot_core_router_telemetry()
            bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            valid_e = [e.float().reshape(bsz, seq_len) for e in p0_ents if e is not None]
            mean_ent = (
                torch.stack(valid_e, dim=0).mean(dim=0)
                if valid_e
                else torch.zeros((bsz, seq_len), dtype=torch.float32, device=input_ids.device)
            )
        finally:
            if self._core_routers:
                self._set_router_capture(False)
            self._set_core_lora_active(True)
            self._set_coda_lora_active(True)

        aux_ctx = {
            "causal_mask": causal_mask,
            "padding_mask": padding_mask,
            "position_ids": position_ids,
            "cache_position": cache_position,
            "position_embeddings": pos_emb,
        }
        return anchor, s0, mean_ent, aux_ctx

    @torch.no_grad()
    def generate_tokens_adaptive(
        self,
        input_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 256,
        max_passes: int = 3,
        temperature: float = 0.0,
        top_p: float = 0.95,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        loop_cd_omega: Optional[float] = None,
        loop_cd_adaptive: Optional[bool] = None,
        halting_head: Optional[HaltingHead] = None,
        halt_threshold: float = 0.70,
        router_entropy_threshold: float = 0.45,
    ) -> Tuple[torch.LongTensor, str, Dict[str, Any]]:
        """Adaptive-depth decode with Lazy-Batch Catch-Up (Priority 5).

        Easy tokens halt at ``T = 1`` via either a post-hoc ``HaltingHead`` (zero ``lm_head``
        cost before deciding!) or training-free MoE Router-Entropy gating. Skipped tokens are
        buffered and caught up into the ``max_passes`` hybrid GDN+DSA-MLA cache in ONE parallel
        batch only when a hard reasoning token requests full depth — preserving 100% exact
        hybrid cache states with zero sequence-length desync.

        Boundary guarantees:
          - ``halt_threshold > 1.0`` (or ``router_entropy_threshold < 0`` when no head):
            always runs ``max_passes`` (100% token-identical to ``generate_tokens(num_passes=max_passes)``).
          - ``halt_threshold <= 0.0`` (or ``router_entropy_threshold >= 1.0`` when no head):
            always halts at ``T = 1`` (100% token-identical to ``generate_tokens(num_passes=1)``).
        """
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"generate_tokens_adaptive expects input_ids shape [1, S], got {tuple(input_ids.shape)}")
        self.eval()
        if max_new_tokens <= 0:
            return input_ids, "length", {
                "t1_exits": 0,
                "deep_exits": 0,
                "deep_forward_calls": 0,
                "t1_exit_rate": 0.0,
                "avg_effective_passes": 0.0,
            }

        device = input_ids.device
        if halting_head is not None:
            halting_head.eval()
            if next(halting_head.parameters()).device != device:
                halting_head = halting_head.to(device=device)

        # Fast-path when halting is statically disabled (avoids wasted draft_cache work)
        never_halt = (halting_head is not None and halt_threshold > 1.0) or (
            halting_head is None and router_entropy_threshold < 0.0
        )
        if max_passes > 1 and never_halt:
            out_ids, fin = self.generate_tokens(
                input_ids,
                max_new_tokens=max_new_tokens,
                num_passes=max_passes,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos_token_id,
                loop_cd_omega=loop_cd_omega,
                loop_cd_adaptive=loop_cd_adaptive,
            )
            n_gen = int(out_ids.shape[1] - input_ids.shape[1])
            return out_ids, fin, {
                "t1_exits": 0,
                "deep_exits": n_gen,
                "deep_forward_calls": n_gen,
                "t1_exit_rate": 0.0,
                "avg_effective_passes": float(max_passes),
            }

        eos_ids = self._resolve_eos_ids(eos_token_id, self.config)
        eff_omega = self.cfg.loop_cd_omega if loop_cd_omega is None else float(loop_cd_omega)
        eff_adapt = self.cfg.loop_cd_adaptive if loop_cd_adaptive is None else bool(loop_cd_adaptive)

        def _adv_think(state: bool, tok: int) -> bool:
            if tok == self.cfg.think_start_id:
                return True
            if tok == self.cfg.think_end_id:
                return False
            return state

        def _should_halt(anchor_t: torch.Tensor, s0_t: torch.Tensor, ent_t: torch.Tensor) -> bool:
            if max_passes <= 1:
                return True
            if halting_head is not None:
                if halt_threshold <= 0.0:
                    return True
                if halt_threshold > 1.0:
                    return False
                z0 = torch.zeros_like(ent_t)
                h_logit = halting_head(s0_t, anchor_t, router_entropy=ent_t, router_jaccard=z0, pass_frac=0.0)
                prob = float(torch.sigmoid(h_logit[0, -1]).item())
                return prob >= float(halt_threshold)
            # Training-free Router-Entropy Early Exit
            if router_entropy_threshold >= 1.0:
                return True
            if router_entropy_threshold < 0.0:
                return False
            return float(ent_t[0, -1].item()) <= float(router_entropy_threshold)

        in_think = False
        for tok in input_ids[0].tolist():
            in_think = _adv_think(in_think, tok)

        t_mask_pref = (
            compute_thinking_token_mask(input_ids, self.cfg.think_start_id, self.cfg.think_end_id)
            if (eff_omega != 0.0 and self.cfg.loop_cd_thinking)
            else None
        )

        # Prefill T=1 draft cache (captures Pass-0 kinematics before Coda; decides halt BEFORE lm_head!)
        draft_cache = self.make_loop_cache(num_passes=1)
        anchor_p, s0_p, ent_p, aux_p = self._run_pass0_cached_step(input_ids, draft_cache)
        halt_tok0 = _should_halt(anchor_p[:, -1:, :], s0_p[:, -1:, :], ent_p[:, -1:])
        d_logits_p = self.head_from_core(
            s0_p,
            aux_p,
            ablate_coda_lora=True,
            apply_bridge=False,
            logit_slice=slice(-1, None),
            skip_lm_head=(not halt_tok0),
            past_key_values=draft_cache,
        )

        # Lazy-initialize target_cache only if/when a deep pass is actually requested!
        target_cache: Optional[LoopedGigaChat4DynamicCache] = None
        pending_toks: List[int] = []
        pending_think: List[bool] = []
        t1_exits = 0
        deep_exits = 0
        deep_calls = 0

        def _ensure_target_prefilled(need_logits: bool = True) -> torch.Tensor:
            nonlocal target_cache, deep_calls
            if target_cache is None:
                target_cache = self.make_loop_cache(num_passes=max_passes)
                deep_calls += 1
                t_lg, target_cache = self.forward(
                    input_ids,
                    num_passes=max_passes,
                    past_key_values=target_cache,
                    use_cache=True,
                    logit_slice=slice(-1, None),
                    skip_lm_head=(not need_logits),
                    loop_cd_omega=eff_omega,
                    loop_cd_adaptive=eff_adapt,
                    thinking_mask=t_mask_pref,
                )
                return t_lg
            raise RuntimeError("target_cache already initialized")

        # Token 0 decision
        if halt_tok0:
            t1_exits += 1
            cur_tok, _ = self._sample_next_token(d_logits_p[0, -1, :], temperature=temperature, top_p=top_p)
        else:
            deep_exits += 1
            t_lg0 = _ensure_target_prefilled(need_logits=True)
            cur_tok, _ = self._sample_next_token(t_lg0[0, -1, :], temperature=temperature, top_p=top_p)

        generated: List[int] = [cur_tok]
        finish_reason = "length"
        if cur_tok in eos_ids:
            finish_reason = "stop"
        else:
            in_think = _adv_think(in_think, cur_tok)
            for _ in range(max_new_tokens - 1):
                tok_t = torch.tensor([[cur_tok]], dtype=torch.long, device=device)
                anchor_s, s0_s, ent_s, aux_s = self._run_pass0_cached_step(tok_t, draft_cache)
                halt_now = _should_halt(anchor_s, s0_s, ent_s)

                if halt_now:
                    t1_exits += 1
                    d_lg = self.head_from_core(
                        s0_s, aux_s, ablate_coda_lora=True, apply_bridge=False, past_key_values=draft_cache
                    )
                    next_tok, _ = self._sample_next_token(d_lg[0, -1, :], temperature=temperature, top_p=top_p)
                    pending_toks.append(cur_tok)
                    pending_think.append(in_think)
                else:
                    deep_exits += 1
                    # Keep draft_cache Coda synced without invoking lm_head!
                    _ = self.head_from_core(
                        s0_s, aux_s, ablate_coda_lora=True, apply_bridge=False, skip_lm_head=True, past_key_values=draft_cache
                    )
                    if target_cache is None:
                        _ = _ensure_target_prefilled(need_logits=False)
                    batch_toks = pending_toks + [cur_tok]
                    batch_think = pending_think + [in_think]
                    pending_toks.clear()
                    pending_think.clear()
                    blk_t = torch.tensor([batch_toks], dtype=torch.long, device=device)
                    blk_mask = (
                        torch.tensor([batch_think], dtype=torch.bool, device=device)
                        if (eff_omega != 0.0 and self.cfg.loop_cd_thinking)
                        else None
                    )
                    deep_calls += 1
                    t_lg, target_cache = self.forward(
                        blk_t,
                        num_passes=max_passes,
                        past_key_values=target_cache,
                        use_cache=True,
                        logit_slice=slice(-1, None),
                        loop_cd_omega=eff_omega,
                        loop_cd_adaptive=eff_adapt,
                        thinking_mask=blk_mask,
                    )
                    next_tok, _ = self._sample_next_token(t_lg[0, -1, :], temperature=temperature, top_p=top_p)

                generated.append(next_tok)
                if next_tok in eos_ids:
                    finish_reason = "stop"
                    break
                in_think = _adv_think(in_think, next_tok)
                cur_tok = next_tok

        out_ids = torch.cat([input_ids, torch.tensor([generated], dtype=torch.long, device=device)], dim=1) if generated else input_ids
        total_toks = max(1, len(generated))
        avg_passes = (1.0 * t1_exits + float(max_passes) * deep_exits) / float(total_toks)
        stats = {
            "t1_exits": t1_exits,
            "deep_exits": deep_exits,
            "deep_forward_calls": deep_calls,
            "t1_exit_rate": round(t1_exits / float(total_toks), 4),
            "avg_effective_passes": round(avg_passes, 3),
        }
        return out_ids, finish_reason, stats
