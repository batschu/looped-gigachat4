"""Core recurrent-depth adapter building blocks for LoopedGigaChat4 (PyTorch).

Faithfully ports the exact mathematical invariants of ``jasontitus/loopedqwen``
(zero-init step-0 bit-exact identity, non-zero step-0 gate gradients, per-pass
and remaining-pass conditioning, zero-WD 1D gates/norms, LoopCD-Hidden with
RMS matching) plus GigaChat4-specific ``LoopedRouterWrapper`` for
``GigaChat4TopkRouter`` (sigmoid + ``e_score_correction_bias``).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def rms_match(u: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Scale tensor ``u`` per token so its RMS matches ``ref`` in FP32."""
    uf = u.float()
    rf = ref.float()
    u_rms = torch.sqrt(uf.pow(2).mean(dim=-1, keepdim=True) + eps)
    r_rms = torch.sqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return uf * (r_rms / u_rms)


class RMSNormFP32(nn.Module):
    """FP32 RMSNorm (unit-initialized weight) for recurrent adapter modules."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return xf * inv_rms * self.weight


class PassLoRALinear(nn.Module):
    """Frozen linear layer + FP32 rank-r delta with ``B = 0`` init and pass/rem gating.

    Works with BF16, FP16, FP32, and quantized (e.g., FP8/NVFP4) frozen base modules
    because ``self.base`` is called unmodified and the low-rank delta is added
    to its output.

    When ``pass_specific_rank > 0`` (v2 Disentangled / Relay Pass-LoRA), allocates an
    additional orthogonal per-pass subspace ``(pass_lora_a[pi], pass_lora_b[pi])`` with
    zero-init ``pass_lora_b`` so Pass 1 can specialize in drafting/planning while Pass 2+
    specializes in verification/correction instead of only rescaling shared directions.
    """

    def __init__(
        self,
        base: nn.Module,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float = 32.0,
        max_extra_passes: int = 0,
        fp32_eval: bool = False,
        pass_specific_rank: int = 0,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        eff_rank = min(rank, in_features, out_features) if rank > 0 else 0
        self.in_features = in_features
        self.out_features = out_features
        self.rank = eff_rank
        self.scale = (
            (alpha / float(eff_rank))
            if (eff_rank > 0 and alpha > 0.0)
            else (1.0 if eff_rank > 0 else 0.0)
        )
        self.fp32_eval = bool(fp32_eval)

        self.lora_a = nn.Parameter(
            torch.randn(eff_rank, in_features, dtype=torch.float32) * (1.0 / math.sqrt(in_features))
        )
        self.lora_b = nn.Parameter(torch.zeros(out_features, eff_rank, dtype=torch.float32))

        self.has_pass_gates = bool(max_extra_passes > 0 and eff_rank > 0)
        if self.has_pass_gates:
            self.pass_delta = nn.Parameter(torch.zeros(max_extra_passes, eff_rank, dtype=torch.float32))
            self.rem_delta = nn.Parameter(torch.zeros(max_extra_passes, eff_rank, dtype=torch.float32))
        else:
            self.register_parameter("pass_delta", None)
            self.register_parameter("rem_delta", None)

        ps_rank = min(int(pass_specific_rank), in_features, out_features) if (pass_specific_rank > 0 and max_extra_passes > 0) else 0
        self.pass_specific_rank = ps_rank
        self.pass_specific_scale = (alpha / float(ps_rank)) if (ps_rank > 0 and alpha > 0.0) else (1.0 if ps_rank > 0 else 0.0)
        if ps_rank > 0:
            self.pass_lora_a = nn.Parameter(
                torch.randn(max_extra_passes, ps_rank, in_features, dtype=torch.float32) * (1.0 / math.sqrt(in_features))
            )
            self.pass_lora_b = nn.Parameter(torch.zeros(max_extra_passes, out_features, ps_rank, dtype=torch.float32))
        else:
            self.register_parameter("pass_lora_a", None)
            self.register_parameter("pass_lora_b", None)

        self._active: bool = True
        self._p_idx: Optional[int] = None
        self._rem_idx: Optional[int] = None
        self._max_slot: Optional[int] = None

    def set_active(self, active: bool) -> None:
        self._active = bool(active)

    def _clamp_slot(self, idx: int) -> int:
        ref = self.pass_delta if self.pass_delta is not None else self.pass_lora_a
        assert ref is not None
        cap = int(ref.shape[0]) - 1
        if self._max_slot is not None:
            cap = min(cap, max(0, int(self._max_slot)))
        return max(0, min(int(idx), cap))

    def set_pass_context(
        self,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> None:
        self._p_idx = int(p_idx) if p_idx is not None else None
        self._rem_idx = int(rem_idx) if rem_idx is not None else None
        self._max_slot = int(max_slot) if max_slot is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self._active or self.rank <= 0:
            return y

        if self.training or self.fp32_eval:
            xf = x.float()
            h = F.linear(xf, self.lora_a)
            pi: Optional[int] = None
            if self.has_pass_gates and self._p_idx is not None and self._rem_idx is not None:
                pi = self._clamp_slot(self._p_idx)
                ri = self._clamp_slot(self._rem_idx)
                gate = 1.0 + self.pass_delta[pi] + self.rem_delta[ri]
                h = h * gate
            delta = F.linear(h, self.lora_b)
            if self.scale != 1.0:
                delta = delta * self.scale
            if self.pass_specific_rank > 0 and self._p_idx is not None:
                assert self.pass_lora_a is not None and self.pass_lora_b is not None
                pi_s = pi if pi is not None else self._clamp_slot(self._p_idx)
                d_ps = F.linear(F.linear(xf, self.pass_lora_a[pi_s]), self.pass_lora_b[pi_s])
                if self.pass_specific_scale != 1.0:
                    d_ps = d_ps * self.pass_specific_scale
                delta = delta + d_ps
            return y + delta.to(dtype=y.dtype)

        # Eval fast path in activation dtype
        dt = x.dtype
        h = F.linear(x, self.lora_a.to(dtype=dt))
        pi_e: Optional[int] = None
        if self.has_pass_gates and self._p_idx is not None and self._rem_idx is not None:
            pi_e = self._clamp_slot(self._p_idx)
            ri_e = self._clamp_slot(self._rem_idx)
            gate = (1.0 + self.pass_delta[pi_e] + self.rem_delta[ri_e]).to(dtype=dt)
            h = h * gate
        delta = F.linear(h, (self.lora_b * self.scale).to(dtype=dt))
        if self.pass_specific_rank > 0 and self._p_idx is not None:
            assert self.pass_lora_a is not None and self.pass_lora_b is not None
            pi_s = pi_e if pi_e is not None else self._clamp_slot(self._p_idx)
            d_ps = F.linear(
                F.linear(x, self.pass_lora_a[pi_s].to(dtype=dt)),
                (self.pass_lora_b[pi_s] * self.pass_specific_scale).to(dtype=dt),
            )
            delta = delta + d_ps
        return y + delta.to(dtype=y.dtype)


class LoopedRouterWrapper(nn.Module):
    """Wraps ``GigaChat4TopkRouter`` with pass-conditioned FP32 rank-r logit LoRA.

    ``GigaChat4TopkRouter`` stores ``self.weight`` (not ``nn.Linear``) plus
    ``e_score_correction_bias`` and applies ``sigmoid`` + grouped top-k routing.
    Injecting a ``B = 0`` LoRA delta directly into ``router_logits`` preserves
    100% bit-exact Step-0 routing while giving clean non-zero gradients via
    ``topk_weights = scores.gather(1, topk_indices)`` on passes ``p >= 1``.

    v2 Upgrades (Priority 3 — MoE Expert Unlocking):
      - ``use_pass_bias=True``: zero-init per-pass/remaining-pass expert logit bias deltas
        (``pass_router_bias``, ``rem_router_bias``) enabling direct per-pass expert priors.
      - ``use_ste=True``: Straight-Through Soft-Router gradient bridge during training so
        ALL ``E`` experts (not just Pass-0's top-k!) receive exact softmax competition
        gradients while keeping forward ``topk_weights`` 100% bit-identical.
      - Optional lightweight routing telemetry (``topk_indices``, ``router_probs``,
        normalized Shannon ``router_entropy``) for Jaccard overlap, pass-diversity loss,
        and Router-Entropy Early Halting.
    """

    def __init__(
        self,
        base_router: nn.Module,
        hidden_size: int,
        n_routed_experts: int,
        rank: int = 16,
        alpha: float = 32.0,
        max_extra_passes: int = 0,
        use_ste: bool = False,
        ste_tau: float = 1.0,
        use_pass_bias: bool = False,
    ) -> None:
        super().__init__()
        self.base = base_router
        for p in self.base.parameters():
            p.requires_grad_(False)

        eff_rank = min(rank, hidden_size, n_routed_experts) if rank > 0 else 0
        self.hidden_size = hidden_size
        self.n_routed_experts = n_routed_experts
        self.rank = eff_rank
        self.scale = (
            (alpha / float(eff_rank))
            if (eff_rank > 0 and alpha > 0.0)
            else (1.0 if eff_rank > 0 else 0.0)
        )
        self.use_ste = bool(use_ste)
        self.ste_tau = max(1e-3, float(ste_tau))

        self.lora_a = nn.Parameter(
            torch.randn(eff_rank, hidden_size, dtype=torch.float32) * (1.0 / math.sqrt(hidden_size))
        )
        self.lora_b = nn.Parameter(torch.zeros(n_routed_experts, eff_rank, dtype=torch.float32))

        self.has_pass_gates = bool(max_extra_passes > 0 and eff_rank > 0)
        if self.has_pass_gates:
            self.pass_delta = nn.Parameter(torch.zeros(max_extra_passes, eff_rank, dtype=torch.float32))
            self.rem_delta = nn.Parameter(torch.zeros(max_extra_passes, eff_rank, dtype=torch.float32))
        else:
            self.register_parameter("pass_delta", None)
            self.register_parameter("rem_delta", None)

        self.has_pass_bias = bool(use_pass_bias and max_extra_passes > 0)
        if self.has_pass_bias:
            self.pass_router_bias = nn.Parameter(torch.zeros(max_extra_passes, n_routed_experts, dtype=torch.float32))
            self.rem_router_bias = nn.Parameter(torch.zeros(max_extra_passes, n_routed_experts, dtype=torch.float32))
        else:
            self.register_parameter("pass_router_bias", None)
            self.register_parameter("rem_router_bias", None)

        self._active: bool = True
        self._p_idx: Optional[int] = None
        self._rem_idx: Optional[int] = None
        self._max_slot: Optional[int] = None

        # Telemetry hooks (off by default for zero overhead)
        self._capture_stats: bool = False
        self._capture_probs_grad: bool = False
        self._last_topk_indices: Optional[torch.Tensor] = None
        self._last_router_probs: Optional[torch.Tensor] = None
        self._last_router_entropy: Optional[torch.Tensor] = None

    def set_active(self, active: bool) -> None:
        self._active = bool(active)

    def set_capture_stats(self, enabled: bool, *, keep_probs_grad: bool = False) -> None:
        self._capture_stats = bool(enabled)
        self._capture_probs_grad = bool(enabled and keep_probs_grad)
        if not enabled:
            self._last_topk_indices = None
            self._last_router_probs = None
            self._last_router_entropy = None

    def _clamp_slot(self, idx: int) -> int:
        ref = self.pass_delta if self.pass_delta is not None else self.pass_router_bias
        assert ref is not None
        cap = int(ref.shape[0]) - 1
        if self._max_slot is not None:
            cap = min(cap, max(0, int(self._max_slot)))
        return max(0, min(int(idx), cap))

    def set_pass_context(
        self,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> None:
        self._p_idx = int(p_idx) if p_idx is not None else None
        self._rem_idx = int(rem_idx) if rem_idx is not None else None
        self._max_slot = int(max_slot) if max_slot is not None else None

    def _record_telemetry(self, router_logits: torch.Tensor, topk_indices: torch.Tensor) -> None:
        if not self._capture_stats:
            return
        self._last_topk_indices = topk_indices.detach()
        if self._capture_probs_grad:
            probs_f32 = F.softmax(router_logits.float(), dim=-1)
            self._last_router_probs = probs_f32
            p_det = probs_f32.detach()
        else:
            with torch.no_grad():
                p_det = F.softmax(router_logits.detach().float(), dim=-1)
            self._last_router_probs = p_det
        with torch.no_grad():
            p_clamped = p_det.clamp_min(1e-9)
            ent = -(p_clamped * torch.log(p_clamped)).sum(dim=-1) / math.log(max(2, self.n_routed_experts))
            self._last_router_entropy = ent

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self._active or self.rank <= 0:
            topk_indices, topk_weights = self.base(hidden_states)
            if self._capture_stats:
                with torch.no_grad():
                    x_flat = hidden_states.view(-1, self.hidden_size).float()
                    base_logits = F.linear(x_flat, self.base.weight.float())
                    self._record_telemetry(base_logits, topk_indices)
            return topk_indices, topk_weights

        x_flat = hidden_states.view(-1, self.hidden_size)
        x_f32 = x_flat.float()
        router_logits = F.linear(x_f32, self.base.weight.float())

        h = F.linear(x_f32, self.lora_a)
        pi: Optional[int] = None
        ri: Optional[int] = None
        if self.has_pass_gates and self._p_idx is not None and self._rem_idx is not None:
            pi = self._clamp_slot(self._p_idx)
            ri = self._clamp_slot(self._rem_idx)
            gate = 1.0 + self.pass_delta[pi] + self.rem_delta[ri]
            h = h * gate
        delta = F.linear(h, self.lora_b)
        if self.scale != 1.0:
            delta = delta * self.scale
        router_logits = router_logits + delta

        if self.has_pass_bias and self._p_idx is not None and self._rem_idx is not None:
            assert self.pass_router_bias is not None and self.rem_router_bias is not None
            pi_b = pi if pi is not None else self._clamp_slot(self._p_idx)
            ri_b = ri if ri is not None else self._clamp_slot(self._rem_idx)
            router_logits = router_logits + self.pass_router_bias[pi_b] + self.rem_router_bias[ri_b]

        scores = router_logits.sigmoid()
        topk_indices = self.base.get_topk_indices(scores)
        topk_weights = scores.gather(1, topk_indices)
        if getattr(self.base, "norm_topk_prob", True):
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights = topk_weights / denominator
        topk_weights = topk_weights * self.base.routed_scaling_factor

        # Straight-Through Soft-Router bridge: preserves bit-exact forward weights while
        # routing competition gradients through full E-expert softmax to ALL 192 experts!
        if self.use_ste and self.training and router_logits.requires_grad:
            soft_probs = F.softmax(router_logits / self.ste_tau, dim=-1)
            soft_topk = soft_probs.gather(1, topk_indices)
            scale_match = (
                topk_weights.detach().sum(dim=-1, keepdim=True)
                / soft_topk.detach().sum(dim=-1, keepdim=True).clamp_min(1e-6)
            )
            soft_matched = soft_topk * scale_match
            topk_weights = topk_weights + (soft_matched - soft_matched.detach())

        self._record_telemetry(router_logits, topk_indices)
        return topk_indices, topk_weights


class WorkspaceEntry(nn.Module):
    """Zero-init anchor-grounded recurrent entry gate before core pass ``p >= 1``.

    At pass ``p >= 1`` with ``p_idx = p - 1`` and ``rem_idx = T - 1 - p``:
        ns = norm_s(s_{p-1}),  na = norm_a(anchor)
        s_hat = rms_match(ns, anchor)
        delta = B(A([ns, na]))   (or SwiGLU B(silu(A_g([ns, na])) * A([ns, na])) in v2)
        x_0^{(p)} = anchor + tanh(g_state) * (s_hat - anchor) + g_mix * delta

    At initialization ``g_state = 0``, ``g_mix = 0``, and ``tok_gate_b = 0``, so
    ``x_0^{(p)} == anchor`` bit-for-bit across every ``T``, while ``s_hat - anchor != 0``
    and ``delta != 0`` ensure gates receive non-zero gradients on step 0.
    """

    def __init__(
        self,
        hidden_size: int,
        rank: int = 128,
        max_extra_passes: int = 7,
        eps: float = 1e-6,
        token_adaptive_gates: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.token_adaptive_gates = bool(token_adaptive_gates)
        self.norm_s = RMSNormFP32(hidden_size, eps=eps)
        self.norm_a = RMSNormFP32(hidden_size, eps=eps)
        eff_rank = min(rank, hidden_size)
        self.entry_a = nn.Parameter(
            torch.randn(eff_rank, hidden_size * 2, dtype=torch.float32) * (1.0 / math.sqrt(hidden_size * 2))
        )
        # Small non-zero B init so dL/dg_mix != 0 on step 0 while g_mix = 0 keeps identity exact
        self.entry_b = nn.Parameter(torch.randn(hidden_size, eff_rank, dtype=torch.float32) * 1e-3)

        if self.token_adaptive_gates:
            self.entry_gate_a = nn.Parameter(
                torch.randn(eff_rank, hidden_size * 2, dtype=torch.float32) * (1.0 / math.sqrt(hidden_size * 2))
            )
            gate_rank = min(32, eff_rank)
            self.tok_gate_a = nn.Parameter(
                torch.randn(gate_rank, hidden_size * 2, dtype=torch.float32) * (1.0 / math.sqrt(hidden_size * 2))
            )
            # Zero-init so token-adaptive gate bias is strictly 0.0 at Step 0
            self.tok_gate_b = nn.Parameter(torch.zeros(2, gate_rank, dtype=torch.float32))
        else:
            self.register_parameter("entry_gate_a", None)
            self.register_parameter("tok_gate_a", None)
            self.register_parameter("tok_gate_b", None)

        self.g_state_base = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.g_mix_base = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))

        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.g_state_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
            self.g_state_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
            self.g_mix_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
            self.g_mix_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
        else:
            self.register_parameter("g_state_pass", None)
            self.register_parameter("g_state_rem", None)
            self.register_parameter("g_mix_pass", None)
            self.register_parameter("g_mix_rem", None)

    def forward(
        self,
        anchor: torch.Tensor,
        s_prev: torch.Tensor,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> torch.Tensor:
        af = anchor.float()
        ns = self.norm_s(s_prev)
        na = self.norm_a(anchor)
        s_hat = rms_match(ns, af)

        cat = torch.cat([ns, na], dim=-1)
        if self.token_adaptive_gates:
            assert self.entry_gate_a is not None and self.tok_gate_a is not None and self.tok_gate_b is not None
            h_inner = F.silu(F.linear(cat, self.entry_gate_a)) * F.linear(cat, self.entry_a)
            delta = F.linear(h_inner, self.entry_b)
        else:
            delta = F.linear(F.linear(cat, self.entry_a), self.entry_b)

        gs = self.g_state_base
        gm = self.g_mix_base
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            assert self.g_state_pass is not None and self.g_state_rem is not None
            assert self.g_mix_pass is not None and self.g_mix_rem is not None
            cap = int(self.g_state_pass.shape[0]) - 1
            if max_slot is not None:
                cap = min(cap, max(0, int(max_slot)))
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            gs = gs + self.g_state_pass[pi] + self.g_state_rem[ri]
            gm = gm + self.g_mix_pass[pi] + self.g_mix_rem[ri]

        if self.token_adaptive_gates:
            assert self.tok_gate_a is not None and self.tok_gate_b is not None
            t_mod = F.linear(F.silu(F.linear(cat, self.tok_gate_a)), self.tok_gate_b)
            gs = gs + t_mod[..., 0:1]
            gm = gm + t_mod[..., 1:2]

        out = af + torch.tanh(gs) * (s_hat - af) + gm * delta
        return out.to(dtype=anchor.dtype)


class CrossPassMixer(nn.Module):
    """Zero-init FP32 low-rank cross-pass message from previous core output ``m_prev``.

    When ``token_adaptive_gates=True`` (v2):
      - Bounds residual scaling via ``tanh(dk)`` so deep extrapolation ``T = 6..16`` stays non-explosive
      - Replaces linear ``mix_a -> mix_b`` with SwiGLU-gated message
      - Adds zero-init per-token gate modulation conditioned on ``[norm_x(x), norm(m_prev)]``
    """

    def __init__(
        self,
        hidden_size: int,
        rank: int = 128,
        max_extra_passes: int = 7,
        eps: float = 1e-6,
        token_adaptive_gates: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.token_adaptive_gates = bool(token_adaptive_gates)
        self.norm = RMSNormFP32(hidden_size, eps=eps)
        eff_rank = min(rank, hidden_size)
        self.mix_a = nn.Parameter(
            torch.randn(eff_rank, hidden_size, dtype=torch.float32) * (1.0 / math.sqrt(hidden_size))
        )
        self.mix_b = nn.Parameter(torch.randn(hidden_size, eff_rank, dtype=torch.float32) * 1e-3)
        self.gamma = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.delta_kappa = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))

        if self.token_adaptive_gates:
            self.norm_x = RMSNormFP32(hidden_size, eps=eps)
            self.mix_gate_a = nn.Parameter(
                torch.randn(eff_rank, hidden_size, dtype=torch.float32) * (1.0 / math.sqrt(hidden_size))
            )
            gate_rank = min(32, eff_rank)
            self.tok_gate_a = nn.Parameter(
                torch.randn(gate_rank, hidden_size * 2, dtype=torch.float32) * (1.0 / math.sqrt(hidden_size * 2))
            )
            self.tok_gate_b = nn.Parameter(torch.zeros(1, gate_rank, dtype=torch.float32))
        else:
            self.norm_x = None
            self.register_parameter("mix_gate_a", None)
            self.register_parameter("tok_gate_a", None)
            self.register_parameter("tok_gate_b", None)

        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.gamma_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
            self.gamma_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
            self.dkappa_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
            self.dkappa_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
        else:
            self.register_parameter("gamma_pass", None)
            self.register_parameter("gamma_rem", None)
            self.register_parameter("dkappa_pass", None)
            self.register_parameter("dkappa_rem", None)

    def forward(
        self,
        x: torch.Tensor,
        m_prev: torch.Tensor,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> torch.Tensor:
        u = self.norm(m_prev)
        xf = x.float()
        g = self.gamma
        dk = self.delta_kappa
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            assert self.gamma_pass is not None and self.gamma_rem is not None
            assert self.dkappa_pass is not None and self.dkappa_rem is not None
            cap = int(self.gamma_pass.shape[0]) - 1
            if max_slot is not None:
                cap = min(cap, max(0, int(max_slot)))
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            g = g + self.gamma_pass[pi] + self.gamma_rem[ri]
            dk = dk + self.dkappa_pass[pi] + self.dkappa_rem[ri]

        if self.token_adaptive_gates:
            assert self.norm_x is not None and self.mix_gate_a is not None
            assert self.tok_gate_a is not None and self.tok_gate_b is not None
            h_inner = F.silu(F.linear(u, self.mix_gate_a)) * F.linear(u, self.mix_a)
            delta = F.linear(h_inner, self.mix_b)
            nx = self.norm_x(xf)
            t_mod = F.linear(F.silu(F.linear(torch.cat([nx, u], dim=-1), self.tok_gate_a)), self.tok_gate_b)
            g = g + t_mod
            out = xf + torch.tanh(dk) * xf + g * delta
        else:
            delta = F.linear(F.linear(u, self.mix_a), self.mix_b)
            out = xf + dk * xf + g * delta
        return out.to(dtype=x.dtype)


class DepthAttnRes(nn.Module):
    """Depth-Wise Attention Residual (AttnRes / Block-Bank Query) over all prior loop passes.

    Instead of Markov depth-1 overwrite, pass ``p >= 1`` attends selectively over the full
    pass history bank ``[anchor, s_0, s_1, ..., s_{p-1}]`` (``M = p + 1 <= 8`` vectors per
    token, negligible FLOPs) with a zero-init per-channel pass/rem gate preserving bit-exact
    Step-0 identity across every ``T``.
    """

    def __init__(
        self,
        hidden_size: int,
        rank: int = 32,
        max_extra_passes: int = 7,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        eff_r = min(max(4, int(rank)), hidden_size)
        self.rank = eff_r
        self.scale = 1.0 / math.sqrt(float(eff_r))

        self.norm_q = RMSNormFP32(hidden_size, eps=eps)
        self.norm_bank = RMSNormFP32(hidden_size, eps=eps)
        inv_s = 1.0 / math.sqrt(float(hidden_size))
        self.q_proj = nn.Parameter(torch.randn(eff_r, hidden_size, dtype=torch.float32) * inv_s)
        self.k_proj = nn.Parameter(torch.randn(eff_r, hidden_size, dtype=torch.float32) * inv_s)
        self.v_proj = nn.Parameter(torch.randn(eff_r, hidden_size, dtype=torch.float32) * inv_s)
        # Small non-zero out_proj init so zero-init g_depth gets immediate Step-0 gradient
        self.out_proj = nn.Parameter(torch.randn(hidden_size, eff_r, dtype=torch.float32) * 1e-3)

        self.g_base = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.q_pass = nn.Parameter(torch.zeros(max_extra_passes, eff_r, dtype=torch.float32))
            self.g_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
            self.g_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
        else:
            self.register_parameter("q_pass", None)
            self.register_parameter("g_pass", None)
            self.register_parameter("g_rem", None)

    def forward(
        self,
        x: torch.Tensor,
        history: List[torch.Tensor],
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> torch.Tensor:
        if not history:
            return x
        xf = x.float()
        # Bank shape: [B, S, M, D] where M = len(history) <= 8
        bank = torch.stack([h.float() for h in history], dim=-2)
        bank_n = self.norm_bank(bank)
        q = F.linear(self.norm_q(xf), self.q_proj)

        g = self.g_base
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            assert self.q_pass is not None and self.g_pass is not None and self.g_rem is not None
            cap = int(self.g_pass.shape[0]) - 1
            if max_slot is not None:
                cap = min(cap, max(0, int(max_slot)))
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            q = q + self.q_pass[pi]
            g = g + self.g_pass[pi] + self.g_rem[ri]

        k = F.linear(bank_n, self.k_proj)  # [B, S, M, r]
        v = F.linear(bank_n, self.v_proj)  # [B, S, M, r]
        scores = torch.sum(q.unsqueeze(-2) * k, dim=-1) * self.scale  # [B, S, M]
        attn = F.softmax(scores, dim=-1)
        ctx = torch.sum(attn.unsqueeze(-1) * v, dim=-2)  # [B, S, r]
        delta = F.linear(ctx, self.out_proj)
        out = xf + torch.tanh(g) * delta
        return out.to(dtype=x.dtype)


def sinkhorn_knopp(logits: torch.Tensor, n_iters: int = 20) -> torch.Tensor:
    """Differentiable log-domain Sinkhorn-Knopp projection onto the Birkhoff Polytope.

    Maps any square ``[..., K, K]`` real matrix to a strictly positive doubly-stochastic
    matrix (all row sums == 1, all column sums == 1, spectral norm <= 1.0).
    """
    log_m = logits.float()
    for _ in range(max(1, int(n_iters))):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


class ManifoldHyperMixer(nn.Module):
    """Manifold-Constrained Multi-Stream Hyper-Connection (mHC / Birkhoff Polytope).

    Maintains ``K >= 2`` persistent latent streams across loop passes (Stream 0 = primary
    residual highway, Streams 1..K-1 = private thinking scratchpads), mixed via Sinkhorn-Knopp
    doubly-stochastic matrices ``H_res`` (spectral norm <= 1) and convex ``H_pre`` weights.

    Zero-init ``g_pre`` and ``g_post`` preserve exact bit-for-bit Step-0 identity across all
    ``T`` while ensuring non-expansive activation/gradient bounds at deep ``T = 8..16``.
    """

    def __init__(
        self,
        hidden_size: int,
        num_streams: int = 2,
        max_extra_passes: int = 7,
        sinkhorn_iters: int = 20,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_streams = max(2, int(num_streams))
        self.sinkhorn_iters = max(2, int(sinkhorn_iters))
        K = self.num_streams

        self.norm_in = RMSNormFP32(hidden_size, eps=eps)
        self.norm_out = RMSNormFP32(hidden_size, eps=eps)

        # Diagonal-dominant logit init -> near-identity doubly-stochastic start (yet non-trivial off-diag)
        eye_logits = torch.eye(K, dtype=torch.float32) * 2.0
        self.res_logits_base = nn.Parameter(eye_logits)
        self.pre_logits_base = nn.Parameter(torch.zeros(K, dtype=torch.float32))
        self.g_pre_base = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.g_post_base = nn.Parameter(torch.zeros(K, hidden_size, dtype=torch.float32))

        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.res_logits_pass = nn.Parameter(torch.zeros(max_extra_passes, K, K, dtype=torch.float32))
            self.res_logits_rem = nn.Parameter(torch.zeros(max_extra_passes, K, K, dtype=torch.float32))
            self.pre_logits_pass = nn.Parameter(torch.zeros(max_extra_passes, K, dtype=torch.float32))
            self.pre_logits_rem = nn.Parameter(torch.zeros(max_extra_passes, K, dtype=torch.float32))
            self.g_pre_pass = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
            self.g_pre_rem = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
            self.g_post_pass = nn.Parameter(torch.zeros(max_extra_passes, K, hidden_size, dtype=torch.float32))
            self.g_post_rem = nn.Parameter(torch.zeros(max_extra_passes, K, hidden_size, dtype=torch.float32))
        else:
            for nm in (
                "res_logits_pass", "res_logits_rem", "pre_logits_pass", "pre_logits_rem",
                "g_pre_pass", "g_pre_rem", "g_post_pass", "g_post_rem",
            ):
                self.register_parameter(nm, None)

    def _slots(
        self, p_idx: Optional[int], rem_idx: Optional[int], max_slot: Optional[int]
    ) -> Tuple[Optional[int], Optional[int]]:
        if not self.has_pass_gates or p_idx is None or rem_idx is None:
            return None, None
        assert self.g_pre_pass is not None
        cap = int(self.g_pre_pass.shape[0]) - 1
        if max_slot is not None:
            cap = min(cap, max(0, int(max_slot)))
        return max(0, min(int(p_idx), cap)), max(0, min(int(rem_idx), cap))

    def get_doubly_stochastic_matrix(
        self,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> torch.Tensor:
        logits = self.res_logits_base
        pi, ri = self._slots(p_idx, rem_idx, max_slot)
        if pi is not None and ri is not None:
            assert self.res_logits_pass is not None and self.res_logits_rem is not None
            logits = logits + self.res_logits_pass[pi] + self.res_logits_rem[ri]
        return sinkhorn_knopp(logits, n_iters=self.sinkhorn_iters)

    def init_streams(self, anchor: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        """Initialize ``[B, S, K, D]`` stream state: Stream 0 = ``s0``, Streams 1..K-1 = ``anchor``."""
        parts = [s0] + [anchor for _ in range(self.num_streams - 1)]
        return torch.stack(parts, dim=-2)

    def mix_in(
        self,
        x_entry: torch.Tensor,
        streams: torch.Tensor,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        H_res = self.get_doubly_stochastic_matrix(p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot)
        sf = streams.float()
        streams_mixed = torch.einsum("ij,...jd->...id", H_res, sf)

        w_logits = self.pre_logits_base
        g_pre = self.g_pre_base
        pi, ri = self._slots(p_idx, rem_idx, max_slot)
        if pi is not None and ri is not None:
            assert self.pre_logits_pass is not None and self.pre_logits_rem is not None
            assert self.g_pre_pass is not None and self.g_pre_rem is not None
            w_logits = w_logits + self.pre_logits_pass[pi] + self.pre_logits_rem[ri]
            g_pre = g_pre + self.g_pre_pass[pi] + self.g_pre_rem[ri]

        w_pre = F.softmax(w_logits, dim=-1)
        s_agg = torch.einsum("k,...kd->...d", w_pre, streams_mixed)
        xf = x_entry.float()
        s_agg_m = rms_match(self.norm_in(s_agg), xf)
        h_in = xf + torch.tanh(g_pre) * (s_agg_m - xf)
        return h_in.to(dtype=x_entry.dtype), streams_mixed.to(dtype=x_entry.dtype)

    def mix_out(
        self,
        y_core: torch.Tensor,
        streams_mixed: torch.Tensor,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_post = self.g_post_base
        pi, ri = self._slots(p_idx, rem_idx, max_slot)
        if pi is not None and ri is not None:
            assert self.g_post_pass is not None and self.g_post_rem is not None
            g_post = g_post + self.g_post_pass[pi] + self.g_post_rem[ri]

        yf = y_core.float()
        smf = streams_mixed.float()
        s0_m = rms_match(self.norm_out(smf[..., 0, :]), yf)
        y_out = yf + torch.tanh(g_post[0]) * (s0_m - yf)

        next_list = [y_out]
        for k in range(1, self.num_streams):
            sk = smf[..., k, :]
            next_list.append(sk + torch.tanh(g_post[k]) * (yf - sk))
        streams_next = torch.stack(next_list, dim=-2)
        return y_out.to(dtype=y_core.dtype), streams_next.to(dtype=y_core.dtype)


class ResidualTapBridge(nn.Module):
    """Zero-init low-rank bridge keeping DFlash2 hidden taps aligned with stock T=1."""

    def __init__(self, hidden_size: int, rank: int = 64, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNormFP32(hidden_size, eps=eps)
        r = min(rank, hidden_size)
        self.proj_a = nn.Parameter(
            torch.randn(r, hidden_size, dtype=torch.float32) * (1.0 / math.sqrt(hidden_size))
        )
        self.proj_b = nn.Parameter(torch.zeros(hidden_size, r, dtype=torch.float32))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = self.norm(h)
        delta = F.linear(F.linear(u, self.proj_a), self.proj_b)
        return h + delta.to(dtype=h.dtype)


def compute_router_jaccard(idx_a: torch.Tensor, idx_b: torch.Tensor) -> torch.Tensor:
    """Compute per-token Top-K expert set Jaccard overlap ``|A ∩ B| / |A ∪ B|`` in ``[0, 1]``.

    ``idx_a``, ``idx_b`` have shape ``[N, K]`` (integer expert indices).
    Returns tensor of shape ``[N]`` in FP32.
    """
    # Broadcast pairwise equality [N, K, 1] == [N, 1, K] -> [N, K, K]
    matches = (idx_a.unsqueeze(-1) == idx_b.unsqueeze(-2)).any(dim=-1)  # [N, K]
    inter = matches.float().sum(dim=-1)
    k = float(idx_a.shape[-1])
    union = (2.0 * k - inter).clamp_min(1.0)
    return inter / union


class HaltingHead(nn.Module):
    """Decoupled post-hoc Router-Entropy + Trajectory-Velocity Halting Head (Priority 5).

    Trained strictly post-hoc with BOTH frozen base model AND frozen looped adapter
    (zero readout entanglement; see *Adaptive Depth in Looped Transformers*, 2026 and
    *Learning When to Invoke the Head*, 2026).

    Predicts per-token probability ``p_halt in (0, 1)`` that exiting at pass ``p``
    already matches the final ``T_max`` prediction — WITHOUT ever invoking the
    expensive 128k-vocab ``lm_head``!

    Inputs:
      - ``h_cur``  ``[B, S, D]``: core output at pass ``p``
      - ``h_prev`` ``[B, S, D]``: anchor (at ``p = 0``) or core output at ``p - 1``
      - ``router_entropy`` ``[B, S]``: mean normalized MoE router entropy across core layers
      - ``router_jaccard`` ``[B, S]``: mean pass-to-pass top-K expert stability (0 at ``p = 0``)
      - ``pass_frac`` (float in ``[0, 1]``): normalized current pass index ``p / max(1, T_max - 1)``
    """

    def __init__(
        self,
        hidden_size: int,
        proj_rank: int = 64,
        mlp_dim: int = 128,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.proj_rank = min(int(proj_rank), self.hidden_size)
        self.mlp_dim = int(mlp_dim)
        self.eps = float(eps)

        self.norm_h = RMSNormFP32(self.hidden_size, eps=eps)
        self.norm_d = RMSNormFP32(self.hidden_size, eps=eps)
        self.proj_h = nn.Linear(self.hidden_size, self.proj_rank, bias=False)
        self.proj_d = nn.Linear(self.hidden_size, self.proj_rank, bias=False)
        # 2 * proj_rank + 4 scalar kinematics [rel_vel, router_entropy, router_jaccard, pass_frac]
        self.fc1 = nn.Linear(self.proj_rank * 2 + 4, self.mlp_dim)
        self.fc2 = nn.Linear(self.mlp_dim, 1)

    def forward(
        self,
        h_cur: torch.Tensor,
        h_prev: torch.Tensor,
        router_entropy: Optional[torch.Tensor] = None,
        router_jaccard: Optional[torch.Tensor] = None,
        pass_frac: float = 0.0,
    ) -> torch.Tensor:
        """Return halting logits of shape ``[B, S]`` in FP32."""
        hf = h_cur.float()
        pf = h_prev.float()
        diff = hf - pf
        rel_vel = torch.linalg.norm(diff, dim=-1, keepdim=True) / (
            torch.linalg.norm(hf, dim=-1, keepdim=True) + self.eps
        )
        bsz, seq_len, _ = hf.shape
        if router_entropy is None:
            ent = torch.zeros((bsz, seq_len, 1), dtype=torch.float32, device=hf.device)
        else:
            ent = router_entropy.float().reshape(bsz, seq_len, 1)
        if router_jaccard is None:
            jacc = torch.zeros((bsz, seq_len, 1), dtype=torch.float32, device=hf.device)
        else:
            jacc = router_jaccard.float().reshape(bsz, seq_len, 1)
        pfrac = torch.full((bsz, seq_len, 1), float(pass_frac), dtype=torch.float32, device=hf.device)

        zh = self.proj_h(self.norm_h(hf))
        zd = self.proj_d(self.norm_d(diff))
        feat = torch.cat([zh, zd, rel_vel, ent, jacc, pfrac], dim=-1)
        logits = self.fc2(F.silu(self.fc1(feat))).squeeze(-1)
        return logits

    def save_checkpoint(self, path) -> None:
        import json
        from pathlib import Path
        from safetensors.torch import save_file as save_st

        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in self.state_dict().items()}
        save_st(tensors, str(out_p))
        meta = {
            "type": "halting_head",
            "hidden_size": self.hidden_size,
            "proj_rank": self.proj_rank,
            "mlp_dim": self.mlp_dim,
            "eps": self.eps,
        }
        out_p.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, path, device: Optional[torch.device] = None) -> "HaltingHead":
        import json
        from pathlib import Path
        from safetensors.torch import load_file as load_st

        in_p = Path(path)
        meta = json.loads(in_p.with_suffix(".json").read_text(encoding="utf-8"))
        head = cls(
            hidden_size=int(meta["hidden_size"]),
            proj_rank=int(meta["proj_rank"]),
            mlp_dim=int(meta["mlp_dim"]),
            eps=float(meta.get("eps", 1e-6)),
        )
        tensors = load_st(str(in_p), device="cpu")
        head.load_state_dict(tensors, strict=True)
        if device is not None:
            head = head.to(device=device)
        return head


def apply_loop_cd_hidden(
    m_final: torch.Tensor,
    m_ref: torch.Tensor,
    omega: float,
    rms_match_enabled: bool = True,
    thinking_mask: Optional[torch.Tensor] = None,
    adaptive: bool = False,
    vel_scale: float = 0.15,
    max_mult: float = 1.5,
) -> torch.Tensor:
    """Inference-time LoopCD-Hidden latent extrapolation (0 extra FLOPs).

    Static mode (v1):
        h_cd = rms_match(m_final + omega * (m_final - m_ref), m_final)

    Adaptive mode (v2, ``adaptive=True``):
        Scales ``omega`` per token by normalized hidden-state velocity
        ``vel = ||m_final - m_ref|| / (||m_final|| + eps)``:
        ``mult = clamp(2 * vel / (vel + vel_scale), 0, max_mult)``
        so settled boilerplate tokens smoothly decay to 0 extrapolation while
        active reasoning tokens keep full/boosted latent contrast.
    """
    if omega == 0.0:
        return m_final
    mf = m_final.float()
    mr = m_ref.float()
    diff = mf - mr
    if adaptive:
        vel = torch.linalg.norm(diff, dim=-1, keepdim=True) / (torch.linalg.norm(mf, dim=-1, keepdim=True) + 1e-6)
        mult = torch.clamp((2.0 * vel) / (vel + float(vel_scale) + 1e-6), min=0.0, max=float(max_mult))
        h_raw = mf + (float(omega) * mult) * diff
    else:
        h_raw = mf + float(omega) * diff
    h_cd = rms_match(h_raw, mf) if rms_match_enabled else h_raw
    h_cd = h_cd.to(dtype=m_final.dtype)
    if thinking_mask is not None:
        mask = thinking_mask.to(device=m_final.device, dtype=torch.bool)
        while mask.dim() < m_final.dim():
            mask = mask.unsqueeze(-1)
        return torch.where(mask, h_cd, m_final)
    return h_cd


def compute_thinking_token_mask(
    input_ids: torch.Tensor,
    think_start_id: int = 128014,
    think_end_id: int = 128015,
) -> torch.Tensor:
    """Compute boolean mask [B, S] True strictly inside ``<think>...</think>`` spans."""
    bsz, seq_len = input_ids.shape
    mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=input_ids.device)
    ids_cpu = input_ids.detach().cpu().tolist()
    for b in range(bsz):
        inside = False
        for t, tok in enumerate(ids_cpu[b]):
            if tok == think_start_id:
                inside = True
                mask[b, t] = True
            elif tok == think_end_id:
                mask[b, t] = False
                inside = False
            else:
                mask[b, t] = inside
    return mask


class CoreStep(nn.Module):
    """Wraps one frozen core decoder layer + its CrossPassMixer + bound LoRAs.

    Re-binds ``(p_idx, rem_idx)`` inside ``forward`` so ``torch.utils.checkpoint``
    backward recomputation always restores the exact pass context.
    """

    def __init__(
        self,
        layer: nn.Module,
        mixer: CrossPassMixer,
        loras: List[nn.Module],
    ) -> None:
        super().__init__()
        # Store frozen base layer outside submodule parameters dict via object.__setattr__
        # so ``CoreStep.parameters()`` exposes ONLY trainable adapter params, while the base
        # model remains the single authoritative owner of frozen weights.
        object.__setattr__(self, "_base_layer", layer)
        self.mixer = mixer
        object.__setattr__(self, "_loras", list(loras))
        routers = [m for m in loras if isinstance(m, LoopedRouterWrapper)]
        object.__setattr__(self, "_router", routers[0] if routers else None)

    @property
    def base_layer(self) -> nn.Module:
        return object.__getattribute__(self, "_base_layer")

    @property
    def loras(self) -> List[nn.Module]:
        return object.__getattribute__(self, "_loras")

    @property
    def router(self) -> Optional[LoopedRouterWrapper]:
        return object.__getattribute__(self, "_router")

    def bind_pass_context(
        self,
        p_idx: Optional[int],
        rem_idx: Optional[int],
        max_slot: Optional[int] = None,
    ) -> None:
        for lora in self.loras:
            lora.set_active(True)
            lora.set_pass_context(p_idx, rem_idx, max_slot=max_slot)

    def forward(
        self,
        x: torch.Tensor,
        m_prev: torch.Tensor,
        p_idx: int,
        rem_idx: int,
        max_slot: Optional[int],
        attention_mask: Optional[torch.Tensor],
        padding_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.LongTensor],
        past_key_values,
        cache_position: Optional[torch.LongTensor],
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        return_router_probs: bool = False,
    ):
        self.bind_pass_context(p_idx, rem_idx, max_slot=max_slot)
        mixed = self.mixer(x, m_prev, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot)
        r = self.router
        if return_router_probs and r is not None:
            prev_cap = r._capture_stats
            prev_grad = r._capture_probs_grad
            r._capture_stats = True
            r._capture_probs_grad = True
            r_probs: Optional[torch.Tensor] = None
            try:
                out = self.base_layer(
                    mixed,
                    attention_mask=attention_mask,
                    padding_mask=padding_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
                r_probs = r._last_router_probs
            finally:
                r._capture_stats = prev_cap
                r._capture_probs_grad = prev_grad
                # Never leave a live autograd router-prob tensor pinned on the router module!
                r._last_router_probs = r_probs.detach() if (prev_cap and r_probs is not None) else None
            y = out[0] if isinstance(out, tuple) else out
            return y, r_probs

        out = self.base_layer(
            mixed,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        y = out[0] if isinstance(out, tuple) else out
        if return_router_probs:
            return y, None
        return y
