"""v2 recurrent-depth ops. Mathematics matches looped_gigachat4.modules."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def rms_match(u: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    uf = u.float()
    rf = ref.float()
    u_rms = torch.sqrt(uf.pow(2).mean(dim=-1, keepdim=True) + eps)
    r_rms = torch.sqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return uf * (r_rms / u_rms)


def rmsnorm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * inv_rms * weight.float()


def clamp_slot(idx: int, n_slots: int, max_slot: Optional[int] = None) -> int:
    cap = int(n_slots) - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def apply_loop_cd_hidden(
    m_final: torch.Tensor,
    m_ref: torch.Tensor,
    omega: float,
    rms_match_enabled: bool = True,
    thinking_mask: Optional[torch.Tensor] = None,
    adaptive: bool = False,
    vel_scale: float = 0.15,
    max_mult: float = 1.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    if omega == 0.0:
        return m_final
    mf = m_final.float()
    mr = m_ref.float()
    diff = mf - mr
    if adaptive:
        vel = torch.linalg.norm(diff, dim=-1, keepdim=True) / (
            torch.linalg.norm(mf, dim=-1, keepdim=True) + eps
        )
        mult = torch.clamp((2.0 * vel) / (vel + float(vel_scale) + eps), min=0.0, max=float(max_mult))
        h_raw = mf + (float(omega) * mult) * diff
    else:
        h_raw = mf + float(omega) * diff
    h_cd = rms_match(h_raw, mf, eps=eps) if rms_match_enabled else h_raw
    h_cd = h_cd.to(dtype=m_final.dtype)
    if thinking_mask is not None:
        mask = thinking_mask.to(device=m_final.device, dtype=torch.bool)
        while mask.dim() < m_final.dim():
            mask = mask.unsqueeze(-1)
        return torch.where(mask, h_cd, m_final)
    return h_cd


def workspace_entry_forward(
    tensors: Dict[str, torch.Tensor],
    anchor: torch.Tensor,
    s_prev: torch.Tensor,
    p_idx: int,
    rem_idx: int,
    max_slot: Optional[int],
    *,
    token_adaptive: bool,
    eps: float = 1e-6,
) -> torch.Tensor:
    af = anchor.float()
    ns = rmsnorm_fp32(s_prev, tensors["workspace_entry.norm_s.weight"], eps)
    na = rmsnorm_fp32(anchor, tensors["workspace_entry.norm_a.weight"], eps)
    s_hat = rms_match(ns, af, eps=eps)
    cat = torch.cat([ns, na], dim=-1)
    if token_adaptive:
        h_inner = F.silu(F.linear(cat, tensors["workspace_entry.entry_gate_a"])) * F.linear(
            cat, tensors["workspace_entry.entry_a"]
        )
        delta = F.linear(h_inner, tensors["workspace_entry.entry_b"])
    else:
        delta = F.linear(F.linear(cat, tensors["workspace_entry.entry_a"]), tensors["workspace_entry.entry_b"])
    gs = tensors["workspace_entry.g_state_base"]
    gm = tensors["workspace_entry.g_mix_base"]
    if "workspace_entry.g_state_pass" in tensors:
        cap = int(tensors["workspace_entry.g_state_pass"].shape[0])
        pi = clamp_slot(p_idx, cap, max_slot)
        ri = clamp_slot(rem_idx, cap, max_slot)
        gs = gs + tensors["workspace_entry.g_state_pass"][pi] + tensors["workspace_entry.g_state_rem"][ri]
        gm = gm + tensors["workspace_entry.g_mix_pass"][pi] + tensors["workspace_entry.g_mix_rem"][ri]
    if token_adaptive:
        t_mod = F.linear(
            F.silu(F.linear(cat, tensors["workspace_entry.tok_gate_a"])),
            tensors["workspace_entry.tok_gate_b"],
        )
        gs = gs + t_mod[..., 0:1]
        gm = gm + t_mod[..., 1:2]
    out = af + torch.tanh(gs) * (s_hat - af) + gm * delta
    return out.to(dtype=anchor.dtype)


def cross_pass_mixer_forward(
    tensors: Dict[str, torch.Tensor],
    prefix: str,
    x: torch.Tensor,
    m_prev: torch.Tensor,
    p_idx: int,
    rem_idx: int,
    max_slot: Optional[int],
    *,
    token_adaptive: bool,
    eps: float = 1e-6,
) -> torch.Tensor:
    u = rmsnorm_fp32(m_prev, tensors[f"{prefix}.norm.weight"], eps)
    xf = x.float()
    g = tensors[f"{prefix}.gamma"]
    dk = tensors[f"{prefix}.delta_kappa"]
    if f"{prefix}.gamma_pass" in tensors:
        cap = int(tensors[f"{prefix}.gamma_pass"].shape[0])
        pi = clamp_slot(p_idx, cap, max_slot)
        ri = clamp_slot(rem_idx, cap, max_slot)
        g = g + tensors[f"{prefix}.gamma_pass"][pi] + tensors[f"{prefix}.gamma_rem"][ri]
        dk = dk + tensors[f"{prefix}.dkappa_pass"][pi] + tensors[f"{prefix}.dkappa_rem"][ri]
    if token_adaptive:
        h_inner = F.silu(F.linear(u, tensors[f"{prefix}.mix_gate_a"])) * F.linear(u, tensors[f"{prefix}.mix_a"])
        delta = F.linear(h_inner, tensors[f"{prefix}.mix_b"])
        nx = rmsnorm_fp32(xf, tensors[f"{prefix}.norm_x.weight"], eps)
        t_mod = F.linear(
            F.silu(F.linear(torch.cat([nx, u], dim=-1), tensors[f"{prefix}.tok_gate_a"])),
            tensors[f"{prefix}.tok_gate_b"],
        )
        g = g + t_mod
        out = xf + torch.tanh(dk) * xf + g * delta
    else:
        delta = F.linear(F.linear(u, tensors[f"{prefix}.mix_a"]), tensors[f"{prefix}.mix_b"])
        out = xf + dk * xf + g * delta
    return out.to(dtype=x.dtype)


def depth_attn_forward(
    tensors: Dict[str, torch.Tensor],
    x: torch.Tensor,
    history: Sequence[torch.Tensor],
    p_idx: int,
    rem_idx: int,
    max_slot: Optional[int],
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    if not history:
        return x
    xf = x.float()
    bank = torch.stack([h.float() for h in history], dim=-2)
    bank_n = rmsnorm_fp32(bank, tensors["depth_attn.norm_bank.weight"], eps)
    q = F.linear(rmsnorm_fp32(xf, tensors["depth_attn.norm_q.weight"], eps), tensors["depth_attn.q_proj"])
    g = tensors["depth_attn.g_base"]
    if "depth_attn.g_pass" in tensors:
        cap = int(tensors["depth_attn.g_pass"].shape[0])
        pi = clamp_slot(p_idx, cap, max_slot)
        ri = clamp_slot(rem_idx, cap, max_slot)
        q = q + tensors["depth_attn.q_pass"][pi]
        g = g + tensors["depth_attn.g_pass"][pi] + tensors["depth_attn.g_rem"][ri]
    k = F.linear(bank_n, tensors["depth_attn.k_proj"])
    v = F.linear(bank_n, tensors["depth_attn.v_proj"])
    rank = int(tensors["depth_attn.q_proj"].shape[0])
    scale = 1.0 / math.sqrt(float(rank))
    scores = torch.sum(q.unsqueeze(-2) * k, dim=-1) * scale
    attn = F.softmax(scores, dim=-1)
    ctx = torch.sum(attn.unsqueeze(-1) * v, dim=-2)
    delta = F.linear(ctx, tensors["depth_attn.out_proj"])
    out = xf + torch.tanh(g) * delta
    return out.to(dtype=x.dtype)


def sinkhorn_knopp(logits: torch.Tensor, n_iters: int = 20) -> torch.Tensor:
    log_m = logits.float()
    for _ in range(max(1, int(n_iters))):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


def mhc_init_streams(anchor: torch.Tensor, s0: torch.Tensor, num_streams: int) -> torch.Tensor:
    parts = [s0] + [anchor for _ in range(max(2, int(num_streams)) - 1)]
    return torch.stack(parts, dim=-2)


def mhc_mix_in(
    tensors: Dict[str, torch.Tensor],
    x_entry: torch.Tensor,
    streams: torch.Tensor,
    p_idx: int,
    rem_idx: int,
    max_slot: Optional[int],
    *,
    sinkhorn_iters: int,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits = tensors["mhc_mixer.res_logits_base"]
    g_pre = tensors["mhc_mixer.g_pre_base"]
    w_logits = tensors["mhc_mixer.pre_logits_base"]
    if "mhc_mixer.res_logits_pass" in tensors:
        cap = int(tensors["mhc_mixer.g_pre_pass"].shape[0])
        pi = clamp_slot(p_idx, cap, max_slot)
        ri = clamp_slot(rem_idx, cap, max_slot)
        logits = logits + tensors["mhc_mixer.res_logits_pass"][pi] + tensors["mhc_mixer.res_logits_rem"][ri]
        g_pre = g_pre + tensors["mhc_mixer.g_pre_pass"][pi] + tensors["mhc_mixer.g_pre_rem"][ri]
        w_logits = w_logits + tensors["mhc_mixer.pre_logits_pass"][pi] + tensors["mhc_mixer.pre_logits_rem"][ri]
    h_res = sinkhorn_knopp(logits, n_iters=sinkhorn_iters)
    sf = streams.float()
    streams_mixed = torch.einsum("ij,...jd->...id", h_res, sf)
    w_pre = F.softmax(w_logits, dim=-1)
    s_agg = torch.einsum("k,...kd->...d", w_pre, streams_mixed)
    xf = x_entry.float()
    s_agg_m = rms_match(rmsnorm_fp32(s_agg, tensors["mhc_mixer.norm_in.weight"], eps), xf, eps=eps)
    h_in = xf + torch.tanh(g_pre) * (s_agg_m - xf)
    return h_in.to(dtype=x_entry.dtype), streams_mixed.to(dtype=x_entry.dtype)


def mhc_mix_out(
    tensors: Dict[str, torch.Tensor],
    y_core: torch.Tensor,
    streams_mixed: torch.Tensor,
    p_idx: int,
    rem_idx: int,
    max_slot: Optional[int],
    *,
    num_streams: int,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    g_post = tensors["mhc_mixer.g_post_base"]
    if "mhc_mixer.g_post_pass" in tensors:
        cap = int(tensors["mhc_mixer.g_post_pass"].shape[0])
        pi = clamp_slot(p_idx, cap, max_slot)
        ri = clamp_slot(rem_idx, cap, max_slot)
        g_post = g_post + tensors["mhc_mixer.g_post_pass"][pi] + tensors["mhc_mixer.g_post_rem"][ri]
    yf = y_core.float()
    smf = streams_mixed.float()
    s0_m = rms_match(rmsnorm_fp32(smf[..., 0, :], tensors["mhc_mixer.norm_out.weight"], eps), yf, eps=eps)
    y_out = yf + torch.tanh(g_post[0]) * (s0_m - yf)
    next_list = [y_out]
    for k in range(1, int(num_streams)):
        sk = smf[..., k, :]
        next_list.append(sk + torch.tanh(g_post[k]) * (yf - sk))
    streams_next = torch.stack(next_list, dim=-2)
    return y_out.to(dtype=y_core.dtype), streams_next.to(dtype=y_core.dtype)


class AdapterTensorBank(nn.Module):
    """Holds adapter tensors as non-persistent-optional buffers for a CUDA-graph forward."""

    def __init__(self, tensors: Dict[str, torch.Tensor]) -> None:
        super().__init__()
        self._names: List[str] = []
        for key, value in tensors.items():
            buf_name = key.replace(".", "__")
            self.register_buffer(buf_name, value, persistent=True)
            self._names.append(key)

    def as_dict(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for key in self._names:
            out[key] = getattr(self, key.replace(".", "__"))
        return out
