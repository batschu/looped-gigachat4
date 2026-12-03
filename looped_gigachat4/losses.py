"""Memory-frugal training losses and schedules for LoopedGigaChat4.

Implements the exact loss recipe from ``jasontitus/loopedqwen`` &
``alesha-pro/Looped-Qwen3.8-Flash-Next``, adapted to GigaChat4's
``final_logit_softcapping = 30.0`` and ``</think>`` token ID (``128015``):
  - Chunked checkpointed LM cross-entropy (avoids [B, S, 128256] FP32 peaks)
  - Chunked top-K sparse KL distillation with residual tail-mass accounting
  - One-sided ``</think>`` stopping-token KL guard (``lam_stop``)
  - DFlash2 hidden-tap alignment loss (cosine + relative norm or MSE)
  - Clipped GSPO surrogate loss for Stage 2 RLVR
  - Quadratic deep-supervision pass weights, depth sampling, cosine LR schedule
"""

from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt


def apply_logit_softcapping(logits: torch.Tensor, cap: Optional[float]) -> torch.Tensor:
    """Apply GigaChat4's exact FP32 tanh logit softcapping (default cap = 30.0)."""
    if cap is None or float(cap) <= 0.0:
        return logits
    c = float(cap)
    orig_dtype = logits.dtype
    out = torch.tanh(logits.float() / c) * c
    return out.to(dtype=orig_dtype)


def pass_weights(T: int, final_only: bool = False) -> List[float]:
    """Pass 0 is frozen; supervise final pass only or quadratic multi-pass deep supervision."""
    if T <= 1:
        return [1.0]
    if final_only:
        return [0.0] * (T - 1) + [1.0]
    raw = [float(p * p) for p in range(1, T)]
    s = sum(raw)
    return [0.0] + [r / s for r in raw]


def sample_depth(rng: random.Random, max_train_passes: int = 4, t2_prob: float = 0.45) -> int:
    """Sample recurrent pass count T in {2, ..., max_train_passes}."""
    if max_train_passes <= 2:
        return 2
    p2 = max(0.20, min(0.90, float(t2_prob)))
    r = rng.random()
    if r < p2:
        return 2
    rem_choices = list(range(3, max_train_passes + 1))
    return rng.choice(rem_choices)


def lr_at(step: int, steps: int, warmup_frac: float = 0.05, min_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay down to ``min_ratio``."""
    w = max(1, int(steps * warmup_frac))
    if step < w:
        return float(step + 1) / float(w)
    t = float(step - w) / float(max(1, steps - w))
    t = min(1.0, max(0.0, t))
    cosine = 0.5 * (1.0 + math.cos(math.pi * t))
    return min_ratio + (1.0 - min_ratio) * cosine


def chunked_lm_ce_loss(
    project_logits: Callable[[torch.Tensor], torch.Tensor],
    normed_h: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 128,
    ignore_index: int = -100,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Compute token-averaged cross-entropy in checkpointed chunks along sequence dim."""
    bsz, seq_len, _ = normed_h.shape
    if seq_len <= 0:
        return normed_h.new_zeros((), dtype=torch.float32)

    valid_mask = targets != ignore_index
    total_tokens = valid_mask.sum().clamp_min(1).float()
    total_nll = normed_h.new_zeros((), dtype=torch.float32)

    def _chunk_nll(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        lg = project_logits(h_c).float()
        return F.cross_entropy(
            lg.reshape(-1, lg.shape[-1]),
            t_c.reshape(-1),
            ignore_index=ignore_index,
            reduction="sum",
        )

    for start in range(0, seq_len, max(1, int(chunk_size))):
        end = min(seq_len, start + max(1, int(chunk_size)))
        h_c = normed_h[:, start:end, :]
        t_c = targets[:, start:end]
        if use_checkpoint and h_c.requires_grad:
            nll_c = grad_ckpt(_chunk_nll, h_c, t_c, use_reentrant=False)
        else:
            nll_c = _chunk_nll(h_c, t_c)
        total_nll = total_nll + nll_c

    return total_nll / total_tokens


@torch.no_grad()
def extract_topk_teacher_chunked(
    project_logits: Callable[[torch.Tensor], torch.Tensor],
    normed_h: torch.Tensor,
    k: int = 64,
    chunk_size: int = 64,
    stop_token_id: Optional[int] = None,
    targets: Optional[torch.Tensor] = None,
    return_token_ce: bool = False,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
    Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
]:
    """Extract top-K teacher logprobs (and optional ``</think>`` logprob & per-token CE) in chunks.

    Never materializes the full ``[B, W, V]`` FP32 tensor in VRAM.
    When ``return_token_ce=True`` and ``targets`` ``[B, W]`` is provided, also returns
    per-token teacher cross-entropy ``ref_token_ce [B, W]`` for Error-Gated KL weighting
    at zero extra projection cost.
    """
    bsz, seq_len, _ = normed_h.shape
    idx_parts: List[torch.Tensor] = []
    lp_parts: List[torch.Tensor] = []
    stop_parts: List[torch.Tensor] = []
    ce_parts: List[torch.Tensor] = []

    for start in range(0, seq_len, max(1, int(chunk_size))):
        end = min(seq_len, start + max(1, int(chunk_size)))
        lg = project_logits(normed_h[:, start:end, :]).float()
        vocab = lg.shape[-1]
        kk = min(int(k), vocab)
        lse = torch.logsumexp(lg, dim=-1, keepdim=True)
        logp = lg - lse
        if kk == vocab:
            top_lp = logp
            top_idx = torch.arange(vocab, device=lg.device, dtype=torch.long).view(1, 1, vocab).expand_as(lg)
        else:
            top_lp, top_idx = torch.topk(logp, k=kk, dim=-1, largest=True, sorted=False)
        idx_parts.append(top_idx.detach())
        lp_parts.append(top_lp.detach())
        if stop_token_id is not None and 0 <= int(stop_token_id) < vocab:
            stop_parts.append(logp[..., int(stop_token_id)].detach())
        if return_token_ce and targets is not None:
            t_c = targets[:, start:end]
            safe_t = t_c.clamp(min=0, max=vocab - 1)
            tok_nll = -torch.gather(logp, dim=-1, index=safe_t.unsqueeze(-1)).squeeze(-1)
            tok_nll = torch.where(t_c >= 0, tok_nll, torch.zeros_like(tok_nll))
            ce_parts.append(tok_nll.detach())

    ref_idx = torch.cat(idx_parts, dim=1)
    ref_top_lp = torch.cat(lp_parts, dim=1)
    ref_stop_lp = torch.cat(stop_parts, dim=1) if stop_parts else None
    if return_token_ce:
        ref_token_ce = torch.cat(ce_parts, dim=1) if ce_parts else None
        return ref_idx, ref_top_lp, ref_stop_lp, ref_token_ce
    return ref_idx, ref_top_lp, ref_stop_lp


def compute_error_gated_kl_weights(
    ref_token_ce: torch.Tensor,
    alpha: float = 1.0,
    min_weight: float = 0.05,
) -> torch.Tensor:
    """Compute per-token KL weights ``w(t) = clamp(exp(-alpha * CE_T1(t)), min_weight, 1.0)``.

    Keeps full KL anchoring on fluent/easy tokens where ``T = 1`` is confident & accurate,
    while freeing ``T >= 2`` to deviate and fix ``T = 1``'s errors on hard reasoning tokens.
    """
    if float(alpha) <= 0.0:
        return torch.ones_like(ref_token_ce, dtype=torch.float32)
    w = torch.exp(-float(alpha) * ref_token_ce.float().clamp(min=0.0))
    return torch.clamp(w, min=float(min_weight), max=1.0).detach()


def chunked_sparse_kl_loss(
    project_logits: Callable[[torch.Tensor], torch.Tensor],
    normed_h: torch.Tensor,
    ref_idx: torch.Tensor,
    ref_top_lp: torch.Tensor,
    chunk_size: int = 64,
    stop_token_id: Optional[int] = None,
    ref_stop_lp: Optional[torch.Tensor] = None,
    lam_stop: float = 0.0,
    token_weights: Optional[torch.Tensor] = None,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Memory-frugal KL(teacher_topK || student) + optional ``</think>`` stop-guard & error-gating.

    Matches ``loopedqwen`` Fix 1: penalizes only excess ``log p_student(</think>)``
    above ``log p_teacher(</think>)`` to prevent premature termination on long reasoning chains.
    When ``token_weights`` ``[B, W]`` is supplied (e.g. from ``compute_error_gated_kl_weights``),
    scales per-token KL terms while leaving the ``</think>`` stop-guard unweighted.
    """
    bsz, width, _ = normed_h.shape
    if width <= 0:
        return normed_h.new_zeros((), dtype=torch.float32)

    use_stop = stop_token_id is not None and ref_stop_lp is not None and float(lam_stop) > 0.0
    use_w = token_weights is not None
    lam_s = float(lam_stop)

    def _kl_terms(s_f32: torch.Tensor, idx_c: torch.Tensor, lp_c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s_lse = torch.logsumexp(s_f32, dim=-1, keepdim=True)
        s_top_lp = torch.gather(s_f32, dim=-1, index=idx_c) - s_lse
        p_top = torch.exp(lp_c)
        kl_top = torch.sum(p_top * (lp_c - s_top_lp), dim=-1)
        p_tail = torch.clamp(1.0 - torch.sum(p_top, dim=-1), min=1e-7)
        s_prob_sum = torch.clamp(torch.sum(torch.exp(s_top_lp), dim=-1), max=1.0 - 1e-7)
        q_tail = torch.clamp(1.0 - s_prob_sum, min=1e-7)
        kl_tail = p_tail * (torch.log(p_tail) - torch.log(q_tail))
        return kl_top + torch.clamp(kl_tail, min=0.0), s_lse

    def _slice_kl(h_c: torch.Tensor, idx_c: torch.Tensor, lp_c: torch.Tensor) -> torch.Tensor:
        s_f32 = project_logits(h_c).float()
        kl_tok, _ = _kl_terms(s_f32, idx_c, lp_c)
        return torch.sum(kl_tok)

    def _slice_kl_w(h_c: torch.Tensor, idx_c: torch.Tensor, lp_c: torch.Tensor, w_c: torch.Tensor) -> torch.Tensor:
        s_f32 = project_logits(h_c).float()
        kl_tok, _ = _kl_terms(s_f32, idx_c, lp_c)
        return torch.sum(kl_tok * w_c)

    def _slice_kl_with_stop(
        h_c: torch.Tensor,
        idx_c: torch.Tensor,
        lp_c: torch.Tensor,
        rstop_c: torch.Tensor,
    ) -> torch.Tensor:
        s_f32 = project_logits(h_c).float()
        kl_tok, s_lse = _kl_terms(s_f32, idx_c, lp_c)
        s_stop_lp = s_f32[..., int(stop_token_id)] - s_lse[..., 0]
        excess = torch.clamp(s_stop_lp - rstop_c, min=0.0)
        return torch.sum(kl_tok + lam_s * (excess * excess))

    def _slice_kl_with_stop_w(
        h_c: torch.Tensor,
        idx_c: torch.Tensor,
        lp_c: torch.Tensor,
        rstop_c: torch.Tensor,
        w_c: torch.Tensor,
    ) -> torch.Tensor:
        s_f32 = project_logits(h_c).float()
        kl_tok, s_lse = _kl_terms(s_f32, idx_c, lp_c)
        s_stop_lp = s_f32[..., int(stop_token_id)] - s_lse[..., 0]
        excess = torch.clamp(s_stop_lp - rstop_c, min=0.0)
        return torch.sum(kl_tok * w_c + lam_s * (excess * excess))

    total = normed_h.new_zeros((), dtype=torch.float32)
    step = max(1, int(chunk_size))
    for start in range(0, width, step):
        end = min(width, start + step)
        h_c = normed_h[:, start:end, :]
        idx_c = ref_idx[:, start:end, :].detach()
        lp_c = ref_top_lp[:, start:end, :].detach()
        w_c = token_weights[:, start:end].detach().float() if use_w else None
        if use_stop:
            assert ref_stop_lp is not None
            rs_c = ref_stop_lp[:, start:end].detach()
            if use_w:
                assert w_c is not None
                if use_checkpoint and h_c.requires_grad:
                    total = total + grad_ckpt(_slice_kl_with_stop_w, h_c, idx_c, lp_c, rs_c, w_c, use_reentrant=False)
                else:
                    total = total + _slice_kl_with_stop_w(h_c, idx_c, lp_c, rs_c, w_c)
            else:
                if use_checkpoint and h_c.requires_grad:
                    total = total + grad_ckpt(_slice_kl_with_stop, h_c, idx_c, lp_c, rs_c, use_reentrant=False)
                else:
                    total = total + _slice_kl_with_stop(h_c, idx_c, lp_c, rs_c)
        else:
            if use_w:
                assert w_c is not None
                if use_checkpoint and h_c.requires_grad:
                    total = total + grad_ckpt(_slice_kl_w, h_c, idx_c, lp_c, w_c, use_reentrant=False)
                else:
                    total = total + _slice_kl_w(h_c, idx_c, lp_c, w_c)
            else:
                if use_checkpoint and h_c.requires_grad:
                    total = total + grad_ckpt(_slice_kl, h_c, idx_c, lp_c, use_reentrant=False)
                else:
                    total = total + _slice_kl(h_c, idx_c, lp_c)

    return total / float(bsz * width)


def monotonic_pass_margin_loss(
    pass_ces: Sequence[torch.Tensor],
    ref_ce0: Optional[torch.Tensor] = None,
    margin: float = 0.02,
) -> torch.Tensor:
    """Explicitly penalize pass-to-pass CE regressions: ``mean(relu(CE_p - stopgrad(CE_{p-1}) + margin))``.

    If ``ref_ce0`` (stock ``T = 1`` teacher CE) is provided, also rewards Pass 1 for improving
    over ``T = 1`` so monotonic improvement works even when ``T = 2``.
    """
    chain: List[torch.Tensor] = []
    if ref_ce0 is not None:
        chain.append(ref_ce0.detach().float())
    chain.extend(c.float() for c in pass_ces)
    if len(chain) < 2:
        dev = chain[0].device if chain else torch.device("cpu")
        return torch.zeros((), dtype=torch.float32, device=dev)
    terms: List[torch.Tensor] = []
    m = float(margin)
    for prev, cur in zip(chain[:-1], chain[1:]):
        terms.append(F.relu(cur - prev.detach() + m))
    return sum(terms) / float(len(terms))


def router_pass_diversity_loss(
    pass0_probs: Sequence[torch.Tensor],
    extra_pass_probs: Sequence[Sequence[torch.Tensor]],
    target_cos: float = 0.85,
) -> torch.Tensor:
    """Encourage cross-pass MoE expert specialization without harming healthy routing.

    Penalizes excessive cosine similarity (above ``target_cos``) between Pass ``p >= 1``'s
    soft router probability vector ``p_p`` and detached Pass-0 ``p_0`` across core MoE layers.
    """
    terms: List[torch.Tensor] = []
    floor = float(target_cos)
    for p_layers in extra_pass_probs:
        for p0, pp in zip(pass0_probs, p_layers):
            if p0 is None or pp is None:
                continue
            p0_d = p0.detach().float()
            pp_f = pp.float()
            cos = F.cosine_similarity(pp_f, p0_d, dim=-1)
            terms.append(torch.mean(F.relu(cos - floor)))
    if not terms:
        for p0 in pass0_probs:
            if p0 is not None:
                return torch.zeros((), dtype=torch.float32, device=p0.device)
        return torch.zeros((), dtype=torch.float32)
    return sum(terms) / float(len(terms))


def dflash_tap_alignment_loss(
    cur_taps: Dict[int, torch.Tensor],
    ref_taps: Dict[int, torch.Tensor],
    tap_layers: Sequence[int],
    core_start: int,
    token_slice: Optional[slice] = None,
    mode: str = "cosine_norm",
) -> torch.Tensor:
    """Align bridged looped hidden taps on ``lid >= core_start`` back to stock ``T = 1``."""
    terms: List[torch.Tensor] = []
    for lid in tap_layers:
        if lid < core_start or lid not in cur_taps or lid not in ref_taps:
            continue
        gh = cur_taps[lid]
        rh = ref_taps[lid].detach()
        if token_slice is not None:
            gh = gh[:, token_slice, :]
            rh = rh[:, token_slice, :]
        gh = gh.float()
        rh = rh.float()
        if mode == "mse":
            diff = gh - rh
            terms.append(torch.mean(diff * diff))
        else:
            gn = torch.linalg.norm(gh, dim=-1) + 1e-6
            rn = torch.linalg.norm(rh, dim=-1) + 1e-6
            cos_dist = 1.0 - torch.sum(gh * rh, dim=-1) / (gn * rn)
            rel_norm = torch.abs(gn - rn) / rn
            terms.append(torch.mean(cos_dist + 0.25 * rel_norm))
    if not terms:
        device = next(iter(cur_taps.values())).device if cur_taps else torch.device("cpu")
        return torch.zeros((), dtype=torch.float32, device=device)
    return sum(terms) / float(len(terms))


def gspo_surrogate_loss(
    ce_theta: torch.Tensor,
    old_ce: float,
    advantage: float,
    clip_eps: float = 0.2,
    beta_anchor: float = 0.04,
) -> torch.Tensor:
    """Qwen's clipped Group Sequence Policy Optimization (GSPO) surrogate."""
    old_t = ce_theta.new_tensor(float(old_ce), dtype=torch.float32)
    adv_t = ce_theta.new_tensor(float(advantage), dtype=torch.float32)
    diff = old_t - ce_theta.float()
    ratio = torch.exp(torch.clamp(diff, min=-2.0, max=2.0))
    clipped = torch.clamp(ratio, min=1.0 - float(clip_eps), max=1.0 + float(clip_eps))
    pg = -torch.minimum(ratio * adv_t, clipped * adv_t)
    anchor = 0.5 * float(beta_anchor) * (diff * diff)
    return pg + anchor
