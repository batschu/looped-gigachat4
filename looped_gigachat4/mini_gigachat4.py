"""Self-contained faithful miniature GigaChat4 reference model for fast local CPU tests.

Reproduces every architectural contract of ``ai-sage/GigaChat4-37B-A4B``
(``modeling_gigachat4.py``) so all LoopedGigaChat4 invariants (Gates 0, 1, 2A, 2B)
can be verified locally in seconds without downloading 72 GB or needing CUDA:
  - ``GigaChat4GatedNorm`` with ``layernorm_type = "pre_post"`` and ``gating_weight = 2.0``
  - 3:1 hybrid ``GigaChat4GatedDeltaNetWrapper`` (short conv1d + recurrent/chunk delta rule +
    sigmoid gated RMSNorm) and ``GigaChat4Attention`` (MLA + ``GigaChat4DSAIndexer`` top-k mask +
    ``gated_attention``)
  - Dense Layer 0 (``first_k_dense_replace = 1``) + ``GigaChat4MoE`` on layers >= 1 with
    ``GigaChat4TopkRouter`` (sigmoid + ``e_score_correction_bias`` + ``routed_scaling_factor``)
    and ``shared_experts`` + ``swiglu_limit = 10.0``
  - ``GigaChat4DynamicCache`` (``key_cache``, ``value_cache``, ``index_key_cache``,
    ``conv_states``, ``recurrent_states``)
  - ``final_logit_softcapping = 30.0``
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MiniGigaChat4Config:
    vocab_size: int = 256
    hidden_size: int = 64
    intermediate_size: int = 128
    moe_intermediate_size: int = 32
    num_hidden_layers: int = 8  # 2 macro-blocks of [3 GDN + 1 DSA-MLA] or 12 for 3 macro-blocks
    num_attention_heads: int = 4
    num_key_value_heads: int = 4
    n_shared_experts: int = 1
    n_routed_experts: int = 6
    routed_scaling_factor: float = 2.5
    kv_lora_rank: int = 16
    q_lora_rank: int = 32
    qk_rope_head_dim: int = 8
    qk_nope_head_dim: int = 8
    v_head_dim: int = 8
    qk_head_dim: int = 16
    head_dim: int = 8
    n_group: int = 1
    topk_group: int = 1
    num_experts_per_tok: int = 2
    first_k_dense_replace: int = 1
    norm_topk_prob: bool = True
    rope_interleave: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 100000.0
    attention_bias: bool = False
    attention_dropout: float = 0.0
    norm_type: str = "GatedNorm"
    layernorm_type: str = "pre_post"
    layernorm_gating_weight: float = 2.0
    gated_attention: bool = True
    use_shared_expert_sigmoid: bool = False
    use_mla_scaling_factor: bool = True
    linear_attention_type: str = "GigaChat4GatedDeltaNet"
    full_attention_layers: List[int] = field(default_factory=lambda: [3, 7])
    linear_key_head_dim: int = 8
    linear_value_head_dim: int = 8
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 2
    linear_num_value_heads: int = 4
    linear_sigmoid_gate_scale: float = 2.0
    swiglu_limit: float = 10.0
    final_logit_softcapping: float = 30.0
    index_n_heads: int = 4
    index_head_dim: int = 8
    index_topk: int = 8  # Small so S=16..24 actively exercises sparse top-k selection!
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 2
    use_cache: bool = False
    _attn_implementation: str = "eager"

    @property
    def layer_types(self) -> List[str]:
        full = set(self.full_attention_layers)
        return [
            "full_attention" if i in full else "linear_attention"
            for i in range(self.num_hidden_layers)
        ]

    def is_dsa_attention_layer(self, layer_idx: int) -> bool:
        return layer_idx in set(self.full_attention_layers)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # cos, sin: [B, S, D] -> broadcast to [B, 1, S, D]
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


class MiniGigaChat4RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * xf).to(dtype=dt)


class MiniGigaChat4GatedNorm(MiniGigaChat4RMSNorm):
    def __init__(self, hidden_size: int, eps: float = 1e-6, layernorm_gating_weight: float = 2.0) -> None:
        super().__init__(hidden_size, eps=eps)
        self.layernorm_gating_weight = float(layernorm_gating_weight)
        gate_dim = max(8, hidden_size // 4)
        self.gate_down_projection = nn.Linear(hidden_size, gate_dim, bias=False)
        self.gate_up_projection = nn.Linear(gate_dim, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normed = super().forward(hidden_states)
        gate = torch.sigmoid(self.gate_up_projection(self.gate_down_projection(hidden_states)).float())
        return (normed.float() * self.layernorm_gating_weight * gate).to(dtype=hidden_states.dtype)


class MiniGigaChat4DynamicCache:
    """Matches ``GigaChat4DynamicCache`` exact attribute and method signatures."""

    def __init__(self, config: MiniGigaChat4Config) -> None:
        self.layer_types = config.layer_types
        self.transformer_layers = [
            i for i in range(config.num_hidden_layers) if self.layer_types[i] == "full_attention"
        ]
        linear_layers = [i for i, k in enumerate(self.layer_types) if k == "linear_attention"]
        self.last_linear_layer = linear_layers[-1] if linear_layers else None

        self.conv_states: List[Optional[torch.Tensor]] = [None] * config.num_hidden_layers
        self.recurrent_states: List[Optional[torch.Tensor]] = [None] * config.num_hidden_layers
        self.key_cache: List[Optional[torch.Tensor]] = [None] * config.num_hidden_layers
        self.value_cache: List[Optional[torch.Tensor]] = [None] * config.num_hidden_layers
        self.index_key_cache: List[Optional[torch.Tensor]] = [None] * config.num_hidden_layers

    def __len__(self) -> int:
        return len(self.layer_types)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def update_index_k(self, index_k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if self.index_key_cache[layer_idx] is None:
            self.index_key_cache[layer_idx] = index_k
        else:
            self.index_key_cache[layer_idx] = torch.cat([self.index_key_cache[layer_idx], index_k], dim=1)
        return self.index_key_cache[layer_idx]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        idx = self.transformer_layers[0] if self.transformer_layers else (layer_idx or 0)
        if self.key_cache[idx] is None:
            return 0
        return int(self.key_cache[idx].shape[2])

    @property
    def has_previous_state(self) -> bool:
        return self.last_linear_layer is not None and self.conv_states[self.last_linear_layer] is not None


class MiniGigaChat4GatedDeltaNetWrapper(nn.Module):
    """Pure-PyTorch faithful GatedDeltaNet matching GigaChat4 projection names & state updates."""

    def __init__(self, config: MiniGigaChat4Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.in_proj_qkvz = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim * 2, bias=False)
        self.in_proj_ba = nn.Linear(self.hidden_size, self.num_v_heads * 2, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.num_v_heads).uniform_(0.5, 4.0)))
        self.norm = MiniGigaChat4RMSNorm(self.head_v_dim, eps=config.rms_norm_eps)
        self.linear_sigmoid_gate_scale = float(config.linear_sigmoid_gate_scale)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Optional[Any] = None,
        cache_position: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        qkvz = self.in_proj_qkvz(hidden_states)
        ba = self.in_proj_ba(hidden_states)

        q, k, v, z = torch.split(qkvz, [self.key_dim, self.key_dim, self.value_dim, self.value_dim], dim=-1)
        b, a = torch.split(ba, [self.num_v_heads, self.num_v_heads], dim=-1)

        qkv = torch.cat([q, k, v], dim=-1).transpose(1, 2)  # [B, C, S]
        use_cache = cache_params is not None
        prev_conv = cache_params.conv_states[self.layer_idx] if use_cache else None
        prev_rec = cache_params.recurrent_states[self.layer_idx] if use_cache else None

        if prev_conv is not None:
            # Causal conv continuation using exact stored tail of length kernel_size
            buf = torch.cat([prev_conv[:, :, 1:], qkv], dim=-1)
            conv_out = F.conv1d(buf, self.conv1d.weight, bias=None, padding=0, groups=self.conv_dim)
            new_conv = buf[:, :, -self.conv_kernel_size :]
        else:
            conv_out = self.conv1d(qkv)[:, :, :seq_len]
            if seq_len >= self.conv_kernel_size:
                new_conv = qkv[:, :, -self.conv_kernel_size :]
            else:
                pad = torch.zeros(
                    (bsz, self.conv_dim, self.conv_kernel_size - seq_len),
                    device=qkv.device,
                    dtype=qkv.dtype,
                )
                new_conv = torch.cat([pad, qkv], dim=-1)

        conv_out = F.silu(conv_out).transpose(1, 2)  # [B, S, C]
        q_c, k_c, v_c = torch.split(conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q_h = q_c.view(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        k_h = k_c.view(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        v_h = v_c.view(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        z_h = z.view(bsz, seq_len, self.num_v_heads, self.head_v_dim)

        # Repeat K/Q heads to match V heads
        rep = self.num_v_heads // self.num_k_heads
        if rep > 1:
            q_h = q_h.repeat_interleave(rep, dim=2)
            k_h = k_h.repeat_interleave(rep, dim=2)

        q_h = F.normalize(q_h.float(), p=2, dim=-1, eps=1e-6) * (self.head_k_dim ** -0.5)
        k_h = F.normalize(k_h.float(), p=2, dim=-1, eps=1e-6)
        v_h = v_h.float()

        beta = torch.sigmoid(b.float())  # [B, S, Hv]
        g = -torch.exp(self.A_log.float()) * F.softplus(a.float() + self.dt_bias.float())  # [B, S, Hv]
        decay = torch.exp(g.clamp(min=-20.0, max=0.0))

        state = (
            prev_rec.float()
            if prev_rec is not None
            else torch.zeros(
                (bsz, self.num_v_heads, self.head_k_dim, self.head_v_dim),
                device=hidden_states.device,
                dtype=torch.float32,
            )
        )
        outs: List[torch.Tensor] = []
        for t in range(seq_len):
            kt = k_h[:, t]  # [B, Hv, Dk]
            vt = v_h[:, t]  # [B, Hv, Dv]
            qt = q_h[:, t]  # [B, Hv, Dk]
            dt_t = decay[:, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, t].unsqueeze(-1)
            state = state * dt_t
            pred = torch.einsum("bhkv,bhk->bhv", state, kt)
            delta = (vt - pred) * bt
            state = state + torch.einsum("bhk,bhv->bhkv", kt, delta)
            ot = torch.einsum("bhkv,bhk->bhv", state, qt)
            outs.append(ot)

        if use_cache:
            cache_params.conv_states[self.layer_idx] = new_conv.detach()
            cache_params.recurrent_states[self.layer_idx] = state.detach().to(dtype=hidden_states.dtype)

        y = torch.stack(outs, dim=1)  # [B, S, Hv, Dv]
        y_norm = self.norm(y).float() * (self.linear_sigmoid_gate_scale * torch.sigmoid(z_h.float()))
        y_flat = y_norm.reshape(bsz, seq_len, self.value_dim).to(dtype=hidden_states.dtype)
        return self.out_proj(y_flat)


class MiniGigaChat4DSAIndexer(nn.Module):
    """Faithful miniature DSA lightning indexer (per-query top-k token mask)."""

    def __init__(self, config: MiniGigaChat4Config) -> None:
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = MiniGigaChat4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_input: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = hidden_states.shape
        q = self.wq_b(q_input).view(bsz, seq_len, self.n_heads, self.head_dim)
        k = self.k_norm(self.wk(hidden_states))
        w = self.weights_proj(hidden_states)  # [B, S, H_idx]
        return q, k, w

    def compute_scores(
        self,
        idx_q: torch.Tensor,
        idx_k: torch.Tensor,
        idx_w: torch.Tensor,
        eligible: torch.Tensor,
    ) -> torch.Tensor:
        # idx_q: [B, Q, H, D], idx_k: [B, K, D], idx_w: [B, Q, H]
        dots = F.relu(torch.einsum("bqhd,bkd->bqhk", idx_q.float(), idx_k.float()))
        scores = torch.einsum("bqhk,bqh->bqk", dots, idx_w.float()) / math.sqrt(self.head_dim)
        return scores.masked_fill(~eligible, float("-inf"))

    def build_index_mask(self, scores: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        bsz, q_len, kv_len = scores.shape
        if kv_len <= self.index_topk:
            mask = torch.where(
                torch.isfinite(scores),
                torch.zeros_like(scores),
                torch.full_like(scores, torch.finfo(dtype).min),
            )
            return mask.unsqueeze(1).to(dtype=dtype)
        topk_idx = torch.topk(scores, k=self.index_topk, dim=-1).indices
        keep = torch.zeros_like(scores, dtype=torch.bool)
        keep.scatter_(-1, topk_idx, True)
        keep = keep & torch.isfinite(scores)
        mask = torch.where(
            keep,
            torch.zeros_like(scores),
            torch.full_like(scores, torch.finfo(dtype).min),
        )
        return mask.unsqueeze(1).to(dtype=dtype)


class MiniGigaChat4Attention(nn.Module):
    """Faithful miniature MLA + DSA + gated attention matching GigaChat4 projection names."""

    def __init__(self, config: MiniGigaChat4Config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.v_head_dim = config.v_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim

        self.alpha_q = math.sqrt(config.hidden_size / self.q_lora_rank) if config.use_mla_scaling_factor else 1.0
        self.alpha_kv = math.sqrt(config.hidden_size / self.kv_lora_rank) if config.use_mla_scaling_factor else 1.0

        self.q_a_proj = nn.Linear(config.hidden_size, self.q_lora_rank, bias=False)
        self.q_a_layernorm = MiniGigaChat4GatedNorm(
            self.q_lora_rank, eps=config.rms_norm_eps, layernorm_gating_weight=config.layernorm_gating_weight
        )
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = MiniGigaChat4GatedNorm(
            self.kv_lora_rank, eps=config.rms_norm_eps, layernorm_gating_weight=config.layernorm_gating_weight
        )
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )

        self.use_dsa = config.is_dsa_attention_layer(layer_idx)
        if self.use_dsa:
            self.indexer = MiniGigaChat4DSAIndexer(config)

        self.gated_attention = config.gated_attention
        if self.gated_attention:
            self.gate_proj = nn.Linear(config.hidden_size, self.num_heads * self.v_head_dim, bias=False)

        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=False)
        self.scaling = self.qk_head_dim ** -0.5

    def _dsa_attention_mask(
        self,
        hidden_states: torch.Tensor,
        q_input: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Any],
        cache_position: Optional[torch.LongTensor],
        kv_len: int,
    ) -> torch.Tensor:
        idx_q, idx_k, idx_w = self.indexer(hidden_states, q_input, position_embeddings)
        if past_key_values is not None:
            idx_k = past_key_values.update_index_k(idx_k, self.layer_idx)
        idx_k = idx_k[:, :kv_len]
        bsz, q_len = idx_q.shape[:2]
        base_mask = attention_mask[:, :, :, :kv_len] if attention_mask is not None else None
        if base_mask is None:
            key_pos = torch.arange(kv_len, device=idx_q.device)
            if cache_position is None:
                cache_position = torch.arange(kv_len - q_len, kv_len, device=idx_q.device)
            eligible = (key_pos[None, None, :] <= cache_position[None, :, None]).expand(bsz, -1, -1)
        elif base_mask.dtype == torch.bool:
            eligible = base_mask[:, 0]
        else:
            eligible = base_mask[:, 0] == 0
        scores = self.indexer.compute_scores(idx_q, idx_k, idx_w, eligible)
        dsa_mask = self.indexer.build_index_mask(scores, idx_q.dtype)
        if base_mask is not None:
            if base_mask.dtype == torch.bool:
                dsa_mask = dsa_mask.masked_fill(~base_mask, torch.finfo(dsa_mask.dtype).min)
            else:
                dsa_mask = base_mask + dsa_mask
        return dsa_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Any] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, None]:
        bsz, seq_len, _ = hidden_states.shape
        q_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        dsa_q_input = self.alpha_q * q_latent
        q_states = self.q_b_proj(dsa_q_input).view(bsz, seq_len, self.num_heads, self.qk_head_dim).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pass = self.kv_a_layernorm(k_pass)
        k_pass = (
            self.kv_b_proj(self.alpha_kv * k_pass)
            .view(bsz, seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            .transpose(1, 2)
        )
        k_pass, value_states = torch.split(k_pass, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_rot = k_rot.view(bsz, 1, seq_len, self.qk_rope_head_dim)

        cos, sin = position_embeddings
        q_rot, k_rot = _apply_rotary_pos_emb(q_rot, k_rot, cos, sin)
        k_rot = k_rot.expand(*k_pass.shape[:-1], -1)

        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states = torch.cat((k_pass, k_rot), dim=-1)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, {"cos": cos, "sin": sin}
            )

        kv_len = key_states.shape[-2]
        if self.use_dsa:
            attn_mask = self._dsa_attention_mask(
                hidden_states,
                dsa_q_input,
                position_embeddings,
                attention_mask,
                past_key_values,
                cache_position,
                kv_len,
            )
        else:
            attn_mask = attention_mask[:, :, :, :kv_len] if attention_mask is not None else None

        scores = torch.matmul(query_states.float(), key_states.float().transpose(-2, -1)) * self.scaling
        if attn_mask is not None:
            scores = scores + attn_mask.float()
        probs = F.softmax(scores, dim=-1).to(dtype=value_states.dtype)
        attn_out = torch.matmul(probs, value_states).transpose(1, 2).reshape(bsz, seq_len, -1).contiguous()
        if self.gated_attention:
            attn_out = (attn_out.float() * torch.sigmoid(self.gate_proj(hidden_states).float())).to(
                dtype=hidden_states.dtype
            )
        return self.o_proj(attn_out), None


class MiniGigaChat4TopkRouter(nn.Module):
    def __init__(self, config: MiniGigaChat4Config) -> None:
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(torch.randn(self.n_routed_experts, config.hidden_size) * 0.02)
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_routed_experts))

    @torch.no_grad()
    def get_topk_indices(self, scores: torch.Tensor) -> torch.Tensor:
        scores_for_choice = scores.view(-1, self.n_routed_experts) + self.e_score_correction_bias.unsqueeze(0)
        return torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False).indices

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = hidden_states.view(-1, self.config.hidden_size)
        logits = F.linear(x.float(), self.weight.float())
        scores = logits.sigmoid()
        topk_indices = self.get_topk_indices(scores)
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights


class MiniGigaChat4MLP(nn.Module):
    def __init__(self, config: MiniGigaChat4Config, intermediate_size: Optional[int] = None) -> None:
        super().__init__()
        self.config = config
        inter = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, inter, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, inter, bias=False)
        self.down_proj = nn.Linear(inter, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        lim = float(self.config.swiglu_limit or 0.0)
        if lim > 0.0:
            gate = gate.clamp(max=lim)
            up = up.clamp(-lim, lim)
        return self.down_proj(F.silu(gate) * up)


class MiniGigaChat4MoE(nn.Module):
    def __init__(self, config: MiniGigaChat4Config) -> None:
        super().__init__()
        self.config = config
        self.experts = nn.ModuleList(
            [MiniGigaChat4MLP(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.n_routed_experts)]
        )
        self.gate = MiniGigaChat4TopkRouter(config)
        self.shared_experts = MiniGigaChat4MLP(
            config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )

    def moe(self, hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        final = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
        expert_mask = F.one_hot(topk_indices, num_classes=len(self.experts)).permute(2, 0, 1)
        for expert_idx, expert in enumerate(self.experts):
            tok_idx, w_idx = torch.where(expert_mask[expert_idx])
            if tok_idx.numel() > 0:
                w = topk_weights[tok_idx, w_idx].unsqueeze(-1)
                out = expert(hidden_states[tok_idx]).to(dtype=topk_weights.dtype) * w
                final.index_add_(0, tok_idx, out)
        return final.to(dtype=hidden_states.dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        topk_indices, topk_weights = self.gate(hidden_states)
        routed = self.moe(hidden_states.view(-1, orig_shape[-1]), topk_indices, topk_weights).view(*orig_shape)
        return routed + self.shared_experts(residuals)


class MiniGigaChat4DecoderLayer(nn.Module):
    def __init__(self, config: MiniGigaChat4Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        if self.is_linear:
            self.self_attn = MiniGigaChat4GatedDeltaNetWrapper(config, layer_idx)
        else:
            self.self_attn = MiniGigaChat4Attention(config, layer_idx)
        if layer_idx >= config.first_k_dense_replace:
            self.mlp = MiniGigaChat4MoE(config)
        else:
            self.mlp = MiniGigaChat4MLP(config)
        gw = config.layernorm_gating_weight
        self.input_layernorm = MiniGigaChat4GatedNorm(config.hidden_size, config.rms_norm_eps, gw)
        self.post_self_attn_layernorm = MiniGigaChat4GatedNorm(config.hidden_size, config.rms_norm_eps, gw)
        self.post_attention_layernorm = MiniGigaChat4GatedNorm(config.hidden_size, config.rms_norm_eps, gw)
        self.post_feedforward_layernorm = MiniGigaChat4GatedNorm(config.hidden_size, config.rms_norm_eps, gw)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Any] = None,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        if self.is_linear:
            h = self.self_attn(
                hidden_states=h,
                cache_params=past_key_values,
                cache_position=cache_position,
                attention_mask=padding_mask,
            )
        else:
            h, _ = self.self_attn(
                hidden_states=h,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
        h = self.post_self_attn_layernorm(h)
        hidden_states = residual + h

        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        h = self.mlp(h)
        h = self.post_feedforward_layernorm(h)
        return residual + h


class MiniGigaChat4RotaryEmbedding(nn.Module):
    def __init__(self, config: MiniGigaChat4Config) -> None:
        super().__init__()
        dim = config.qk_rope_head_dim
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.LongTensor) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.einsum("bs,d->bsd", position_ids.float(), self.inv_freq.to(device=position_ids.device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


class MiniGigaChat4Model(nn.Module):
    def __init__(self, config: MiniGigaChat4Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [MiniGigaChat4DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = MiniGigaChat4GatedNorm(
            config.hidden_size, config.rms_norm_eps, config.layernorm_gating_weight
        )
        self.rotary_emb = MiniGigaChat4RotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        bsz, seq_len = input_ids.shape
        h = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = MiniGigaChat4DynamicCache(self.config)
        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(past_len, past_len + seq_len, device=input_ids.device, dtype=torch.long)
        position_ids = cache_position.unsqueeze(0).expand(bsz, -1)
        pos_emb = self.rotary_emb(h, position_ids)

        kv_len = past_len + seq_len
        q_pos = cache_position[:, None]
        k_pos = torch.arange(kv_len, device=input_ids.device)[None, :]
        causal = torch.where(
            k_pos <= q_pos,
            torch.zeros((seq_len, kv_len), device=input_ids.device, dtype=h.dtype),
            torch.full((seq_len, kv_len), torch.finfo(h.dtype).min, device=input_ids.device, dtype=h.dtype),
        ).view(1, 1, seq_len, kv_len).expand(bsz, 1, seq_len, kv_len)

        for layer in self.layers:
            h = layer(
                h,
                attention_mask=causal,
                padding_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=pos_emb,
            )
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h, past_key_values=past_key_values)


class MiniGigaChat4ForCausalLM(nn.Module):
    def __init__(self, config: MiniGigaChat4Config) -> None:
        super().__init__()
        self.config = config
        self.model = MiniGigaChat4Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(out.last_hidden_state)
        cap = getattr(self.config, "final_logit_softcapping", None)
        if cap is not None and cap > 0:
            dt = logits.dtype
            logits = (torch.tanh(logits.float() / float(cap)) * float(cap)).to(dtype=dt)
        return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)
