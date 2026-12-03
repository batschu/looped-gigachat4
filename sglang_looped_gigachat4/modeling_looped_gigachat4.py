"""SGLang runtime integration helpers & pre-folded inference modules for LoopedGigaChat4.

Because ``sgl-project/sglang`` natively supports ``GigaChat4ForCausalLM`` (including
its GatedDeltaNet + MLA/DSA hybrid KV pool and 192-expert MoE kernels), this module
provides:
  1. Zero-overhead pre-folded runtime projections (``PreFoldedWorkspaceEntry`` and
     ``PreFoldedCrossPassMixer``) loaded directly from ``ckpt_final.safetensors``
     with zero base-weight duplication.
  2. Environment-variable runtime control matching ``vllm_looped_qwen38``:
       - ``SGLANG_LOOPED_CKPT``: path or ``org/repo:file.safetensors``
       - ``SGLANG_LOOPED_NUM_PASSES``: ``T`` (default ``2``)
       - ``SGLANG_LOOPED_CD_OMEGA``: ``LoopCD-Hidden`` weight (default ``0.0``; ``0.15`` at ``T=3``)
       - ``SGLANG_LOOPED_CD_REF``: ``prev`` | ``first``
  3. A drop-in ``LoopedGigaChat4ForCausalLM`` subclass of SGLang's
     ``sglang.srt.models.gigachat4.GigaChat4ForCausalLM`` registered lazily only when
     ``sglang`` is installed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

from looped_gigachat4.config import GigaChat4LoopConfig
from looped_gigachat4.modules import apply_loop_cd_hidden, rms_match


class PreFoldedWorkspaceEntry(nn.Module):
    """Inference-only pre-folded WorkspaceEntry for a fixed ``(p_idx, rem_idx)``."""

    def __init__(
        self,
        norm_s_w: torch.Tensor,
        norm_a_w: torch.Tensor,
        entry_a: torch.Tensor,
        entry_b_folded: torch.Tensor,
        g_state_tanh: torch.Tensor,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("norm_s_w", norm_s_w.float())
        self.register_buffer("norm_a_w", norm_a_w.float())
        self.register_buffer("entry_a", entry_a.float())
        self.register_buffer("entry_b_folded", entry_b_folded.float())
        self.register_buffer("g_state_tanh", g_state_tanh.float())

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        af = anchor.float()
        sf = s_prev.float()
        ns = sf * torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.norm_s_w
        na = af * torch.rsqrt(af.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.norm_a_w
        s_hat = rms_match(ns, af, eps=self.eps)
        delta = F.linear(F.linear(torch.cat([ns, na], dim=-1), self.entry_a), self.entry_b_folded)
        out = af + self.g_state_tanh * (s_hat - af) + delta
        return out.to(dtype=anchor.dtype)


class PreFoldedCrossPassMixer(nn.Module):
    """Inference-only pre-folded CrossPassMixer for a fixed ``(layer, p_idx, rem_idx)``."""

    def __init__(
        self,
        norm_w: torch.Tensor,
        mix_a: torch.Tensor,
        mix_b_folded: torch.Tensor,
        scale_x: torch.Tensor,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("norm_w", norm_w.float())
        self.register_buffer("mix_a", mix_a.float())
        self.register_buffer("mix_b_folded", mix_b_folded.float())
        self.register_buffer("scale_x", scale_x.float())

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        mf = m_prev.float()
        u = mf * torch.rsqrt(mf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.norm_w
        delta = F.linear(F.linear(u, self.mix_a), self.mix_b_folded)
        out = x.float() * self.scale_x + delta
        return out.to(dtype=x.dtype)


class LoopedGigaChat4RuntimeAdapter(nn.Module):
    """Holds pre-folded WorkspaceEntry + CrossPassMixer tables for fast T-pass inference."""

    def __init__(
        self,
        cfg: GigaChat4LoopConfig,
        tensors: Dict[str, torch.Tensor],
        num_passes: int = 2,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if (
            cfg.token_adaptive_gates
            or cfg.enable_depth_attn
            or cfg.mhc_num_streams >= 2
            or cfg.pass_specific_lora_rank > 0
        ):
            raise NotImplementedError(
                "Pre-folded SGLang runtime currently supports v1 linear WorkspaceEntry/CrossPassMixer adapters only. "
                "For v2 adapters (token_adaptive_gates, depth_attn, mhc_num_streams>=2, pass_specific_lora_rank>0), "
                "run inference via PyTorch LoopedGigaChat4 (with LoopSpec / Adaptive Halting)."
            )
        self.cfg = cfg
        self.num_passes = max(1, int(num_passes))
        self.raw_tensors = tensors
        self.entries = nn.ModuleList()
        self.mixers = nn.ModuleList()  # indexed by pass_idx (p - 1), each holds ModuleList[L_core]

        max_slot = (cfg.t_max - 2) if cfg.t_max is not None else None
        for p in range(1, self.num_passes):
            p_idx = p - 1
            rem_idx = self.num_passes - 1 - p
            self.entries.append(self._fold_entry(tensors, p_idx, rem_idx, max_slot))
            layer_mixers = nn.ModuleList(
                [self._fold_mixer(tensors, i, p_idx, rem_idx, max_slot) for i in range(cfg.num_core_layers)]
            )
            self.mixers.append(layer_mixers)

        if device is not None:
            self.to(device)

    @staticmethod
    def _clamp(idx: int, n_slots: int, max_slot: Optional[int]) -> int:
        cap = n_slots - 1
        if max_slot is not None:
            cap = min(cap, max(0, int(max_slot)))
        return max(0, min(int(idx), cap))

    def _fold_entry(
        self, t: Dict[str, torch.Tensor], p_idx: int, rem_idx: int, max_slot: Optional[int]
    ) -> PreFoldedWorkspaceEntry:
        gs = t["workspace_entry.g_state_base"].float().clone()
        gm = t["workspace_entry.g_mix_base"].float().clone()
        if "workspace_entry.g_state_pass" in t:
            pi = self._clamp(p_idx, t["workspace_entry.g_state_pass"].shape[0], max_slot)
            ri = self._clamp(rem_idx, t["workspace_entry.g_state_rem"].shape[0], max_slot)
            gs = gs + t["workspace_entry.g_state_pass"][pi].float() + t["workspace_entry.g_state_rem"][ri].float()
            gm = gm + t["workspace_entry.g_mix_pass"][pi].float() + t["workspace_entry.g_mix_rem"][ri].float()
        entry_b_folded = t["workspace_entry.entry_b"].float() * gm.unsqueeze(-1)
        return PreFoldedWorkspaceEntry(
            norm_s_w=t["workspace_entry.norm_s.weight"],
            norm_a_w=t["workspace_entry.norm_a.weight"],
            entry_a=t["workspace_entry.entry_a"],
            entry_b_folded=entry_b_folded,
            g_state_tanh=torch.tanh(gs),
        )

    def _fold_mixer(
        self, t: Dict[str, torch.Tensor], layer_i: int, p_idx: int, rem_idx: int, max_slot: Optional[int]
    ) -> PreFoldedCrossPassMixer:
        pfx = f"core_steps.{layer_i}.mixer"
        g = t[f"{pfx}.gamma"].float().clone()
        dk = t[f"{pfx}.delta_kappa"].float().clone()
        if f"{pfx}.gamma_pass" in t:
            pi = self._clamp(p_idx, t[f"{pfx}.gamma_pass"].shape[0], max_slot)
            ri = self._clamp(rem_idx, t[f"{pfx}.gamma_rem"].shape[0], max_slot)
            g = g + t[f"{pfx}.gamma_pass"][pi].float() + t[f"{pfx}.gamma_rem"][ri].float()
            dk = dk + t[f"{pfx}.dkappa_pass"][pi].float() + t[f"{pfx}.dkappa_rem"][ri].float()
        mix_b_folded = t[f"{pfx}.mix_b"].float() * g.unsqueeze(-1)
        return PreFoldedCrossPassMixer(
            norm_w=t[f"{pfx}.norm.weight"],
            mix_a=t[f"{pfx}.mix_a"],
            mix_b_folded=mix_b_folded,
            scale_x=1.0 + dk,
        )

    def apply_cd_if_enabled(
        self,
        core_outs: List[torch.Tensor],
        omega: float = 0.0,
        ref: str = "prev",
        thinking_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if len(core_outs) < 2 or omega == 0.0:
            return core_outs[-1]
        m_ref = core_outs[0] if ref == "first" else core_outs[-2]
        return apply_loop_cd_hidden(core_outs[-1], m_ref, omega=omega, rms_match_enabled=True, thinking_mask=thinking_mask)


def load_loop_adapter_from_env(
    device: Optional[torch.device] = None,
) -> Tuple[Optional[LoopedGigaChat4RuntimeAdapter], Dict[str, Any]]:
    """Load ``ckpt_final.safetensors`` & metadata configured via ``SGLANG_LOOPED_*`` env vars."""
    ckpt_spec = os.environ.get("SGLANG_LOOPED_CKPT", "").strip()
    num_passes = int(os.environ.get("SGLANG_LOOPED_NUM_PASSES", "2"))
    omega = float(os.environ.get("SGLANG_LOOPED_CD_OMEGA", "0.0"))
    cd_ref = os.environ.get("SGLANG_LOOPED_CD_REF", "prev").strip()

    runtime_cfg = {"num_passes": num_passes, "omega": omega, "cd_ref": cd_ref, "ckpt": ckpt_spec}
    if not ckpt_spec or ckpt_spec.lower() == "none":
        return None, runtime_cfg

    if ":" in ckpt_spec and not Path(ckpt_spec).exists():
        from huggingface_hub import hf_hub_download
        repo_id, fname = ckpt_spec.split(":", 1)
        st_path = Path(hf_hub_download(repo_id, fname))
        meta_fname = str(Path(fname).with_suffix(".json"))
        try:
            meta_path = Path(hf_hub_download(repo_id, meta_fname))
        except Exception:
            meta_path = st_path.with_suffix(".json")
    else:
        st_path = Path(ckpt_spec)
        meta_path = st_path.with_suffix(".json")

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = GigaChat4LoopConfig.from_dict(meta["loop_config"])
    else:
        cfg = GigaChat4LoopConfig()

    tensors = load_safetensors(str(st_path), device="cpu")
    adapter = LoopedGigaChat4RuntimeAdapter(cfg, tensors, num_passes=num_passes, device=device)
    return adapter, runtime_cfg
