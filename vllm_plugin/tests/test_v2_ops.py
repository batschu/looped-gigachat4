"""CPU parity of plugin ops against looped_gigachat4.modules."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PLUGIN = Path(__file__).resolve().parents[1]
if str(PLUGIN) not in sys.path:
    sys.path.insert(0, str(PLUGIN))

from looped_gigachat4.modules import (  # noqa: E402
    CrossPassMixer,
    DepthAttnRes,
    ManifoldHyperMixer,
    PassLoRALinear,
    WorkspaceEntry,
    apply_loop_cd_hidden as ref_cd,
    sinkhorn_knopp as ref_sinkhorn,
)
from vllm_looped_gigachat4.layers import (  # noqa: E402
    apply_loop_cd_hidden,
    cross_pass_mixer_forward,
    depth_attn_forward,
    mhc_init_streams,
    mhc_mix_in,
    mhc_mix_out,
    sinkhorn_knopp,
    workspace_entry_forward,
)
from vllm_looped_gigachat4.adapters import apply_folded_lora, fold_linear_lora  # noqa: E402


def _bank(mod: torch.nn.Module, prefix: str) -> dict[str, torch.Tensor]:
    return {f"{prefix}.{k}" if prefix else k: p.detach().clone() for k, p in mod.named_parameters()}


def test_workspace_entry_matches_modules() -> None:
    torch.manual_seed(0)
    ref = WorkspaceEntry(32, rank=8, max_extra_passes=3, token_adaptive_gates=True)
    tensors = _bank(ref, "workspace_entry")
    anchor = torch.randn(5, 32)
    s_prev = torch.randn(5, 32)
    for p_idx, rem_idx in ((0, 1), (1, 0)):
        want = ref(anchor, s_prev, p_idx=p_idx, rem_idx=rem_idx, max_slot=2)
        got = workspace_entry_forward(
            tensors, anchor, s_prev, p_idx, rem_idx, 2, token_adaptive=True
        )
        torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)


def test_cross_pass_mixer_matches_modules() -> None:
    torch.manual_seed(1)
    ref = CrossPassMixer(32, rank=8, max_extra_passes=3, token_adaptive_gates=True)
    tensors = _bank(ref, "core_steps.0.mixer")
    x = torch.randn(4, 32)
    m = torch.randn(4, 32)
    want = ref(x, m, p_idx=0, rem_idx=1, max_slot=2)
    got = cross_pass_mixer_forward(
        tensors, "core_steps.0.mixer", x, m, 0, 1, 2, token_adaptive=True
    )
    torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)


def test_depth_attn_and_mhc_match_modules() -> None:
    torch.manual_seed(2)
    attn = DepthAttnRes(32, rank=8, max_extra_passes=3)
    mhc = ManifoldHyperMixer(32, num_streams=2, max_extra_passes=3, sinkhorn_iters=20)
    x = torch.randn(3, 32)
    hist = [torch.randn(3, 32), torch.randn(3, 32)]
    want_a = attn(x, hist, p_idx=0, rem_idx=1, max_slot=2)
    got_a = depth_attn_forward(_bank(attn, "depth_attn"), x, hist, 0, 1, 2)
    torch.testing.assert_close(got_a, want_a, atol=1e-6, rtol=1e-6)

    logits = torch.randn(2, 2)
    torch.testing.assert_close(sinkhorn_knopp(logits, 20), ref_sinkhorn(logits, 20), atol=1e-6, rtol=1e-6)
    streams = mhc.init_streams(hist[0], hist[1])
    got_streams = mhc_init_streams(hist[0], hist[1], 2)
    torch.testing.assert_close(got_streams, streams)
    xin, mixed = mhc.mix_in(x, streams, p_idx=0, rem_idx=1, max_slot=2)
    gin, gmixed = mhc_mix_in(
        _bank(mhc, "mhc_mixer"), x, streams, 0, 1, 2, sinkhorn_iters=20
    )
    torch.testing.assert_close(gin, xin, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(gmixed, mixed, atol=1e-6, rtol=1e-6)
    y, nxt = mhc.mix_out(x, mixed, p_idx=0, rem_idx=1, max_slot=2)
    gy, gnxt = mhc_mix_out(_bank(mhc, "mhc_mixer"), x, mixed, 0, 1, 2, num_streams=2)
    torch.testing.assert_close(gy, y, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(gnxt, nxt, atol=1e-6, rtol=1e-6)


def test_loop_cd_and_folded_lora() -> None:
    torch.manual_seed(3)
    a = torch.randn(4, 16)
    b = torch.randn(4, 16)
    want = ref_cd(a, b, omega=0.15, adaptive=True, thinking_mask=torch.tensor([True, False, True, True]))
    got = apply_loop_cd_hidden(
        a, b, omega=0.15, adaptive=True, thinking_mask=torch.tensor([True, False, True, True])
    )
    torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)

    base = torch.nn.Linear(8, 6, bias=False)
    wrap = PassLoRALinear(base, 8, 6, rank=4, alpha=32.0, max_extra_passes=3, pass_specific_rank=2)
    wrap.set_pass_context(1, 0, max_slot=2)
    wrap.eval()
    x = torch.randn(5, 8)
    tensors = {k: v.detach().clone() for k, v in wrap.named_parameters()}
    a, b, a_ps, b_ps = fold_linear_lora(tensors, "", 1, 0, 2, alpha=32.0)
    y_ref = wrap(x)
    y_base = base(x)
    y_got = apply_folded_lora(x, y_base, a, b, a_ps, b_ps)
    torch.testing.assert_close(y_got, y_ref, atol=1e-5, rtol=1e-5)
