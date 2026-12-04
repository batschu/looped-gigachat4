"""Comprehensive offline invariant test suite for LoopedGigaChat4 (Gates 0, 1, 2A, 2B, 3).

Runs entirely on CPU in seconds using ``MiniGigaChat4ForCausalLM`` (<10 MB RAM)
while exercising every structural path of ``ai-sage/GigaChat4-37B-A4B``:
  - 3:1 GDN + DSA-MLA hybrid layers
  - Dense Layer 0 in Prelude + MoE (routed experts + shared expert + sigmoid/bias router)
  - DSA sparse masking PAST ``index_topk``
  - ``GatedNorm`` + ``final_logit_softcapping = 30.0``
  - ``WorkspaceEntry``, ``CrossPassMixer``, ``PassLoRALinear``, ``LoopedRouterWrapper``,
    ``ResidualTapBridge``, ``LoopedGigaChat4DynamicCache``, ``LoopCD-Hidden``
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict

import pytest
import torch

from looped_gigachat4.config import GigaChat4LoopConfig
from looped_gigachat4.data import (
    DIRECT_RETENTION_ITEMS,
    build_latent_tasks,
    build_verified_coding_split,
    encode_retention,
    encode_supervised,
)
from looped_gigachat4.losses import (
    chunked_lm_ce_loss,
    chunked_sparse_kl_loss,
    dflash_tap_alignment_loss,
    extract_topk_teacher_chunked,
    gspo_surrogate_loss,
    pass_weights,
)
from looped_gigachat4.mini_gigachat4 import MiniGigaChat4Config, MiniGigaChat4ForCausalLM
from looped_gigachat4.model import LoopedGigaChat4


def _make_mini_pair(
    seed: int = 42,
    grad_checkpoint: bool = True,
    loop_cd_omega: float = 0.0,
    enable_dflash_bridges: bool = True,
    fast_moe_dispatch: bool = True,
) -> tuple[MiniGigaChat4ForCausalLM, LoopedGigaChat4]:
    torch.manual_seed(seed)
    mcfg = MiniGigaChat4Config(
        vocab_size=256,
        hidden_size=48,
        intermediate_size=96,
        moe_intermediate_size=24,
        num_hidden_layers=12,  # 3 macro-blocks: [0..3] prelude, [4..7] core, [8..11] coda
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=6,
        kv_lora_rank=12,
        q_lora_rank=24,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
        qk_head_dim=16,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        full_attention_layers=[3, 7, 11],
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        index_n_heads=4,
        index_head_dim=8,
        index_topk=8,  # Actively triggers sparse top-k selection when S > 8
    )
    stock = MiniGigaChat4ForCausalLM(mcfg)
    stock.eval()
    base_copy = copy.deepcopy(stock)

    lcfg = GigaChat4LoopConfig(
        core_start=4,
        core_end=8,
        num_passes=3,
        mode="gated_workspace",
        mixer_rank=16,
        entry_rank=16,
        lora_rank=4,
        lora_alpha=8.0,
        router_lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=4,
        enable_dflash_bridges=enable_dflash_bridges,
        dflash_bridge_rank=8,
        dflash_tap_layers=(1, 4, 7, 10),
        grad_checkpoint=grad_checkpoint,
        max_passes=6,
        loop_cd_omega=loop_cd_omega,
        think_start_id=250,
        think_end_id=251,
    )
    looped = LoopedGigaChat4(base_copy, lcfg, fast_moe_dispatch=fast_moe_dispatch)
    return stock, looped


def _perturb_all_adapters(model: LoopedGigaChat4, scale: float = 0.08, seed: int = 99) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.canonical_trainable_params().items():
            if "norm" in name:
                p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * (scale * 0.25))
            else:
                p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)


def test_gate_f0_structure_fast_moe_and_param_uniqueness() -> None:
    """Gate 0: Fast MoE parity, frozen base, zero duplicate params, zero dead bridges."""
    stock, looped = _make_mini_pair(seed=7)

    # Verify fast MoE dispatch matches reference Python MoE loop bit-tightly
    x = torch.randn(2, 10, stock.config.hidden_size)
    with torch.no_grad():
        ref_moe = stock.model.layers[1].mlp(x)
        fast_moe = looped.base.model.layers[1].mlp(x)
    assert torch.max(torch.abs(ref_moe - fast_moe)).item() < 1e-6

    # Verify 100% of routed experts and DSA indexers stay frozen
    for lid, layer in enumerate(looped.base.model.layers):
        if hasattr(layer.mlp, "experts"):
            for p in layer.mlp.experts.parameters():
                assert not p.requires_grad, f"Routed expert at layer {lid} must stay frozen!"
        if hasattr(layer.self_attn, "indexer"):
            for p in layer.self_attn.indexer.parameters():
                assert not p.requires_grad, f"DSA indexer at layer {lid} must stay frozen!"

    # Verify canonical_trainable_params matches nn.Module trainable params 1-to-1 with zero aliasing
    canon = looped.canonical_trainable_params()
    mod_trainable = [p for p in looped.parameters() if p.requires_grad]
    assert len(canon) == len(mod_trainable)
    assert {id(p) for p in canon.values()} == {id(p) for p in mod_trainable}

    # Layer 1 is in prelude (< core_start=4), so only {4, 7, 10} should have DFlash bridges
    assert set(looped.dflash_bridges.keys()) == {"4", "7", "10"}


def test_gate_f1_exact_step0_identity_all_depths() -> None:
    """Gate 1: Step-0 zero-init LoopedGigaChat4 matches stock GigaChat4 across T=1,2,3,4 past index_topk."""
    ids = torch.randint(3, 240, (1, 18), dtype=torch.long)  # S=18 > index_topk=8

    # 1a. Exact bit-tight identity when using identical MoE dispatch order
    stock_exact, looped_exact = _make_mini_pair(seed=11, fast_moe_dispatch=False)
    looped_exact.eval()
    with torch.no_grad():
        ref_logits = stock_exact(ids).logits
        for T in (1, 2, 3, 4):
            got_logits = looped_exact(ids, num_passes=T)
            diff = torch.max(torch.abs(ref_logits - got_logits)).item()
            assert diff < 1e-6, f"Exact Step-0 identity violated at T={T}: max |dlogit|={diff}"

    # 1b. Tight FP32 tolerance with fast sorted MoE dispatch (different index_add_ summation order)
    stock_fast, looped_fast = _make_mini_pair(seed=11, fast_moe_dispatch=True)
    looped_fast.eval()
    with torch.no_grad():
        ref_logits_f = stock_fast(ids).logits
        for T in (1, 2, 3, 4):
            got_logits_f = looped_fast(ids, num_passes=T)
            diff_f = torch.max(torch.abs(ref_logits_f - got_logits_f)).item()
            assert diff_f < 5e-5, f"Fast-MoE Step-0 identity drifted at T={T}: max |dlogit|={diff_f}"


def test_gate_f2a_cached_decode_and_rollback_parity_past_index_topk() -> None:
    """Gate 2A: Autoregressive cached decode + snapshot/rollback parity at T=3 + LoopCD past index_topk."""
    _, looped = _make_mini_pair(seed=17, loop_cd_omega=0.15)
    _perturb_all_adapters(looped, scale=0.06, seed=123)
    looped.eval()

    # Include <think> (250) and </think> (251) tokens so LoopCD thinking mask is exercised!
    seq = [1, 12, 250, 20, 31, 42, 53, 64, 75, 86, 97, 108, 119, 130, 251, 141, 152, 163]
    ids = torch.tensor([seq], dtype=torch.long)  # S=18 > index_topk=8
    prefix_len = 11

    with torch.no_grad():
        # Reference full uncached forward
        full_logits = looped(ids, num_passes=3, loop_cd_omega=0.15)

        # Cached prefill on first 11 tokens
        cache = looped.make_loop_cache(num_passes=3)
        t_mask_pref = torch.tensor(
            [[False, False, True, True, True, True, True, True, True, True, True]], dtype=torch.bool
        )
        pref_logits, cache = looped(
            ids[:, :prefix_len],
            num_passes=3,
            past_key_values=cache,
            use_cache=True,
            loop_cd_omega=0.15,
            thinking_mask=t_mask_pref,
        )
        assert torch.max(torch.abs(pref_logits - full_logits[:, :prefix_len, :])).item() < 2.5e-3

        # Take snapshot, decode wrong speculative branch, restore snapshot, then decode true tokens
        snap = cache.snapshot()
        bogus = torch.tensor([[77]], dtype=torch.long)
        _, cache = looped(
            bogus,
            num_passes=3,
            past_key_values=cache,
            use_cache=True,
            loop_cd_omega=0.15,
            thinking_mask=torch.tensor([[True]]),
        )
        cache.restore(snap)

        in_think = True
        for pos in range(prefix_len, len(seq)):
            tok_id = seq[pos]
            if tok_id == 250:
                in_think = True
            elif tok_id == 251:
                in_think = False
            step_in = ids[:, pos : pos + 1]
            step_logits, cache = looped(
                step_in,
                num_passes=3,
                past_key_values=cache,
                use_cache=True,
                loop_cd_omega=0.15,
                thinking_mask=torch.tensor([[in_think]], dtype=torch.bool),
            )
            ref_pos = full_logits[:, pos : pos + 1, :]
            err = torch.max(torch.abs(step_logits - ref_pos)).item()
            assert err < 2.5e-3, f"Cached decode drift at pos {pos}: max |dlogit|={err}"
            assert torch.argmax(step_logits, dim=-1).item() == torch.argmax(ref_pos, dim=-1).item()


def test_gate_f2b_gradients_detached_stem_checkpoint_save_load_and_descent(tmp_path: Path) -> None:
    """Gate 2B: Detached stem == full forward, grad_ckpt parity, zero dead params, save/load, descent."""
    _, model_full = _make_mini_pair(seed=23, grad_checkpoint=False, enable_dflash_bridges=True)
    _perturb_all_adapters(model_full, scale=0.04, seed=55)
    model_stem = copy.deepcopy(model_full)
    model_ckpt = copy.deepcopy(model_full)
    model_ckpt.cfg.grad_checkpoint = True

    ids = torch.randint(3, 240, (1, 16), dtype=torch.long)
    prompt_len = 5
    ce_slice = slice(prompt_len - 1, -1)
    targets = ids[:, prompt_len:]
    weights = pass_weights(3, final_only=False)
    active = [p for p, w in enumerate(weights) if w > 0.0]
    taps = (1, 4, 7, 10)

    # 1. Full forward grads (no stem detach, no grad_ckpt)
    model_full.train()
    model_full.zero_grad()
    # Reference T=1 taps
    with torch.no_grad():
        anchor_ref, s0_ref, stem_taps_ref, aux_ref = model_full.compute_stem(ids, capture_layers=taps)
        ref_normed, coda_taps_ref = model_full.head_from_core(
            s0_ref, aux_ref, ablate_coda_lora=True, apply_bridge=False, logit_slice=ce_slice, skip_lm_head=True, capture_layers=taps
        )
        ref_taps = {**stem_taps_ref, **coda_taps_ref}
        ref_idx, ref_top_lp, ref_stop_lp = extract_topk_teacher_chunked(
            model_full._project_logits, ref_normed, k=32, chunk_size=8, stop_token_id=251
        )

    head_full, cur_taps_full = model_full(
        ids,
        num_passes=3,
        deep_supervision=True,
        decode_passes=active,
        logit_slice=ce_slice,
        skip_lm_head=True,
        capture_layers=taps,
    )
    loss_full = sum(
        weights[p] * model_full.chunked_lm_ce_loss(head_full[p], targets, chunk_size=4)
        for p in active
    )
    loss_full = loss_full + 0.1 * chunked_sparse_kl_loss(
        model_full._project_logits,
        head_full[-1],
        ref_idx,
        ref_top_lp,
        chunk_size=4,
        stop_token_id=251,
        ref_stop_lp=ref_stop_lp,
        lam_stop=0.5,
        use_checkpoint=False,
    )
    loss_full = loss_full + 0.05 * dflash_tap_alignment_loss(cur_taps_full, ref_taps, taps, core_start=4)
    loss_full.backward()
    grads_full: Dict[str, torch.Tensor] = {
        k: p.grad.detach().clone() for k, p in model_full.canonical_trainable_params().items()
    }

    # 2. Detached stem grads (grad_ckpt=False)
    model_stem.train()
    model_stem.zero_grad()
    anchor, s0, stem_cap, aux = model_stem.compute_stem(ids, capture_layers=taps)
    head_stem, cur_taps_stem = model_stem.forward_from_stem(
        anchor,
        s0,
        aux,
        num_passes=3,
        deep_supervision=True,
        decode_passes=active,
        logit_slice=ce_slice,
        skip_lm_head=True,
        capture_layers=taps,
        stem_captured=stem_cap,
    )
    loss_stem = sum(
        weights[p] * model_stem.chunked_lm_ce_loss(head_stem[p], targets, chunk_size=4)
        for p in active
    )
    loss_stem = loss_stem + 0.1 * chunked_sparse_kl_loss(
        model_stem._project_logits,
        head_stem[-1],
        ref_idx,
        ref_top_lp,
        chunk_size=4,
        stop_token_id=251,
        ref_stop_lp=ref_stop_lp,
        lam_stop=0.5,
        use_checkpoint=False,
    )
    loss_stem = loss_stem + 0.05 * dflash_tap_alignment_loss(cur_taps_stem, ref_taps, taps, core_start=4)
    loss_stem.backward()

    assert abs(loss_full.item() - loss_stem.item()) < 1e-5
    zero_grad_keys = []
    for k, p in model_stem.canonical_trainable_params().items():
        assert p.grad is not None, f"Missing gradient for {k}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {k}"
        if p.grad.abs().max().item() == 0.0:
            zero_grad_keys.append(k)
        # Note: unused pass/rem slots for T=3 (slots >= 2) naturally stay 0 for T=3 alone
        gdiff = torch.max(torch.abs(p.grad - grads_full[k])).item()
        assert gdiff < 1e-4, f"Detached stem grad mismatch on {k}: {gdiff}"
    # Every active parameter tensor must have non-zero gradients (including router LoRA!)
    assert len(zero_grad_keys) == 0, f"Unexpected zero-grad tensors: {zero_grad_keys}"
    assert any("mlp.gate.lora_b" in k and model_stem.canonical_trainable_params()[k].grad.abs().max() > 0 for k in grads_full)

    # 3. Gradient checkpointing parity
    model_ckpt.train()
    model_ckpt.zero_grad()
    anchor_c, s0_c, stem_cap_c, aux_c = model_ckpt.compute_stem(ids, capture_layers=taps)
    head_c, cur_taps_c = model_ckpt.forward_from_stem(
        anchor_c,
        s0_c,
        aux_c,
        num_passes=3,
        deep_supervision=True,
        decode_passes=active,
        logit_slice=ce_slice,
        skip_lm_head=True,
        capture_layers=taps,
        stem_captured=stem_cap_c,
    )
    loss_c = sum(
        weights[p] * model_ckpt.chunked_lm_ce_loss(head_c[p], targets, chunk_size=4)
        for p in active
    )
    loss_c = loss_c + 0.1 * chunked_sparse_kl_loss(
        model_ckpt._project_logits,
        head_c[-1],
        ref_idx,
        ref_top_lp,
        chunk_size=4,
        stop_token_id=251,
        ref_stop_lp=ref_stop_lp,
        lam_stop=0.5,
        use_checkpoint=True,
    )
    loss_c = loss_c + 0.05 * dflash_tap_alignment_loss(cur_taps_c, ref_taps, taps, core_start=4)
    loss_c.backward()
    assert abs(loss_c.item() - loss_stem.item()) < 1e-5
    for k, p in model_ckpt.canonical_trainable_params().items():
        assert p.grad is not None
        gdiff = torch.max(torch.abs(p.grad - model_stem.canonical_trainable_params()[k].grad)).item()
        assert gdiff < 1e-4, f"Grad-checkpoint mismatch on {k}: {gdiff}"

    # 4. Save / Load round-trip bit-exactness
    ckpt_file = tmp_path / "test_adapter.safetensors"
    model_stem.save_adapters(ckpt_file, extra={"step": 1})
    assert ckpt_file.exists() and ckpt_file.with_suffix(".json").exists()

    _, reloaded = _make_mini_pair(seed=23, grad_checkpoint=False, enable_dflash_bridges=True)
    reloaded.load_adapters(ckpt_file, strict=True)
    model_stem.eval()
    reloaded.eval()
    with torch.no_grad():
        lg_orig = model_stem(ids, num_passes=3)
        lg_reload = reloaded(ids, num_passes=3)
    assert torch.max(torch.abs(lg_orig - lg_reload)).item() == 0.0

    # 5. Monotone multi-step AdamW loss descent starting from zero-init
    _, trainer_model = _make_mini_pair(seed=31, grad_checkpoint=True, enable_dflash_bridges=False)
    trainer_model.train()
    opt = torch.optim.AdamW(
        [p for p in trainer_model.canonical_trainable_params().values()], lr=5e-3
    )
    losses = []
    anchor_t, s0_t, _, aux_t = trainer_model.compute_stem(ids)
    for _ in range(8):
        opt.zero_grad()
        h_out = trainer_model.forward_from_stem(
            anchor_t, s0_t, aux_t, num_passes=2, logit_slice=ce_slice, skip_lm_head=True
        )
        loss = trainer_model.chunked_lm_ce_loss(h_out, targets, chunk_size=8)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] - 0.1, f"Expected monotone descent, got {losses}"


def test_gate_f3_gspo_loss_and_verified_data_builders() -> None:
    """Gate 3: GSPO surrogate sanity + 100% unit-test-verified datasets + GigaChat4 encoding."""
    ce = torch.tensor(1.2, requires_grad=True)
    l_pos = gspo_surrogate_loss(ce, old_ce=1.3, advantage=1.0)
    l_pos.backward()
    assert ce.grad is not None and ce.grad.item() > 0.0  # minimizing loss decreases ce_theta!

    coding = build_verified_coding_split(n=18, seed=42)
    latent = build_latent_tasks(n=12, seed=42)
    assert len(coding) == 18 and len(latent) == 12
    assert len(DIRECT_RETENTION_ITEMS) >= 4
    assert {x["task"] for x in latent} == {"latent_trace", "latent_graph", "latent_stack_vm", "latent_mod_chain"}

    # Verify Stage 2 RLVR subprocess harnesses (kodcode + leetcode)
    from scripts.train_stage2_rlvr import grade_python_completion

    kc_raw = "<think>Check edge cases carefully.</think>\n\n```python\ndef add(a, b):\n    return a + b\n```"
    kc_test = "from solution import add\ndef test_add():\n    assert add(2, 3) == 5\n"
    ok_kc, r_kc, _ = grade_python_completion(kc_raw, kc_test, require_think=True, harness="kodcode")
    assert ok_kc and r_kc == "ok"

    lc_raw = "<think>Use hash map O(n).</think>\n\n```python\nclass Solution:\n    def twoSum(self, nums, target):\n        seen = {}\n        for i, x in enumerate(nums):\n            if target - x in seen:\n                return [seen[target - x], i]\n            seen[x] = i\n```"
    lc_test = "def check(candidate):\n    assert candidate([2, 7, 11, 15], 9) == [0, 1]\n"
    ok_lc, r_lc, _ = grade_python_completion(
        lc_raw, lc_test, require_think=True, harness="leetcode", prefix_code="", entry_point="Solution().twoSum"
    )
    assert ok_lc and r_lc == "ok"

    # Simple whitespace/char fallback tokenizer test
    class _DummyTok:
        chat_template = None

        def encode(self, s: str, add_special_tokens: bool = False):
            return [3 + (ord(c) % 200) for c in s]

    tok = _DummyTok()
    enc_think = encode_supervised(tok, coding[0], seq_len=4096, enable_thinking=True, drop_truncated=False)
    enc_direct = encode_supervised(tok, coding[0], seq_len=4096, enable_thinking=False, drop_truncated=False)
    assert enc_think is not None and enc_direct is not None
    assert enc_think[0].shape[1] > enc_direct[0].shape[1]
    ret_ids = encode_retention(tok, DIRECT_RETENTION_ITEMS[0], seq_len=512, enable_thinking=False)
    assert ret_ids.shape[0] == 1 and ret_ids.shape[1] > 10


def test_gate_f3b_real_gigachat4_tokenizer_chat_template() -> None:
    """Verify real ai-sage/GigaChat4-37B-A4B chat_template.jinja uses reasoning=True/False & 128014/128015."""
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("ai-sage/GigaChat4-37B-A4B", trust_remote_code=True)
    except Exception as exc:
        pytest.skip(f"Real GigaChat4 tokenizer unavailable offline: {exc}")

    coding = build_verified_coding_split(n=2, seed=7)
    enc_think = encode_supervised(tok, coding[0], seq_len=2048, enable_thinking=True, drop_truncated=True)
    enc_direct = encode_supervised(tok, coding[0], seq_len=2048, enable_thinking=False, drop_truncated=True)
    assert enc_think is not None and enc_direct is not None

    think_ids = enc_think[0][0].tolist()
    direct_ids = enc_direct[0][0].tolist()
    assert 128014 in think_ids and 128015 in think_ids
    # In reasoning=True, <think>...</think> must have real reasoning tokens between 128014 and 128015
    t_start = think_ids.index(128014)
    t_end = think_ids.index(128015)
    assert t_end - t_start > 10, f"Expected reasoning tokens inside <think>, got span {t_end - t_start}"
    # In reasoning=False (Direct), GigaChat4 emits empty '<think></think>' immediately adjacent!
    d_start = direct_ids.index(128014)
    d_end = direct_ids.index(128015)
    assert d_end == d_start + 1, f"Expected empty <think></think> in Direct mode, got span {d_end - d_start}"
    assert len(think_ids) > len(direct_ids) + 20


def test_gate_f4_sglang_prefolded_runtime_parity(tmp_path: Path) -> None:
    """Gate 4: PreFoldedWorkspaceEntry & PreFoldedCrossPassMixer match training modules bit-tightly."""
    from safetensors.torch import load_file as load_st
    from sglang_looped_gigachat4.modeling_looped_gigachat4 import LoopedGigaChat4RuntimeAdapter

    _, looped = _make_mini_pair(seed=77, grad_checkpoint=False)
    _perturb_all_adapters(looped, scale=0.07, seed=88)
    looped.eval()

    ckpt = tmp_path / "prefold_test.safetensors"
    looped.save_adapters(ckpt)
    tensors = load_st(str(ckpt))
    rt = LoopedGigaChat4RuntimeAdapter(looped.cfg, tensors, num_passes=3)

    anchor = torch.randn(1, 10, looped.hidden_size)
    s_prev = torch.randn(1, 10, looped.hidden_size)
    x = torch.randn(1, 10, looped.hidden_size)

    with torch.no_grad():
        for p in (1, 2):
            p_idx = p - 1
            rem_idx = 3 - 1 - p
            assert looped.workspace_entry is not None
            ref_e = looped.workspace_entry(anchor, s_prev, p_idx=p_idx, rem_idx=rem_idx)
            got_e = rt.entries[p_idx](anchor, s_prev)
            assert torch.max(torch.abs(ref_e - got_e)).item() < 1e-5

            for i, cs in enumerate(looped.core_steps):
                ref_m = cs.mixer(x, s_prev, p_idx=p_idx, rem_idx=rem_idx)
                got_m = rt.mixers[p_idx][i](x, s_prev)
                assert torch.max(torch.abs(ref_m - got_m)).item() < 1e-5


def test_gate_f5_frozen_fp8_linear_autograd() -> None:
    """Gate 5: Frozen 1-byte FP8Linear patch computes exact forward, Ampere no_grad & dL/dx backward."""
    from looped_gigachat4.model import _dequantize_fp8_weight_block, _patch_frozen_fp8_linears_for_autograd

    class _MockFP8Linear(torch.nn.Module):
        def __init__(self, out_f: int = 160, in_f: int = 256, blk: tuple[int, int] = (128, 128), fail_orig: bool = False):
            super().__init__()
            self.block_size = list(blk)
            self.fail_orig = fail_orig
            self.weight = torch.nn.Parameter(torch.randint(-5, 6, (out_f, in_f), dtype=torch.int8), requires_grad=False)
            self.weight_scale_inv = torch.nn.Parameter(
                torch.rand((out_f + blk[0] - 1) // blk[0], (in_f + blk[1] - 1) // blk[1], dtype=torch.float32) * 0.05,
                requires_grad=False,
            )
            self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.fail_orig:
                raise RuntimeError("Native FP8 kernel requires sm_89+")
            # Simulate inference-only Triton kernel that detaches graph
            with torch.no_grad():
                w = _dequantize_fp8_weight_block(self.weight, self.weight_scale_inv, self.block_size, x.dtype)
                return torch.nn.functional.linear(x.detach(), w)

    # Test both odd dims (160x256, repeat_interleave) and even block-divisible dims (256x256, fast view)
    for (out_f, in_f), dtype, tol in [((160, 256), torch.float32, 1e-6), ((256, 256), torch.bfloat16, 2e-2)]:
        mod = _MockFP8Linear(out_f=out_f, in_f=in_f, fail_orig=True)
        assert _patch_frozen_fp8_linears_for_autograd(mod, emulate_no_grad=True) == 1

        # Verify no_grad Ampere emulation bypasses sm_89+ kernel
        x_ng = torch.randn(2, 6, in_f, dtype=dtype, requires_grad=False)
        w_ref = _dequantize_fp8_weight_block(mod.weight, mod.weight_scale_inv, mod.block_size, dtype)
        with torch.no_grad():
            y_ng = mod(x_ng)
            y_ng_ref = torch.nn.functional.linear(x_ng, w_ref)
        assert torch.max(torch.abs(y_ng - y_ng_ref)).item() <= tol

        # Verify autograd dL/dx
        x = x_ng.detach().clone().requires_grad_(True)
        x_ref = x.detach().clone().requires_grad_(True)
        y = mod(x)
        y_ref = torch.nn.functional.linear(x_ref, w_ref)
        assert torch.max(torch.abs(y - y_ref)).item() <= tol

        y.float().pow(2).mean().backward()
        y_ref.float().pow(2).mean().backward()
        assert x.grad is not None and x_ref.grad is not None
        assert torch.max(torch.abs(x.grad - x_ref.grad)).item() <= tol

    # Also verify _patch_fla_fused_norm_zero_centered strips zero_centered cleanly
    from looped_gigachat4.model import _patch_fla_fused_norm_zero_centered

    class _MockFusedRMSNormGated(torch.nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-5, activation: str = "swish"):
            super().__init__()
            self.hidden_size = hidden_size
            self.eps = eps
            self.activation = activation

        def forward(self, x, g=None, residual=None, prenorm=False, residual_in_fp32=False):
            return x

    assert _patch_fla_fused_norm_zero_centered(_MockFusedRMSNormGated)
    m_zc = _MockFusedRMSNormGated(128, eps=1e-6, activation="sigmoid", zero_centered=False)
    assert m_zc.activation == "sigmoid" and m_zc._looped_zero_centered is False
    probe = torch.ones(2, 128)
    assert torch.equal(m_zc(probe, probe), probe)

    # Verify _assert_gated_norms_intact catches LigerRMSNorm hijacking of GatedNorm
    import types
    from looped_gigachat4.model import _assert_gated_norms_intact

    class _MockGatedNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_projection = torch.nn.Linear(16, 4, bias=False)
            self.gate_down_projection = torch.nn.Linear(4, 16, bias=False)

        def forward(self, x):
            return x

    gn = _MockGatedNorm()
    _assert_gated_norms_intact(gn)

    def _fake_liger(self, x):
        return x

    _fake_liger.__module__ = "_liger_kernels_cuda_deadbeef.layers"
    gn.forward = types.MethodType(_fake_liger, gn)
    with pytest.raises(RuntimeError, match="hijacked by hub kernel"):
        _assert_gated_norms_intact(gn)


def test_gate_f6_nvfp4_and_grouped_mm_moe_parity_and_autograd() -> None:
    """Gate 6: Exact forward + dL/dx backward parity for grouped-MM MoE, NVFP4 E2M1 unpack, and compiled GatedNorm."""
    from looped_gigachat4.mini_gigachat4 import MiniGigaChat4Config, MiniGigaChat4MoE
    from looped_gigachat4.model import (
        _FrozenGroupedSwiGLUMoEFn,
        _NVFP4_E2M1_VALUES,
        _assert_gated_norms_intact,
        _dequant_nvfp4_3d,
        _dispatch_grouped_tokens,
        _enable_nvfp4_moe_on_module,
        _get_nvfp4_byte_lut,
        enable_compiled_gated_norm,
    )

    torch.manual_seed(123)
    cfg = MiniGigaChat4Config(
        hidden_size=32,
        moe_intermediate_size=16,
        n_routed_experts=6,
        n_shared_experts=1,
        num_experts_per_tok=2,
        swiglu_limit=10.0,
    )
    moe_ref = MiniGigaChat4MoE(cfg)
    for p in moe_ref.parameters():
        p.requires_grad_(False)

    # 1. Verify _FrozenGroupedSwiGLUMoEFn matches reference MiniGigaChat4MoE forward & dL/dx (including swiglu_limit clamp + empty expert!)
    x_in = (torch.randn(10, 32) * 4.0).requires_grad_(True)
    # Force expert 3 to receive 0 tokens (empty group edge case!)
    topk_idx = torch.tensor(
        [[0, 1], [2, 4], [5, 0], [1, 2], [4, 5], [0, 2], [1, 4], [5, 1], [2, 0], [4, 0]],
        dtype=torch.long,
    )
    topk_w = torch.rand(10, 2) * 2.5

    ref_out = moe_ref.moe(x_in, topk_idx, topk_w)
    w_gu = torch.stack(
        [torch.cat([e.gate_proj.weight.data, e.up_proj.weight.data], dim=0) for e in moe_ref.experts],
        dim=0,
    ).contiguous()
    w_dn = torch.stack([e.down_proj.weight.data for e in moe_ref.experts], dim=0).contiguous()

    x_grp = x_in.detach().clone().requires_grad_(True)
    x_s, s_tok, s_w, offs = _dispatch_grouped_tokens(x_grp, topk_idx, topk_w, 6)
    out_s = _FrozenGroupedSwiGLUMoEFn.apply(x_s, w_gu, w_dn, offs, 10.0)
    grp_out = torch.zeros_like(x_grp)
    grp_out.index_add_(0, s_tok, out_s * s_w.unsqueeze(-1))

    assert torch.max(torch.abs(ref_out - grp_out)).item() < 1e-5
    loss_w = torch.randn_like(ref_out)
    (ref_out * loss_w).sum().backward()
    (grp_out * loss_w).sum().backward()
    assert torch.max(torch.abs(x_in.grad - x_grp.grad)).item() < 1e-5

    # 2. Verify exact NVFP4 E2M1 nibble packing/dequant + _enable_nvfp4_moe_on_module forward & dL/dx
    E, I, D = 6, 16, 32
    nib_gu = torch.randint(0, 16, (E, 2 * I, D), dtype=torch.long)
    gu_packed = (nib_gu[..., 0::2] | (nib_gu[..., 1::2] << 4)).to(torch.uint8)
    gu_scale = (torch.rand(E, 2 * I, D // 16) * 4.0 + 0.5).to(torch.float8_e4m3fn)
    gu_inv_gs = (torch.rand(E, 2, 1, 1) * 0.05 + 0.01)

    nib_dn = torch.randint(0, 16, (E, D, I), dtype=torch.long)
    dn_packed = (nib_dn[..., 0::2] | (nib_dn[..., 1::2] << 4)).to(torch.uint8)
    dn_scale = (torch.rand(E, D, I // 16) * 4.0 + 0.5).to(torch.float8_e4m3fn)
    dn_inv_gs = (torch.rand(E, 1, 1) * 0.05 + 0.01)

    lut = _get_nvfp4_byte_lut(torch.device("cpu"), torch.float32)
    w_gu_deq = _dequant_nvfp4_3d(gu_packed, gu_scale, gu_inv_gs, lut)
    w_dn_deq = _dequant_nvfp4_3d(dn_packed, dn_scale, dn_inv_gs, lut)

    # Check bit-exactness against explicit manual formula
    e2m1 = torch.tensor(_NVFP4_E2M1_VALUES, dtype=torch.float32)
    manual_gate = e2m1[nib_gu[:, :I, :]] * gu_scale[:, :I, :].float().repeat_interleave(16, dim=-1) * gu_inv_gs[:, 0, :, :]
    assert torch.max(torch.abs(w_gu_deq[:, :I, :] - manual_gate)).item() < 1e-6

    # Copy exact dequantized weights into reference MoE & compare against NVFP4 module
    moe_nv_ref = MiniGigaChat4MoE(cfg)
    with torch.no_grad():
        for i, e in enumerate(moe_nv_ref.experts):
            e.gate_proj.weight.copy_(w_gu_deq[i, :I])
            e.up_proj.weight.copy_(w_gu_deq[i, I:])
            e.down_proj.weight.copy_(w_dn_deq[i])
    for p in moe_nv_ref.parameters():
        p.requires_grad_(False)

    moe_nv = copy.deepcopy(moe_nv_ref)
    moe_nv.experts = torch.nn.ModuleList()
    _enable_nvfp4_moe_on_module(moe_nv, gu_packed, gu_scale, gu_inv_gs, dn_packed, dn_scale, dn_inv_gs, swiglu_limit=10.0)

    x1 = (torch.randn(8, D) * 3.0).requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = moe_nv_ref.moe(x1, topk_idx[:8], topk_w[:8])
    y2 = moe_nv.moe(x2, topk_idx[:8], topk_w[:8])
    assert torch.max(torch.abs(y1 - y2)).item() < 1e-5
    gw = torch.randn_like(y1)
    (y1 * gw).sum().backward()
    (y2 * gw).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, rtol=1e-5, atol=1e-5)

    # 3. Verify enable_compiled_gated_norm preserves exact GigaChat4GatedNorm math & passes _assert_gated_norms_intact
    class _RealStyleGatedNorm(torch.nn.Module):
        def __init__(self, d: int = 32):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(d))
            self.variance_epsilon = 1e-6
            self.layernorm_gating_weight = 2.0
            self.gate_up_projection = torch.nn.Linear(d, 8, bias=False)
            self.gate_down_projection = torch.nn.Linear(8, d, bias=False)

        def forward(self, x):
            dt = x.dtype
            h = x.float()
            h = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon) * self.weight.float()).to(dt)
            gh = torch.nn.functional.linear(h, self.gate_up_projection.weight.to(dt))
            gh = torch.nn.functional.silu(gh.float()).to(dt)
            gh = torch.nn.functional.linear(gh, self.gate_down_projection.weight.to(dt))
            gh = torch.sigmoid(gh.float()).to(dt)
            return (h * self.layernorm_gating_weight * gh).to(dt)

    gn_ref = _RealStyleGatedNorm(32)
    gn_opt = copy.deepcopy(gn_ref)
    assert enable_compiled_gated_norm(gn_opt) == 1
    _assert_gated_norms_intact(gn_opt)
    x_gn = torch.randn(2, 5, 32)
    assert torch.max(torch.abs(gn_ref(x_gn) - gn_opt(x_gn))).item() < 1e-6


def _make_mini_v2_pair(
    seed: int = 42,
    grad_checkpoint: bool = True,
    loop_cd_omega: float = 0.0,
    fast_moe_dispatch: bool = True,
) -> tuple[MiniGigaChat4ForCausalLM, LoopedGigaChat4]:
    torch.manual_seed(seed)
    mcfg = MiniGigaChat4Config(
        vocab_size=256,
        hidden_size=48,
        intermediate_size=96,
        moe_intermediate_size=24,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=6,
        kv_lora_rank=12,
        q_lora_rank=24,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
        qk_head_dim=16,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        full_attention_layers=[3, 7, 11],
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        index_n_heads=4,
        index_head_dim=8,
        index_topk=8,
    )
    stock = MiniGigaChat4ForCausalLM(mcfg)
    stock.eval()
    base_copy = copy.deepcopy(stock)

    lcfg = GigaChat4LoopConfig.v2_preset(
        core_start=4,
        core_end=8,
        num_passes=3,
        mixer_rank=16,
        entry_rank=16,
        lora_rank=4,
        lora_alpha=8.0,
        router_lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=4,
        depth_attn_rank=12,
        mhc_num_streams=2,
        pass_specific_lora_rank=2,
        enable_dflash_bridges=True,
        dflash_bridge_rank=8,
        dflash_tap_layers=(1, 4, 7, 10),
        grad_checkpoint=grad_checkpoint,
        max_passes=6,
        loop_cd_omega=loop_cd_omega,
        think_start_id=250,
        think_end_id=251,
    )
    looped = LoopedGigaChat4(base_copy, lcfg, fast_moe_dispatch=fast_moe_dispatch)
    return stock, looped


def test_gate_f7_v2_arch_exact_step0_identity_birkhoff_and_grad_parity(tmp_path: Path) -> None:
    """Gate 7: Full v2 arch (Adaptive SwiGLU, DepthAttnRes, mHC Sinkhorn, Pass-LoRA, Router STE/Bias)."""
    import json
    from looped_gigachat4.modules import sinkhorn_knopp

    # 1. Birkhoff Polytope verification (row sums == 1, col sums == 1, spectral norm <= 1)
    for k in (2, 4):
        mat = sinkhorn_knopp(torch.randn(k, k) * 3.0, n_iters=25)
        assert (mat > 0).all()
        assert torch.allclose(mat.sum(dim=-1), torch.ones(k), atol=1e-4)
        assert torch.allclose(mat.sum(dim=-2), torch.ones(k), atol=1e-4)
        sv_max = float(torch.linalg.svdvals(mat).max().item())
        assert sv_max <= 1.0 + 1e-4, f"Expected spectral norm <= 1, got {sv_max}"

    # 2. Exact Step-0 bit-tight identity across T=1,2,3,4 past index_topk=8
    ids = torch.randint(3, 240, (1, 18), dtype=torch.long)
    stock_ex, looped_ex = _make_mini_v2_pair(seed=41, fast_moe_dispatch=False)
    looped_ex.eval()
    with torch.no_grad():
        ref_logits = stock_ex(ids).logits
        for T in (1, 2, 3, 4):
            got = looped_ex(ids, num_passes=T)
            diff = torch.max(torch.abs(ref_logits - got)).item()
            assert diff < 1e-6, f"v2 Step-0 identity violated at T={T}: max |dlogit|={diff}"

    # 3. 1-to-1 trainable param mapping + zero dead params + grad_ckpt parity + save/load v2
    _, m_full = _make_mini_v2_pair(seed=43, grad_checkpoint=False)
    _perturb_all_adapters(m_full, scale=0.05, seed=77)
    canon = m_full.canonical_trainable_params()
    mod_t = [p for p in m_full.parameters() if p.requires_grad]
    assert len(canon) == len(mod_t) and {id(p) for p in canon.values()} == {id(p) for p in mod_t}

    m_ckpt = copy.deepcopy(m_full)
    m_ckpt.cfg.grad_checkpoint = True

    targets = ids[:, 6:]
    ce_slice = slice(5, -1)
    weights = pass_weights(3, final_only=False)
    active = [p for p, w in enumerate(weights) if w > 0.0]

    taps = (1, 4, 7, 10)
    with torch.no_grad():
        _, s0_ref, stem_ref, aux_ref = m_full.compute_stem(ids, capture_layers=taps)
        _, coda_ref = m_full.head_from_core(
            s0_ref, aux_ref, ablate_coda_lora=True, apply_bridge=False, logit_slice=ce_slice, skip_lm_head=True, capture_layers=taps
        )
        ref_taps = {**stem_ref, **coda_ref}

    for m in (m_full, m_ckpt):
        m.train()
        m.zero_grad()
        anchor, s0, stem_c, aux = m.compute_stem(ids, capture_layers=taps, capture_router_stats=True)
        heads, cur_taps = m.forward_from_stem(
            anchor, s0, aux, num_passes=3, deep_supervision=True, decode_passes=active,
            logit_slice=ce_slice, skip_lm_head=True, capture_layers=taps, stem_captured=stem_c,
            capture_router_stats=True, keep_router_probs_grad=True,
        )
        loss = sum(weights[p] * m.chunked_lm_ce_loss(heads[p], targets, chunk_size=4) for p in active)
        loss = loss + 0.05 * dflash_tap_alignment_loss(cur_taps, ref_taps, taps, core_start=4)
        loss.backward()

    for k, p_f in m_full.canonical_trainable_params().items():
        p_c = m_ckpt.canonical_trainable_params()[k]
        assert p_f.grad is not None and p_c.grad is not None, f"Missing grad for v2 param {k}"
        assert torch.isfinite(p_f.grad).all() and torch.isfinite(p_c.grad).all()
        assert p_f.grad.abs().max().item() > 0.0, f"Zero grad on v2 param {k}"
        assert torch.max(torch.abs(p_f.grad - p_c.grad)).item() < 1e-4, f"v2 grad_ckpt mismatch on {k}"

    ckpt = tmp_path / "v2_adapter.safetensors"
    m_full.save_adapters(ckpt)
    meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["version"] == 2
    _, m_re = _make_mini_v2_pair(seed=43, grad_checkpoint=False)
    m_re.load_adapters(ckpt, strict=True)
    m_full.eval()
    m_re.eval()
    with torch.no_grad():
        assert torch.max(torch.abs(m_full(ids, num_passes=3) - m_re(ids, num_passes=3))).item() == 0.0


def test_gate_f8_moe_router_ste_all_experts_grad_and_diversity_loss() -> None:
    """Gate 8: STE router keeps bit-exact forward while routing gradients to ALL E experts + diversity loss."""
    from looped_gigachat4.losses import router_pass_diversity_loss
    from looped_gigachat4.mini_gigachat4 import MiniGigaChat4Config, MiniGigaChat4TopkRouter
    from looped_gigachat4.modules import LoopedRouterWrapper, compute_router_jaccard

    torch.manual_seed(99)
    cfg = MiniGigaChat4Config(hidden_size=32, n_routed_experts=6, num_experts_per_tok=2)
    base_r = MiniGigaChat4TopkRouter(cfg)

    r_no_ste = LoopedRouterWrapper(copy.deepcopy(base_r), 32, 6, rank=4, max_extra_passes=4, use_ste=False, use_pass_bias=True)
    r_ste = copy.deepcopy(r_no_ste)
    r_ste.use_ste = True
    with torch.no_grad():
        r_no_ste.lora_b.normal_(0.0, 0.05)
        r_ste.lora_b.copy_(r_no_ste.lora_b)

    r_no_ste.train()
    r_ste.train()
    r_no_ste.set_pass_context(0, 1)
    r_ste.set_pass_context(0, 1)

    # Single token chooses exactly 2 of 6 experts -> 4 experts are unselected!
    x = torch.randn(1, 1, 32)
    idx_a, w_a = r_no_ste(x)
    idx_b, w_b = r_ste(x)
    assert torch.equal(idx_a, idx_b)
    assert torch.max(torch.abs(w_a - w_b)).item() == 0.0, "STE changed forward topk_weights!"

    # Backprop arbitrary loss on selected weights
    target_w = torch.tensor([[1.0, -0.5]])
    (w_a * target_w).sum().backward()
    (w_b * target_w).sum().backward()

    selected = set(idx_a[0].tolist())
    unselected = [e for e in range(6) if e not in selected]
    # Without STE, unselected expert rows of lora_b get strictly 0 gradient
    for e in unselected:
        assert r_no_ste.lora_b.grad[e].abs().max().item() == 0.0
    # With STE, ALL unselected expert rows receive non-zero softmax competition gradients!
    for e in unselected:
        assert r_ste.lora_b.grad[e].abs().max().item() > 0.0, f"STE failed to send grad to unselected expert {e}"

    # Verify Jaccard overlap math
    j_same = compute_router_jaccard(torch.tensor([[0, 1]]), torch.tensor([[1, 0]]))
    j_half = compute_router_jaccard(torch.tensor([[0, 1]]), torch.tensor([[1, 2]]))
    j_none = compute_router_jaccard(torch.tensor([[0, 1]]), torch.tensor([[2, 3]]))
    assert abs(j_same.item() - 1.0) < 1e-6
    assert abs(j_half.item() - (1.0 / 3.0)) < 1e-6
    assert abs(j_none.item() - 0.0) < 1e-6

    # Verify router_pass_diversity_loss works identically under grad_checkpoint=True & False
    _, m_div = _make_mini_v2_pair(seed=51, grad_checkpoint=True)
    _perturb_all_adapters(m_div, scale=0.05, seed=11)
    m_div.train()
    ids = torch.randint(3, 240, (1, 14), dtype=torch.long)
    anchor, s0, _, aux = m_div.compute_stem(ids, capture_router_stats=True)
    _ = m_div.forward_from_stem(anchor, s0, aux, num_passes=3, capture_router_stats=True, keep_router_probs_grad=True)
    rt = m_div.last_router_telemetry
    assert rt["mean_jaccard"] is not None and 0.0 <= rt["mean_jaccard"] <= 1.0
    div_l = router_pass_diversity_loss(rt["pass0_probs"], rt["extra_pass_probs"], target_cos=0.1)
    assert div_l.requires_grad and div_l.item() > 0.0
    div_l.backward()
    assert any("mlp.gate" in k and p.grad is not None and p.grad.abs().max() > 0 for k, p in m_div.canonical_trainable_params().items())


def test_gate_f9_error_gated_kl_monotonic_margin_and_truncated_bptt() -> None:
    """Gate 9: Error-Gated KL weighting, Monotonic Pass-Margin loss, and Truncated BPTT."""
    from looped_gigachat4.losses import (
        compute_error_gated_kl_weights,
        monotonic_pass_margin_loss,
    )

    # 1. Error-Gated KL weights decay on high-CE tokens and anchor easy low-CE tokens
    ce_tok = torch.tensor([[0.05, 0.2, 2.0, 6.0]])
    w = compute_error_gated_kl_weights(ce_tok, alpha=1.0, min_weight=0.05)
    assert w[0, 0] > 0.90 and w[0, 3] <= 0.051
    assert w[0, 0] > w[0, 1] > w[0, 2] > w[0, 3]

    # Verify extract_topk_teacher_chunked(..., return_token_ce=True) + weighted chunked_sparse_kl_loss
    torch.manual_seed(7)
    proj = torch.nn.Linear(16, 32, bias=False)
    h_ref = torch.randn(1, 8, 16)
    h_stu = (h_ref + 0.3 * torch.randn_like(h_ref)).requires_grad_(True)
    t_ids = torch.randint(0, 32, (1, 8))
    ref_idx, ref_lp, ref_stop, ref_ce = extract_topk_teacher_chunked(
        proj, h_ref, k=16, chunk_size=4, stop_token_id=31, targets=t_ids, return_token_ce=True
    )
    assert ref_ce is not None and ref_ce.shape == (1, 8) and (ref_ce >= 0).all()
    tok_w = compute_error_gated_kl_weights(ref_ce, alpha=1.0)
    kl_unw = chunked_sparse_kl_loss(proj, h_stu, ref_idx, ref_lp, chunk_size=4, stop_token_id=31, ref_stop_lp=ref_stop, lam_stop=0.5, use_checkpoint=False)
    kl_w = chunked_sparse_kl_loss(proj, h_stu, ref_idx, ref_lp, chunk_size=4, stop_token_id=31, ref_stop_lp=ref_stop, lam_stop=0.5, token_weights=tok_w, use_checkpoint=False)
    assert kl_w.item() <= kl_unw.item() + 1e-5
    kl_w.backward()
    assert h_stu.grad is not None and h_stu.grad.abs().max().item() > 0.0

    # 2. Monotonic Pass-Margin Loss
    ce0 = torch.tensor(2.0)
    ce1 = torch.tensor(1.9, requires_grad=True)
    ce2_worse = torch.tensor(2.1, requires_grad=True)
    l_bad = monotonic_pass_margin_loss([ce1, ce2_worse], ref_ce0=ce0, margin=0.05)
    assert l_bad.item() > 0.0
    l_bad.backward()
    assert ce2_worse.grad is not None and ce2_worse.grad.item() > 0.0

    ce1_ok = torch.tensor(1.5, requires_grad=True)
    ce2_ok = torch.tensor(1.2, requires_grad=True)
    l_good = monotonic_pass_margin_loss([ce1_ok, ce2_ok], ref_ce0=ce0, margin=0.05)
    assert l_good.item() == 0.0

    # 3. Truncated BPTT matches full forward outputs and backprops cleanly at T=4
    _, m_tb = _make_mini_v2_pair(seed=61, grad_checkpoint=True)
    _perturb_all_adapters(m_tb, scale=0.04, seed=19)
    ids = torch.randint(3, 240, (1, 14), dtype=torch.long)
    m_tb.eval()
    with torch.no_grad():
        anchor, s0, _, aux = m_tb.compute_stem(ids)
        out_full = m_tb.forward_from_stem(anchor, s0, aux, num_passes=4, truncate_bptt_passes=0)
        out_trunc = m_tb.forward_from_stem(anchor, s0, aux, num_passes=4, truncate_bptt_passes=1)
    assert torch.max(torch.abs(out_full - out_trunc)).item() == 0.0

    m_tb.train()
    m_tb.zero_grad()
    h_tb = m_tb.forward_from_stem(anchor, s0, aux, num_passes=4, logit_slice=slice(4, -1), skip_lm_head=True, truncate_bptt_passes=1)
    loss_tb = m_tb.chunked_lm_ce_loss(h_tb, ids[:, 5:], chunk_size=4)
    loss_tb.backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in m_tb.canonical_trainable_params().values())


def test_gate_f10_loopspec_exact_parity_and_adaptive_loopcd() -> None:
    """Gate 10: LoopSpec (T=1 draft -> T=3 parallel verify) matches standard T=3 token-for-token + Adaptive LoopCD."""
    from looped_gigachat4.modules import apply_loop_cd_hidden

    # 1. Adaptive LoopCD-Hidden suppresses settled zero-velocity tokens while extrapolating active tokens
    m_ref = torch.ones(1, 2, 16)
    m_fin = m_ref.clone()
    alt = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(16)])
    m_fin[0, 0] = m_ref[0, 0] + 1e-3 * alt  # settled token (velocity ~ 0)
    m_fin[0, 1] = m_ref[0, 1] + 0.5 * alt   # active non-collinear reasoning token
    out_static = apply_loop_cd_hidden(m_fin, m_ref, omega=0.2, adaptive=False)
    out_adapt = apply_loop_cd_hidden(m_fin, m_ref, omega=0.2, adaptive=True, vel_scale=0.15)
    assert torch.linalg.norm(out_adapt[0, 0] - m_fin[0, 0]) < torch.linalg.norm(out_static[0, 0] - m_fin[0, 0])
    assert torch.linalg.norm(out_adapt[0, 1] - m_fin[0, 1]) > 0.05

    # 2. Greedy LoopSpec exact parity vs standard T=3 decode past index_topk=8 with <think>...</think> + Adaptive LoopCD
    # Use fast_moe_dispatch=False for deterministic summation order across MKL/OpenBLAS/AVX-512 CPUs,
    # and test BOTH mild perturbation (exercises accept + bonus token path!) and stronger perturbation (rollback path).
    for perturb_scale in (0.008, 0.05):
        _, looped = _make_mini_v2_pair(seed=73, grad_checkpoint=False, loop_cd_omega=0.15, fast_moe_dispatch=False)
        _perturb_all_adapters(looped, scale=perturb_scale, seed=31)
        looped.eval()

        prompt = torch.tensor([[1, 12, 250, 20, 31, 42, 53, 64, 75, 86]], dtype=torch.long)  # S=10 > index_topk=8
        std_ids, std_fin = looped.generate_tokens(
            prompt, max_new_tokens=10, num_passes=3, temperature=0.0, loop_cd_omega=0.15, loop_cd_adaptive=True
        )
        ls_ids, ls_fin, ls_stats = looped.generate_tokens_loopspec(
            prompt, max_new_tokens=10, num_passes=3, draft_passes=1, draft_k=4,
            temperature=0.0, loop_cd_omega=0.15, loop_cd_adaptive=True,
        )
        assert std_fin == ls_fin
        assert torch.equal(std_ids, ls_ids), f"LoopSpec greedy mismatch (scale={perturb_scale})!\nstd={std_ids.tolist()}\nls ={ls_ids.tolist()}"
        assert ls_stats["verify_calls"] > 0 and ls_stats["drafted"] > 0
        if perturb_scale <= 0.01:
            assert ls_stats["accepted"] > 0, f"Expected accepted draft tokens on mild perturbation, got {ls_stats}"

    # 3. Sampling LoopSpec executes cleanly end-to-end
    torch.manual_seed(7)
    s_ids, s_fin, s_stats = looped.generate_tokens_loopspec(
        prompt, max_new_tokens=10, num_passes=3, draft_passes=1, draft_k=3,
        temperature=0.8, top_p=0.9, loop_cd_omega=0.15, loop_cd_adaptive=True,
    )
    assert s_ids.shape[1] > prompt.shape[1] and s_fin in ("stop", "length") and s_stats["verify_calls"] > 0


def test_gate_f11_decoupled_halting_head_and_lazy_batch_adaptive_decode(tmp_path: Path) -> None:
    """Gate 11: Post-hoc frozen-adapter HaltingHead training, save/load, and adaptive decode boundary parity."""
    from looped_gigachat4.modules import HaltingHead
    from scripts.train_halting import train_halting_head

    _, looped = _make_mini_v2_pair(seed=83, grad_checkpoint=False, loop_cd_omega=0.15)
    _perturb_all_adapters(looped, scale=0.06, seed=41)

    # Snapshot adapter params BEFORE halting training to prove 100% frozen adapter (zero readout entanglement)
    adapter_before = {k: p.detach().clone() for k, p in looped.canonical_trainable_params().items()}

    seqs = [
        (torch.randint(3, 240, (1, 16), dtype=torch.long), slice(6, 15))
        for _ in range(3)
    ]
    head = HaltingHead(hidden_size=looped.hidden_size, proj_rank=16, mlp_dim=32)
    metrics = train_halting_head(looped, head, seqs, num_passes=3, steps=18, lr=3e-3, seed=42)
    assert metrics["final_loss"] < metrics["initial_loss"], f"Expected HaltingHead loss descent, got {metrics}"

    # Verify adapter weights were NOT modified by even 1 bit
    for k, p in looped.canonical_trainable_params().items():
        assert torch.equal(p.detach(), adapter_before[k]), f"Adapter param {k} mutated during post-hoc halting!"

    # Save/load round-trip parity
    h_path = tmp_path / "halting_head.safetensors"
    head.save_checkpoint(h_path)
    head_re = HaltingHead.load_checkpoint(h_path)
    x1, x2 = torch.randn(1, 5, looped.hidden_size), torch.randn(1, 5, looped.hidden_size)
    ent = torch.rand(1, 5)
    assert torch.max(torch.abs(head(x1, x2, ent) - head_re(x1, x2, ent))).item() == 0.0

    # Adaptive decode exact boundary parity (past index_topk=8 with <think> + LoopCD)
    prompt = torch.tensor([[1, 12, 250, 20, 31, 42, 53, 64, 75, 86]], dtype=torch.long)
    ref_t1, fin_t1 = looped.generate_tokens(prompt, max_new_tokens=10, num_passes=1, temperature=0.0)
    ref_t3, fin_t3 = looped.generate_tokens(
        prompt, max_new_tokens=10, num_passes=3, temperature=0.0, loop_cd_omega=0.15, loop_cd_adaptive=True
    )

    # Boundary A: halt_threshold <= 0.0 => 100% token-identical to T=1, 0 deep forward calls!
    ad_t1, ad_fin1, st_t1 = looped.generate_tokens_adaptive(
        prompt, max_new_tokens=10, max_passes=3, temperature=0.0,
        loop_cd_omega=0.15, loop_cd_adaptive=True, halting_head=head_re, halt_threshold=0.0,
    )
    assert ad_fin1 == fin_t1 and torch.equal(ad_t1, ref_t1)
    assert st_t1["t1_exit_rate"] == 1.0 and st_t1["deep_forward_calls"] == 0

    # Boundary B: halt_threshold > 1.0 => 100% token-identical to T=3!
    ad_t3, ad_fin3, st_t3 = looped.generate_tokens_adaptive(
        prompt, max_new_tokens=10, max_passes=3, temperature=0.0,
        loop_cd_omega=0.15, loop_cd_adaptive=True, halting_head=head_re, halt_threshold=1.5,
    )
    assert ad_fin3 == fin_t3 and torch.equal(ad_t3, ref_t3)
    assert st_t3["t1_exit_rate"] == 0.0 and st_t3["deep_exits"] == 10

    # Mixed mode (both HaltingHead AND training-free Router-Entropy early exit) with lazy-batch catch-up
    ad_mix, fin_mix, st_mix = looped.generate_tokens_adaptive(
        prompt, max_new_tokens=10, max_passes=3, temperature=0.0,
        loop_cd_omega=0.15, loop_cd_adaptive=True, halting_head=head_re, halt_threshold=0.50,
    )
    assert ad_mix.shape == ref_t3.shape and fin_mix in ("stop", "length")
    assert st_mix["t1_exits"] + st_mix["deep_exits"] == 10

    ad_ent, fin_ent, st_ent = looped.generate_tokens_adaptive(
        prompt, max_new_tokens=10, max_passes=3, temperature=0.0,
        loop_cd_omega=0.15, loop_cd_adaptive=True, halting_head=None, router_entropy_threshold=0.985,
    )
    assert ad_ent.shape == ref_t3.shape and fin_ent in ("stop", "length")
    assert st_ent["t1_exits"] + st_ent["deep_exits"] == 10


def test_gate_f12_frontier_mining_and_cot_compression_rlvr() -> None:
    """Gate 12: Stage 2 RLVR Loop-Leverage-Frontier filter & CoT-Compression reward."""
    from scripts.train_stage2_rlvr import compute_rloo_advantages, is_in_loop_leverage_frontier

    # Frontier filter keeps medium-hard problems and skips trivial 100% T=1 solves
    assert is_in_loop_leverage_frontier(0.25, min_pass=0.0, max_pass=0.75)
    assert is_in_loop_leverage_frontier(0.50, min_pass=0.1, max_pass=0.75)
    assert not is_in_loop_leverage_frontier(1.0, min_pass=0.0, max_pass=0.75)
    assert not is_in_loop_leverage_frontier(0.0, min_pass=0.1, max_pass=0.75)

    # CoT-Compression rewards shorter PASSING <think> while NEVER rewarding failing short <think>
    grp = [
        {"T": 3, "passed": True, "finish_reason": "stop", "think_chars": 500, "require_think": True},   # 50% shorter than T=1!
        {"T": 3, "passed": True, "finish_reason": "stop", "think_chars": 1000, "require_think": True},  # same length as T=1
        {"T": 2, "passed": False, "finish_reason": "stop", "think_chars": 220, "require_think": True},  # short & failed -> penalized!
    ]
    compute_rloo_advantages(
        grp,
        t1_passed=True,
        t1_pass_rate=0.25,
        t1_think_chars=1000,
        cot_compression_weight=0.15,
        cot_min_chars=200,
    )
    assert grp[0]["reward"] > grp[1]["reward"] + 0.10, f"Expected compression bonus on grp[0], got {grp}"
    assert grp[2]["reward"] < 0.0, f"Expected negative reward on short failed rollout, got {grp[2]}"
    assert grp[0]["advantage"] > grp[1]["advantage"] > grp[2]["advantage"]


def test_gate_f13_audit_regression_guards() -> None:
    """Gate 13: Regression guards from full code audit (GDN multi-token conv, sglang v2 guard, LR groups, adaptive max_new=0)."""
    import torch.nn.functional as F
    from looped_gigachat4.model import _patch_gdn_multitoken_conv_update
    from scripts.train_stage1 import _build_optimizer
    from sglang_looped_gigachat4.modeling_looped_gigachat4 import LoopedGigaChat4RuntimeAdapter

    # 1. _patch_gdn_multitoken_conv_update: seq_len==1 hits fast kernel; seq_len>4 matches 1-by-1 exact state & output!
    calls = {"fast": 0}

    def _mock_cuda_conv_update(x, state, w, bias=None, activation=None):
        if x.shape[-1] > 1:
            raise RuntimeError("CUDA causal_conv1d_update does not support seqlen > 1!")
        calls["fast"] += 1
        comb = torch.cat([state, x], dim=-1)
        state.copy_(comb[:, :, -state.shape[-1] :])
        out = F.conv1d(comb, w.unsqueeze(1), bias, padding=0, groups=x.shape[1])[:, :, -1:]
        return F.silu(out) if activation in ("silu", "swish", None) else out

    class _MockGDN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.causal_conv1d_update = _mock_cuda_conv_update

    gdn = _MockGDN()
    assert _patch_gdn_multitoken_conv_update(gdn)
    torch.manual_seed(5)
    D, K = 8, 4
    w = torch.randn(D, K)
    st_seq = torch.randn(1, D, K)
    st_blk = st_seq.clone()
    x_blk = torch.randn(1, D, 7)  # seq_len=7 > K=4 (would crash CUDA kernel without patch!)

    # Reference 1-by-1 single-token calls (each hits fast path)
    outs_1 = []
    for t in range(7):
        outs_1.append(gdn.causal_conv1d_update(x_blk[:, :, t : t + 1], st_seq, w, None, "silu"))
    ref_out = torch.cat(outs_1, dim=-1)
    assert calls["fast"] == 7

    # Multi-token block call must NOT crash and must match 1-by-1 output & final conv_state bit-tightly!
    blk_out = gdn.causal_conv1d_update(x_blk, st_blk, w, None, "silu")
    assert calls["fast"] == 7  # bypassed single-token CUDA kernel
    assert torch.max(torch.abs(ref_out - blk_out)).item() < 1e-5
    assert torch.max(torch.abs(st_seq - st_blk)).item() < 1e-6

    # 2. Optimizer LR groups place pass_router_bias / rem_router_bias in lora_nowd (lora_lr, wd=0.0)
    _, v2_model = _make_mini_v2_pair(seed=91, grad_checkpoint=False)
    opt, _ = _build_optimizer(v2_model, lr=1e-4, lora_lr=3e-5, weight_decay=0.01)
    by_name = {pg["name"]: pg for pg in opt.param_groups}
    lora_nowd_ids = {id(p) for p in by_name["lora_nowd"]["params"]}
    for k, p in v2_model.canonical_trainable_params().items():
        if "router_bias" in k:
            assert id(p) in lora_nowd_ids, f"{k} must be in lora_nowd group (lora_lr, wd=0)!"

    # 3. generate_tokens_adaptive(max_new_tokens=0) returns prompt cleanly
    prompt = torch.tensor([[1, 10, 20, 30]], dtype=torch.long)
    out0, fin0, st0 = v2_model.generate_tokens_adaptive(prompt, max_new_tokens=0, max_passes=3)
    assert torch.equal(out0, prompt) and fin0 == "length" and st0["deep_forward_calls"] == 0

    # 4. SGLang pre-folded v1 runtime rejects v2 configs cleanly instead of silent corruption
    with pytest.raises(NotImplementedError, match="v1 linear"):
        LoopedGigaChat4RuntimeAdapter(v2_model.cfg, {}, num_passes=3)

    # 5. Left-padded batch attention_mask produces finite logits & loss (no softmax(-inf) NaN!)
    v2_model.train()
    ids_pad = torch.randint(3, 240, (2, 12), dtype=torch.long)
    mask_lpad = torch.ones_like(ids_pad)
    mask_lpad[1, :3] = 0  # left-padded query rows 0..2
    a_p, s0_p, _, aux_p = v2_model.compute_stem(ids_pad, attention_mask=mask_lpad)
    h_p = v2_model.forward_from_stem(a_p, s0_p, aux_p, num_passes=3, logit_slice=slice(4, -1), skip_lm_head=True)
    loss_p = v2_model.chunked_lm_ce_loss(h_p, ids_pad[:, 5:], chunk_size=4)
    assert torch.isfinite(loss_p), f"Left-padded batch produced non-finite loss: {loss_p}"
    loss_p.backward()

    # 6. List eos_token_id + batch_size>1 guard across all 3 decode methods
    v2_model.eval()
    v2_model.config.eos_token_id = [2, 255]
    p1 = torch.tensor([[1, 10, 20, 30]], dtype=torch.long)
    g1, _ = v2_model.generate_tokens(p1, max_new_tokens=3, num_passes=3)
    g2, _, _ = v2_model.generate_tokens_loopspec(p1, max_new_tokens=3, num_passes=3, draft_k=2)
    g3, _, _ = v2_model.generate_tokens_adaptive(p1, max_new_tokens=3, max_passes=3, halt_threshold=1.5)
    assert torch.equal(g1, g2) and torch.equal(g1, g3)
    with pytest.raises(ValueError, match="shape \\[1, S\\]"):
        v2_model.generate_tokens(ids_pad, max_new_tokens=2, num_passes=2)

    # 7. KodCode parameterized pytest test runs cleanly in grade_python_completion
    from scripts.train_stage2_rlvr import grade_python_completion

    p_raw = "<think>Handle all cases.</think>\n\n```python\ndef sq(x):\n    return x * x\n```"
    p_test = "import pytest\nfrom solution import sq\n@pytest.mark.parametrize('x,y', [(2,4),(3,9)])\ndef test_sq(x, y):\n    assert sq(x) == y\n"
    ok_p, r_p, _ = grade_python_completion(p_raw, p_test, require_think=True, harness="kodcode")
    assert ok_p and r_p == "ok"

    # 8. GigaChat4 chatml v5 terminator (<|message_sep|>\n\n = 128001) auto-included in EOS set & stripped by grader
    from types import SimpleNamespace
    from looped_gigachat4.config import GIGACHAT4_MESSAGE_SEP_ID

    gc4_cfg = SimpleNamespace(model_type="gigachat4", vocab_size=128256, eos_token_id=2)
    eos_gc4 = LoopedGigaChat4._resolve_eos_ids(None, gc4_cfg)
    assert 2 in eos_gc4 and GIGACHAT4_MESSAGE_SEP_ID in eos_gc4
    mini_cfg = SimpleNamespace(model_type="gigachat4", vocab_size=256, eos_token_id=2)
    assert LoopedGigaChat4._resolve_eos_ids(None, mini_cfg) == {2}
    raw_fenceless = "<think>Compute square.</think>\n\ndef sq(x):\n    return x * x\n<|message_sep|>\n\n"
    ok_f, r_f, _ = grade_python_completion(raw_fenceless, "assert sq(5) == 25\n", require_think=True)
    assert ok_f and r_f == "ok"

    # 9. Sparse active-expert NVFP4 decode path (N=1 & N=5, 32 experts) matches full 32-expert NVFP4 exact reference!
    from looped_gigachat4.model import (
        _FrozenNVFP4GroupedSwiGLUMoEFn,
        _dispatch_grouped_tokens,
        _enable_nvfp4_moe_on_module,
    )

    torch.manual_seed(17)
    n_exp, hidden, inter, top_k = 32, 32, 16, 4
    gu_p = torch.randint(0, 256, (n_exp, inter * 2, hidden // 2), dtype=torch.uint8)
    gu_s = torch.rand(n_exp, inter * 2, hidden // 16, dtype=torch.float32) * 0.1
    gu_g = torch.ones(n_exp, 2, 1, 1, dtype=torch.float32)
    dn_p = torch.randint(0, 256, (n_exp, hidden, inter // 2), dtype=torch.uint8)
    dn_s = torch.rand(n_exp, hidden, inter // 16, dtype=torch.float32) * 0.1
    dn_g = torch.ones(n_exp, 1, 1, dtype=torch.float32)

    class _DummyMoE(torch.nn.Module):
        def moe(self, h, idx, w):
            raise NotImplementedError

    dm = _DummyMoE()
    _enable_nvfp4_moe_on_module(dm, gu_p, gu_s, gu_g, dn_p, dn_s, dn_g, swiglu_limit=10.0)
    for n_tok in (1, 5):
        h_in = torch.randn(n_tok, hidden, dtype=torch.float32)
        idx = torch.stack([torch.randperm(n_exp)[:top_k] for _ in range(n_tok)], dim=0)
        wts = torch.softmax(torch.randn(n_tok, top_k), dim=-1)
        got_sparse = dm.moe(h_in, idx, wts)
        # Reference full-expert NVFP4 path (requires_grad forces full path!)
        x_s, s_tok, s_w, offs = _dispatch_grouped_tokens(h_in, idx, wts, n_exp)
        out_s = _FrozenNVFP4GroupedSwiGLUMoEFn.apply(x_s, gu_p, gu_s, gu_g, dn_p, dn_s, dn_g, offs, 10.0)
        ref_full = torch.zeros_like(h_in)
        ref_full.index_add_(0, s_tok, out_s * s_w.unsqueeze(-1))
        assert torch.max(torch.abs(got_sparse - ref_full)).item() < 1e-5, f"Sparse NVFP4 decode mismatch at N={n_tok}"

    # 10. Unweighted calibrated HaltingHead training reaches high p0_halt_rate when T=1 == T=3 (no pos_weight bias!)
    from looped_gigachat4.modules import HaltingHead
    from scripts.train_halting import train_halting_head

    _, m_id = _make_mini_v2_pair(seed=101, grad_checkpoint=False)  # Step-0 identity: T=1 == T=3 100%!
    cal_head = HaltingHead(hidden_size=48, proj_rank=16, mlp_dim=32)
    cal_seqs = [(torch.randint(3, 240, (1, 20), dtype=torch.long), slice(4, 19)) for _ in range(4)]
    m_cal = train_halting_head(m_id, cal_head, cal_seqs, num_passes=3, steps=25, lr=5e-3, chunk_size=16, threshold=0.70, seed=7)
    assert m_cal["final_p0_halt_rate"] >= 0.85, f"Expected calibrated p0_halt_rate >= 0.85 on identity model, got {m_cal}"


def test_gate_f14_batched_decode_dsa_fastpath_and_v3_dataset_filters() -> None:
    """Gate 14: Bit-exact DSA kv_len<=topk fast path, zero-padding generate_tokens_batch parity, and v3 dataset filters."""
    from looped_gigachat4.data import build_latent_tasks, encode_supervised
    from scripts.build_dataset_v3 import _norm_key, extract_swesmith_patch_turn, is_bloated_reasoning

    # 1. DSA fast-path (kv_len <= index_topk=8) AND transition past kv_len > 8 matches stock bit-tightly!
    stock, looped = _make_mini_v2_pair(seed=113, fast_moe_dispatch=False)
    looped.eval()
    ids_short = torch.randint(3, 240, (1, 6), dtype=torch.long)  # <= index_topk=8
    ids_long = torch.randint(3, 240, (1, 16), dtype=torch.long)  # > index_topk=8
    with torch.no_grad():
        assert torch.max(torch.abs(stock(ids_short).logits - looped(ids_short, num_passes=3))).item() < 1e-6
        assert torch.max(torch.abs(stock(ids_long).logits - looped(ids_long, num_passes=3))).item() < 1e-6

    # 2. generate_tokens_batch (B=3, greedy & crossing index_topk=8!) is 100% token-identical to generate_tokens
    _perturb_all_adapters(looped, scale=0.04, seed=29)
    looped.eval()
    prompt = torch.randint(3, 240, (1, 6), dtype=torch.long)
    ref_ids, ref_fin = looped.generate_tokens(prompt, max_new_tokens=6, num_passes=3, temperature=0.0, loop_cd_omega=0.15)
    ref_gen = ref_ids[0, prompt.shape[1] :].tolist()
    hb_calls: List[Tuple[int, int]] = []
    b_gens, b_fins = looped.generate_tokens_batch(
        prompt,
        num_samples=3,
        max_new_tokens=6,
        num_passes=3,
        temperature=0.0,
        loop_cd_omega=0.15,
        progress_every=3,
        progress_cb=lambda st, act: hb_calls.append((st, act)),
    )
    assert len(b_gens) == 3 and len(hb_calls) >= 1
    for g, f in zip(b_gens, b_fins):
        assert g == ref_gen and f == ref_fin, f"Batched greedy decode mismatch: {g} vs {ref_gen}"

    # Sampling mode produces valid independent sequences & handles per-row EOS stop cleanly
    b_samp, b_sfin = looped.generate_tokens_batch(
        prompt, num_samples=4, max_new_tokens=8, num_passes=2, temperature=0.9, top_p=0.95
    )
    assert len(b_samp) == 4 and all(1 <= len(g) <= 8 for g in b_samp) and len(b_sfin) == 4

    # 3. v3 dataset quality filters (CoT bloat, SWE-smith patch extraction, 4-family latent, pre-tokenized fast path)
    assert not is_bloated_reasoning("Step 1: factor x^2 - 1 = (x-1)(x+1). Wait, check x=1. Done.")
    bloated = ("Wait, let me double check this step carefully. " * 14).strip()
    assert is_bloated_reasoning(bloated)

    fake_swe = [
        {"role": "user", "content": "Issue #42: fix off-by-one bug in parser.py when handling empty lines at EOF. " * 3},
        {"role": "assistant", "content": "Let me explore the repository using find_file and grep to locate parser.py first. " * 3},
        {"role": "tool", "content": "def parse(lines):\n    return lines[:-1]  # drops last valid line when non-empty\n" * 2},
        {"role": "assistant", "content": "<think>The bug is lines[:-1] unconditionally dropping the last line.</think>\n\n```python\ndef parse(lines):\n    return [ln for ln in lines if ln]\n```" * 2},
    ]
    ext = extract_swesmith_patch_turn(fake_swe)
    assert ext is not None
    sw_p, sw_r, sw_a = ext
    assert "Relevant repository context:" in sw_p and "find_file" not in sw_a and "def parse" in sw_a and sw_r

    # Full-text dedup distinguishes templated prompts sharing identical 400-char prefix
    pref = "A" * 450
    assert _norm_key(pref + " case 1") != _norm_key(pref + " case 2")

    # 4-family latent tasks include stack VM & modular chain, and pre-tokenized fast path matches live encoding
    lat = build_latent_tasks(n=8, seed=123)
    assert {"latent_trace", "latent_graph", "latent_stack_vm", "latent_mod_chain"} == {x["task"] for x in lat}

    class _MiniTok:
        chat_template = None

        def encode(self, s: str, add_special_tokens: bool = False):
            return [3 + (sum(ord(c) for c in w) % 240) for w in s.split()]

    mtok = _MiniTok()
    item = dict(lat[2], is_direct=False)
    enc_live = encode_supervised(mtok, item, seq_len=512, enable_thinking=True, drop_truncated=False)
    assert enc_live is not None
    live_ids, live_plen = enc_live
    pre_item = dict(item, input_ids=live_ids[0].tolist(), prompt_len=live_plen)
    enc_fast = encode_supervised(mtok, pre_item, seq_len=512, enable_thinking=True, drop_truncated=False)
    assert enc_fast is not None
    fast_ids, fast_plen = enc_fast
    assert torch.equal(live_ids, fast_ids) and live_plen == fast_plen


def test_gate_f15_inline_ckpt_rdiv_eval_paired_stats_and_code_extract(tmp_path: Path) -> None:
    """Gate 15: Inline checkpoint router-div 0.00e+00 grad parity, eval paired stats, def-block extraction & no extra decode forward."""
    import json

    from looped_gigachat4.losses import router_pass_diversity_loss
    from scripts.eval_looped import _compute_paired_vs_baseline, _load_eval_items
    from scripts.train_stage2_rlvr import extract_python_code

    # 1. Inline single-output checkpoint router-div matches explicit router_pass_diversity_loss bit-for-bit
    _, model = _make_mini_v2_pair(seed=141, grad_checkpoint=True, fast_moe_dispatch=False)
    _perturb_all_adapters(model, scale=0.02, seed=41)
    ids = torch.randint(3, 240, (1, 20), dtype=torch.long)
    inv_micro, lam_rdiv, target_cos = 0.25, 0.05, 0.70

    model.train()
    for p in model.canonical_trainable_params().values():
        p.grad = None
    a1, s1, _, aux1 = model.compute_stem(ids, capture_router_stats=True)
    h1 = model.forward_from_stem(
        a1, s1, aux1, num_passes=4, skip_lm_head=True, capture_router_stats=True, keep_router_probs_grad=True
    )
    rt = model.last_router_telemetry
    rdiv_ref = router_pass_diversity_loss(rt["pass0_probs"], rt["extra_pass_probs"], target_cos=target_cos)
    ce1 = model.chunked_lm_ce_loss(h1[:, :-1, :], ids[:, 1:], chunk_size=16)
    ((ce1 + lam_rdiv * rdiv_ref) * inv_micro).backward()
    grads_ref = {k: p.grad.detach().clone() for k, p in model.canonical_trainable_params().items() if p.grad is not None}

    for p in model.canonical_trainable_params().values():
        p.grad = None
    a2, s2, _, aux2 = model.compute_stem(ids, capture_router_stats=True)
    h2 = model.forward_from_stem(
        a2, s2, aux2, num_passes=4, skip_lm_head=True, capture_router_stats=True, keep_router_probs_grad=False,
        inline_router_div_weight=inv_micro * lam_rdiv, inline_router_div_target_cos=target_cos,
    )
    rdiv_in = model.last_router_telemetry["inline_router_div"]
    ce2 = model.chunked_lm_ce_loss(h2[:, :-1, :], ids[:, 1:], chunk_size=16)
    (ce2 * inv_micro).backward()
    grads_in = {k: p.grad.detach().clone() for k, p in model.canonical_trainable_params().items() if p.grad is not None}

    assert set(grads_ref.keys()) == set(grads_in.keys())
    assert abs(float(rdiv_ref.item()) - float(rdiv_in)) < 1e-6
    max_gdiff = max((grads_ref[k] - grads_in[k]).abs().max().item() for k in grads_ref)
    assert max_gdiff < 1e-5, f"Inline checkpoint rdiv grad mismatch: {max_gdiff}"

    # 2. generate_tokens performs exactly max_new_tokens forward calls (prefill + max_new_tokens-1 steps, zero wasted final forward!)
    model.eval()
    orig_fwd = model.forward
    fwd_calls = [0]

    def _counting_fwd(*a, **kw):
        fwd_calls[0] += 1
        return orig_fwd(*a, **kw)

    model.forward = _counting_fwd  # type: ignore[method-assign]
    try:
        out_g, fin_g = model.generate_tokens(ids[:, :6], max_new_tokens=4, num_passes=2, eos_token_id=999999)
    finally:
        model.forward = orig_fwd  # type: ignore[method-assign]
    assert out_g.shape[1] == 10 and fin_g == "length" and fwd_calls[0] == 4

    # 3. extract_python_code prefers solution block defining function/class over trailing example usage block
    multi = (
        "Here is the solution:\n```python\ndef solve(x):\n    return x + 1\n```\n"
        "Example usage:\n```python\nprint(solve(2))\n```"
    )
    assert "def solve(x):" in extract_python_code(multi)

    # 4. eval_looped pool loader (both v3 'test_code' and legacy 'tests' keys) & paired +wins/-losses statistics
    pool_p = tmp_path / "rlvr_pool.jsonl"
    pool_rows = [
        {"prompt": f"p{i}", ("test_code" if i % 2 == 0 else "tests"): f"assert True # {i}", "harness": "kodcode"}
        for i in range(10)
    ]
    pool_p.write_text("\n".join(json.dumps(r) for r in pool_rows) + "\n", encoding="utf-8")
    loaded = _load_eval_items(eval_pool=str(pool_p), pool_offset=4, n_items=3, seed=1)
    assert [x["prompt"] for x in loaded] == ["p4", "p5", "p6"]
    assert all(x["tests"].startswith("assert True #") for x in loaded)

    base_r = [{"passed": False, "tokens": 100}, {"passed": True, "tokens": 200}, {"passed": False, "tokens": 100}]
    cur_r = [{"passed": True, "tokens": 80}, {"passed": True, "tokens": 160}, {"passed": False, "tokens": 120}]
    paired = _compute_paired_vs_baseline(cur_r, base_r)
    assert paired["paired_wins"] == 1 and paired["paired_losses"] == 0 and paired["paired_net_gain"] == 1
    assert paired["tok_delta_pct_vs_T1"] == -10.0


def test_gate_f16_official_benchmark_graders_aime_gpqa_livecodebench() -> None:
    """Gate 16: Official GigaChat4 benchmark graders (AIME25, GPQA Diamond, LiveCodeBench v6 stdin + functional)."""
    import base64
    import json
    import pickle
    import zlib

    from scripts.eval_official_benchmarks import (
        _decode_lcb_test_cases,
        grade_aime_completion,
        grade_gpqa_completion,
        grade_livecodebench_completion,
    )

    # 1. AIME 2025 integer grader (nested boxed, leading zeros, message_sep terminator, wrong answer)
    ok_a1, pred_a1, r_a1, tc_a1 = grade_aime_completion(
        "<think>Solve 17_b | 97_b.</think>\nTherefore the sum is $\\boxed{070}$.<|message_sep|>\n\n",
        "70",
    )
    assert ok_a1 and pred_a1 == "70" and r_a1 == "ok" and tc_a1 > 5
    ok_a2, pred_a2, _, _ = grade_aime_completion("Final Answer: 42", "70")
    assert (not ok_a2) and pred_a2 == "42"

    # 2. GPQA Diamond A/B/C/D grader (boxed, natural prose, message_sep)
    ok_g1, pred_g1, _, _ = grade_gpqa_completion("<think>Density scales as M/R^3.</think>\n\\boxed{D}<|message_sep|>", "D")
    assert ok_g1 and pred_g1 == "D"
    ok_g2, pred_g2, _, _ = grade_gpqa_completion("After analysis, the correct answer is (b).", "B")
    assert ok_g2 and pred_g2 == "B"
    ok_g3, pred_g3, _, _ = grade_gpqa_completion("Answer: A", "C")
    assert (not ok_g3) and pred_g3 == "A"

    # 3. LiveCodeBench v6 b64+zlib+pickle decoder + stdin grader + functional Solution grader
    stdin_tcs = [{"input": "1\n", "output": "2024\n", "testtype": "stdin"}, {"input": "11\n", "output": "2025\n", "testtype": "stdin"}]
    enc_priv = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(stdin_tcs)))).decode("utf-8")
    assert _decode_lcb_test_cases(enc_priv) == stdin_tcs

    lcb_stdin_ok = "<think>Simple formula.</think>\n```python\nx = int(input())\nprint(2024 if x == 1 else 2025)\n```<|message_sep|>"
    ok_s, r_s, _ = grade_livecodebench_completion(lcb_stdin_ok, stdin_tcs)
    assert ok_s and r_s == "ok"
    ok_s_bad, r_s_bad, _ = grade_livecodebench_completion("```python\nprint(0)\n```", stdin_tcs)
    assert (not ok_s_bad) and r_s_bad.startswith("wrong_out")

    func_tcs = [{"input": "[2, 7, 11, 15]\n9", "output": "[0, 1]", "testtype": "functional"}]
    lcb_func_ok = (
        "<think>Hash map.</think>\n```python\nclass Solution:\n"
        "    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"
        "        seen = {}\n"
        "        for i, v in enumerate(nums):\n"
        "            if target - v in seen:\n"
        "                return [seen[target - v], i]\n"
        "            seen[v] = i\n```"
    )
    ok_f, r_f, _ = grade_livecodebench_completion(lcb_func_ok, func_tcs, func_name="twoSum")
    assert ok_f and r_f == "ok"
