# `LoopedGigaChat4` (`ai-sage/GigaChat4-37B-A4B`)

Frozen-trunk **Recurrent-Depth ("Looped") Adapter** toolkit for **`ai-sage/GigaChat4-37B-A4B`** (native BF16, FP8, **and** zero-dependency 24 GB NVFP4 via `primitive-ai/GigaChat4-37B-A4B-NVFP4` with `torch._grouped_mm`, pinned-RAM smart offload, and compiled `GigaChat4GatedNorm`).

Built on the exact architectural invariants of [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) and [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) — extended with **v2 architecture, MoE routing, loss, self-speculative decoding, post-hoc adaptive halting, leak-free v3 dataset curation, and hardware speedup upgrades (Priorities 1–5)**.

---

## Architecture & Features

- **100% Frozen Base Model:** `GigaChat4-37B-A4B` (32 layers = 8× `[3 GDN + 1 DSA-MLA]`, 192 routed MoE experts + 1 shared expert, `hidden_size = 2560`, `final_logit_softcapping = 30.0`).
  - **Prelude:** Layers `0..7` (includes dense layer 0 → runs once)
  - **Recurrent Core:** Layers `8..19` (12 layers = 3 macro blocks → runs `T` times)
  - **Coda:** Layers `20..31` (Coda LoRA on layers `20..27`)
  - **Protection against the `transformers >= 5.25` Hub-kernel bug:** Enforces `USE_HUB_KERNELS=NO` + `use_kernels=False` + `_assert_gated_norms_intact()` so `LigerRMSNorm` cannot silently overwrite the 145 `GigaChat4GatedNorm` layers.
- **v1 Adapter (Standard, ~24.0M FP32 params / ~96 MB):**
  - `WorkspaceEntry`, `12× CrossPassMixer`, pass-conditioned Core/Coda LoRAs (`PassLoRALinear`), `LoopedRouterWrapper`, `4× ResidualTapBridge` (DFlash2 taps `[8, 15, 22, 29]`).
  - **Bit-exact Step-0 identity** (`max |dlogit| = 0.00e+00`) for every `T = 1, 2, 3, 4`.
- **v2 Upgrades (`--v2` / `GigaChat4LoopConfig.v2_preset()`, ~43.85M FP32 params / ~175 MB — 100% backward-compatible with v1):**
  1. **Self-Speculative Looped Decoding (`LoopSpec`) + Adaptive `LoopCD-Hidden`:**
     - `LoopedGigaChat4.generate_tokens_loopspec()` drafts `K` tokens with `T=1` and verifies the entire block in **one parallel `T`-pass forward** — with O(1) KV and exact GDN state rollback (`snapshot_for_rollback` / `restore_rollback`).
     - Greedy (`temperature=0`): **100% token-for-token identical** to standard `T`-pass decoding; sampling: exact speculative rejection sampling.
     - Velocity-adaptive `LoopCD-Hidden` (`--loop-cd-adaptive`) damps converged filler tokens while amplifying active reasoning tokens.
  2. **Error-Gated KL + Monotonic Pass-Margin Loss + Truncated BPTT:**
     - `compute_error_gated_kl_weights` weights `KL(T=1 || T=p)` per token by $\exp(-\alpha \cdot \text{CE}_{T=1}(t))$ (anchoring easy tokens while giving full freedom on hard `T=1` mistakes).
     - `monotonic_pass_margin_loss` explicitly rewards $\text{CE}_p < \text{CE}_{p-1} - m$.
     - `--truncate-bptt K` enables deep loop training (`T = 6..8`) at constant VRAM.
  3. **MoE Routing Breakthrough (`LoopedRouterWrapper` v2):**
     - **Straight-Through Soft-Router (`--router-ste`):** Preserves bit-identical forward `topk_weights` while backpropagating full softmax competition gradients to **all 192 experts** (instead of only Pass-0's Top-8).
     - Zero-initialized pass/remaining-pass expert bias deltas (`--router-pass-bias`) + `router_pass_diversity_loss` + live telemetry (`r_jacc` Top-K overlap & `r_ent` router entropy).
  4. **Architecture v2 (`modules.py`):**
     - **Token-adaptive SwiGLU gates** (`--token-adaptive-gates`) + bounded `tanh(delta_kappa)` in `WorkspaceEntry` and `CrossPassMixer`.
     - **Depth-Wise Attention Residuals (`DepthAttnRes`, `--depth-attn`):** Block-bank attention over all prior pass states `[anchor, s_0, ..., s_{p-1}]`.
     - **Manifold-Constrained Multi-Stream Mixing (`ManifoldHyperMixer` / `mHC`, `--mhc-streams 2`):** Sinkhorn-Knopp projection onto the Birkhoff polytope (doubly stochastic, spectral norm $\le 1$) for non-explosive extrapolation to deeper `T`.
     - **Disentangled / Relay Pass-LoRA (`--pass-lora-rank 4`):** Orthogonal pass-specific LoRA subspaces per pass.
  5. **Post-Hoc Router-Entropy Halting & Frontier RLVR (Priority 5):**
     - **Decoupled `HaltingHead` + `scripts/train_halting.py`:** Trained strictly post-hoc with *both* frozen base model and frozen looped adapter (zero readout entanglement, strictly proper unweighted BCE) — using hidden velocity, MoE router entropy, and expert Jaccard stability **without invoking the `128k` `lm_head`**.
     - **Lazy-Batch Catch-Up Adaptive Decode (`generate_tokens_adaptive`):** Easy tokens run at `T=1`; only when a hard reasoning token triggers deep compute does the `T_max` cache catch up all skipped tokens in **one parallel batch** (100% exact GDN & DSA-MLA caches; supports learned `HaltingHead` or training-free router-entropy early exit).
     - **Loop-Leverage Frontier Mining & CoT-Compression Reward (`scripts/train_stage2_rlvr.py`):** Filters out trivial 100%-`T=1` prompts (`--frontier-k 2 --frontier-max-pass 0.50`), uses zero-padding batched decode (`generate_tokens_batch`, ~3.5× faster at `G=4`), stops cleanly on GigaChat4's true assistant turn terminator (`128001 = <|message_sep|>`), and rewards correct `T>=2` solutions with shorter `<think>` traces (`--cot-compression-weight 0.15`).
  6. **v3 Leak-Free Dataset Curriculum + Hardware Speedups:**
     - **`scripts/build_dataset_v3.py`:** Guarantees **0 SFT↔RLVR leakage**, a true 75% long-context (`>= 1536` tokens) Stage 1B curriculum, genuine SWE-smith patch-turn extraction, CoT bloat filtering, two direct latent-state task families (`latent_stack_vm`, `latent_mod_chain`), difficulty tagging, and pre-tokenization.
     - **Deterministic zero-atomic MoE combine (`Step-0 max |dlogit| = 0.00e+00`)**, **24× sparse active-expert NVFP4 decode**, **bit-exact DSA indexer fast-path** (`kv_len <= 2048`), and **single-output inline-checkpoint router diversity loss** (saves ~8.5 GB peak VRAM at `T=4`, enabling full 43.85M v2 training comfortably on 24 GB GPUs).

---

## Quickstart (1-Click Full Pipeline & Standalone Commands)

```bash
# 1. Run all 17 invariant verification gates locally (CPU, ~20 s)
pytest -v tests/test_loop_invariants.py

# 2. Fully automated 6-stage v2 + v3 pipeline (auto-resuming: Dataset v3 -> 1A -> 1B -> RLVR -> Halting -> Eval/Export)
#    (for 96 GB BF16: --model ai-sage/GigaChat4-37B-A4B-bf16; for 24 GB NVFP4: --stage1b-seq-len 3072 --rlvr-max-train-seq-len 2560)
USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u scripts/run_v2_pipeline.py \
  --model primitive-ai/GigaChat4-37B-A4B-NVFP4 \
  --dtype bfloat16 \
  --data-dir data/stage1_v3 \
  --runs-dir runs_v2 \
  --export-dir export_v2

# 3. v2 Mini-Smoke test (training + LoopSpec eval on CPU)
python scripts/train_stage1.py --mini-smoke --v2 --steps 4 --grad-accum 2 --out runs/smoke_v2 --no-auto-resume
python scripts/eval_looped.py --mini-smoke --loopspec --loop-cd-adaptive --adapter runs/smoke_v2/ckpt_4.safetensors --out runs/smoke_v2/eval.json

# 4. Standalone Stage 1A v2 on GigaChat4 (96 GB BF16 or 24 GB NVFP4)
python scripts/train_stage1.py \
  --model primitive-ai/GigaChat4-37B-A4B-NVFP4 \
  --preset stage1a --v2 --compile-gated-norm \
  --code-data data/stage1_v3/sft_train_2k.jsonl \
  --out runs_v2/stage1a_2k

# 5. Paired Eval with LoopSpec (T=1 Draft -> T=3 Parallel Verify) + Adaptive LoopCD
python scripts/eval_looped.py \
  --model primitive-ai/GigaChat4-37B-A4B-NVFP4 \
  --adapter runs_v2/stage1a_2k/ckpt_600.safetensors \
  --passes 1,2,3 --loopspec --draft-k 4 --loop-cd-omega 0.15 --loop-cd-adaptive

# 6. Post-Hoc Router-Entropy Halting Head + Batched Frontier RLVR (Priority 5)
python scripts/train_halting.py \
  --model primitive-ai/GigaChat4-37B-A4B-NVFP4 \
  --adapter runs_v2/stage2_rlvr/ckpt_final.safetensors \
  --data data/stage1_v3/sft_train_2k.jsonl \
  --out runs_v2/halting/halting_head.safetensors

python scripts/eval_looped.py \
  --model primitive-ai/GigaChat4-37B-A4B-NVFP4 \
  --adapter runs_v2/stage2_rlvr/ckpt_final.safetensors \
  --passes 1,3 --adaptive-halt --halting-head runs_v2/halting/halting_head.safetensors --halt-threshold 0.70

python scripts/train_stage2_rlvr.py \
  --model primitive-ai/GigaChat4-37B-A4B-NVFP4 \
  --compile-gated-norm \
  --stage1-ckpt runs_v2/stage1b_4k/ckpt_600.safetensors \
  --rlvr-pool data/stage1_v3/rlvr_pool.jsonl \
  --frontier-k 2 --frontier-max-pass 0.50 \
  --cot-compression-weight 0.15 --batched-rollouts --log-every-tokens 128
```

## Colab Notebooks

- `notebooks/colab_rtx6000_looped_gigachat4.ipynb` — Native BF16 / FP8 pipeline for Colab G4 (RTX PRO 6000, 96 GB), H100, and A100; **Cell 7** is a self-contained 1-click launcher for the full 6-stage `v2 + stage1_v3` pipeline (`scripts/run_v2_pipeline.py`).
- `notebooks/colab_nvfp4_turbo_looped_gigachat4.ipynb` — Zero-dependency NVFP4 + `torch._grouped_mm` turbo pipeline (works on 24–96 GB GPUs including RTX 5090M / 4090 / L4 / A100 / G4); **Cell 7** launches the full 6-stage `v2 + stage1_v3` NVFP4 pipeline with automatic VRAM detection.
