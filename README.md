# `LoopedGigaChat4` — Recurrent-Depth ("Looped") Adapters for `GigaChat4-37B-A4B`

A frozen-trunk **Recurrent-Depth ("Looped") Adapter** training, evaluation, and inference toolkit for **`ai-sage/GigaChat4-37B-A4B`** — supporting **native BF16 (96 GB)**, **FP8 (80 GB)**, and **zero-dependency 24 GB NVFP4** (`primitive-ai/GigaChat4-37B-A4B-NVFP4` via `torch._grouped_mm`, pinned-RAM smart offload, and compiled `GigaChat4GatedNorm`).

Built on the exact architectural invariants of [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) and [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), extended with **v2 recurrent architecture & MoE routing upgrades, leak-free v3 dataset curation, self-speculative `LoopSpec` decoding, post-hoc calibrated `HaltingHead` adaptive depth, and 37B-scale systems optimizations**.

---

## Project Goal

Modern reasoning models typically scale test-time compute by generating thousands of external chain-of-thought tokens. **`LoopedGigaChat4`** explores the orthogonal axis: **scaling compute inside latent space** by recurrently executing the middle transformer core $T \in \{1, 2, 3, 4, \dots\}$ times per token — **without modifying a single base model weight**.

Our concrete goals are:
1. **Zero-Regression Base Preservation (`T = 1`):** Bit-exact identity at initialization (`Step-0 max |dlogit| = 0.00e+00`) and strict retention anchoring so `T = 1` remains identical to stock `GigaChat4-37B-A4B` while `T >= 2` unlocks deeper iterative computation.
2. **Higher Accuracy & Shorter Reasoning (`T >= 2`):** Improve held-out coding, debugging, and algorithmic reasoning pass rates over `T = 1` while compressing redundant `<think>` verbosity via latent refinement and RLVR CoT-compression rewards.
3. **Adaptive & Self-Speculative Test-Time Speed:** Avoid paying `T = 3` compute on easy filler tokens using **LoopSpec** (`T = 1` draft → parallel `T = 3` verification) and a decoupled post-hoc **Router-Entropy `HaltingHead`** with lazy-batch hybrid cache catch-up.
4. **Consumer-Friendly & Portable Deployment:** Ship a single lightweight **FP32 drop-in adapter** (`~96 MB` v1 / `~175 MB` v2 `.safetensors`) plus `< 1 MB` `HaltingHead` that works identically across **BF16, FP8, and 24 GB NVFP4** — and prove that full 37B-A4B v2 recurrent training runs both on datacenter GPUs (RTX PRO 6000 96 GB) **and** on a single 24 GB laptop/desktop GPU (RTX 5090M 24 GB).

---

## How We Built It

### 1. Frozen-Trunk Hybrid Architecture Split

`GigaChat4-37B-A4B` is a 32-layer hybrid MoE architecture consisting of **8 macro blocks** of `[3 × GatedDeltaNet (GDN) + 1 × DeepSeek Sparse Attention MLA (DSA-MLA)]`, with **192 routed experts + 1 shared expert** per MoE layer (`hidden_size = 2560`, `final_logit_softcapping = 30.0`):

```text
Input Tokens
   │
   ▼
[ Prelude: Layers 0..7 ]          (runs 1x, 100% frozen — includes dense Layer 0)
   │  └─ anchor
   ▼
[ Recurrent Core: Layers 8..19 ]  (3 hybrid macro blocks = 12 layers; runs T times!)
   │  ├─ Pass 0: 100% frozen stock trunk (detached stem outside autograd)
   │  └─ Pass 1..T-1: WorkspaceEntry + DepthAttnRes + mHC + CrossPassMixer
   │                  + Pass-Conditioned Core LoRA + Router-STE & Pass-Bias
   ▼
[ Coda: Layers 20..31 ]           (runs 1x; Coda LoRA on 20..27 + DFlash2 Tap Bridges)
   │
   ▼
Final GatedNorm → lm_head → softcap(30.0)
```

### 2. v2 Adapter & Training Innovations (`--v2`, 43.85M FP32 Params / ~175 MB)

- **Workspace & Cross-Pass Mixing (`modules.py`):** Zero-initialized `WorkspaceEntry` and `12 × CrossPassMixer` upgraded with **token-adaptive SwiGLU gates** and bounded `tanh(delta_kappa)` scaling for stable extrapolation to deep `T`.
- **Depth-Wise Attention Residuals (`DepthAttnRes`):** Low-rank block-bank attention over all prior pass states `[anchor, s_0, ..., s_{p-1}]` instead of only the immediately preceding pass.
- **Manifold-Constrained Multi-Stream Mixing (`ManifoldHyperMixer` / `mHC`):** Maintains $K = 2$ persistent latent streams mixed via log-domain **Sinkhorn-Knopp** projection onto the Birkhoff polytope (doubly stochastic, spectral norm $\le 1$) to prevent activation/gradient explosion across loop passes.
- **Disentangled Relay Pass-LoRA:** Pass-specific rank-4 LoRA subspaces alongside shared pass-gated LoRAs (`PassLoRALinear`) on attention & shared-expert projections.
- **MoE Routing Breakthrough (`LoopedRouterWrapper` v2):**
  - **Straight-Through Soft-Router (`--router-ste`):** Keeps forward `topk_weights` bit-identical while backpropagating full softmax competition gradients to **all 192 experts** (not just Pass 0's Top-8).
  - **Pass & Remaining-Pass Expert Biases (`--router-pass-bias`) + Router Diversity Loss:** Explicitly encourages cross-pass expert specialization (`r_jacc` drops cleanly from `0.976` → `~0.77` while preserving healthy router entropy `r_ent ~ 0.84`).
- **v2 Loss Stack (`losses.py`):**
  - **Error-Gated Sparse Top-K KL:** Weights `KL(T=1 || T=p)` per token by $\exp(-\alpha \cdot \text{CE}_{T=1}(t))$, preserving stock fluency on easy tokens while granting full correction freedom where `T = 1` errs.
  - **Monotonic Pass-Margin Loss:** Explicitly penalizes pass-to-pass CE regressions ($\text{CE}_p < \text{CE}_{p-1} - m$).
  - **DFlash2 Tap Alignment (`ResidualTapBridge`):** Keeps bridged hidden taps on layers `[8, 15, 22, 29]` aligned with stock `T = 1`.

### 3. Leak-Free v3 Curriculum Dataset (`scripts/build_dataset_v3.py`)

To make paired `T = 1` vs `T >= 2` benchmarks scientifically valid and maximize long-context reasoning leverage, we audited and rebuilt the training data into **`stage1_v3`**:
- **Strict Zero SFT↔RLVR Leakage (`sft_rlvr_overlap = 0`):** Normalized full-text deduplication and cross-split filtering purged `498` leaked coding problems from SFT so the `1,767`-task KodCode + LeetCode RLVR & evaluation pool is 100% unseen.
- **True Stage 1B Long-Context Curriculum:** Curated `6,661` Stage 1B rows where **75% are genuine hard traces $\ge 1536$ tokens** (paired with `6,473` pre-tokenized Stage 1A rows at $\le 2048$ tokens).
- **Signal Quality Filters:** Purged `2,166` repetitive/bloated R1 thinking loops (`is_bloated_reasoning`), extracted genuine **SWE-smith** bug-diagnosis + patch turns (`extract_swesmith_patch_turn`) instead of early `ls`/`grep` exploration turns, added two direct latent-state task families (`latent_stack_vm`, `latent_mod_chain`), and enabled difficulty-weighted sampling (`hard=1.5 / medium=1.0 / easy=0.6`).

### 4. Automated 6-Stage Pipeline (`scripts/run_v2_pipeline.py`)

Every stage runs in a fresh Python subprocess (zero VRAM fragmentation carryover) with atomic 10-step auto-resume checkpoints:

| Stage | Script | Purpose & Configuration |
| :--- | :--- | :--- |
| **1. Data** | `scripts/build_dataset_v3.py` | Build leak-free `stage1_v3` (`sft_train_2k`, `sft_train_4k`, `rlvr_pool`, `manifest.json`) |
| **2. Stage 1A v2** | `scripts/train_stage1.py` | 600 steps @ 2k context (`grad_accum=4`, `T in {2,3,4}`, `lr=1e-4`, `lora_lr=3e-5`, `--v2`) |
| **3. Stage 1B v2** | `scripts/train_stage1.py` | 600 steps @ 4k context (3k on 24 GB GPUs), warm-start (`lr=2e-5`, `lora_lr=7e-6`, `t2_prob=0.65`) |
| **4. Stage 2 RLVR** | `scripts/train_stage2_rlvr.py` | 200 steps Batched Frontier GSPO RLVR (`G=4`, `--frontier-k 2`, `--cot-compression-weight 0.15`) |
| **5. HaltingHead** | `scripts/train_halting.py` | 200 steps strictly post-hoc calibrated BCE on frozen base + frozen adapter (`< 1 MB` FP32) |
| **6. Eval & Export** | `scripts/eval_looped.py` | Single-load paired eval on unseen `rlvr_pool` (`offset=64`) + canonical export to `export_v2/` |

### 5. Key Systems & Engineering Fixes Solved Along the Way

Running real 37B-A4B hybrid MoE training & RLVR rollouts exposed several non-trivial bugs that we diagnosed, fixed, and locked behind **19 automated pytest gates (`F0–F16`)**:
- **Deterministic Zero-Atomic MoE Combine (`0.00e+00` Step-0 Parity):** PyTorch's `final.index_add_` uses non-deterministic CUDA `atomicAdd`, causing 1-ULP rounding drift that flipped Top-8 expert ties across 32 layers (`0.625–1.50` logit divergence even on `T=1 vs T=1`). Replacing it with `argsort(stable=True)` + `inv_order` `index_select` + deterministic `.sum(dim=1)` restored bit-exact **`Step-0 max |dlogit| = 0.00e+00`** on real 37B GPUs.
- **Single-Output Inline-Checkpoint Router Diversity (`-8.5 GB` Peak VRAM at `T=4`):** Returning `(x, router_probs)` from `torch.utils.checkpoint(..., use_reentrant=False)` caused `router_pass_diversity_loss` to unpack all `36` core checkpoint frames simultaneously at the start of `backward()`. Attaching per-layer diversity inline via `_AttachLossToTensorFn` restores strictly sequential 1-layer-at-a-time recomputation with **`0.00e+00` exact gradient parity** — dropping 24 GB RTX 5090M peak VRAM from `>24.4 GB (OOM)` to **`21.4–21.9 GB`**.
- **24× Sparse Active-Expert NVFP4 Decode + Bit-Exact DSA Fast-Path + Batched Rollouts:** During small-batch inference (`N <= 16`), NVFP4 unpacks only unique active experts (`8/192` at `N=1`); DSA skips 64-head indexer scoring when `kv_len <= index_topk (2048)`; and `generate_tokens_batch()` runs `G=4` zero-padding RLVR rollouts in parallel (~3.5× faster).
- **GigaChat 4 ChatML v5 Turn Terminator & Hub-Kernel Guard:** Auto-resolves `128001` (`<|message_sep|>\n\n`) as EOS across all decode & grading paths (eliminating runaway generations past turn end) and forces `USE_HUB_KERNELS=NO` so `transformers >= 5.25` cannot replace the 145 `GigaChat4GatedNorm` layers with ungated `LigerRMSNorm`.

---

## Benchmarks & Results

> **Status:** **Track A (Native BF16, RTX PRO 6000 96 GB)** has completed all 6 training stages + **Suite 1 & Suite 2 paired benchmarks** (`export_v2/`) and is currently running **Suite 3 Official GigaChat 4 Model-Card Benchmarks (AIME 2025, GPQA Diamond, LiveCodeBench v6)**. **Track B (Local 24 GB NVFP4, RTX 5090M)** has completed **Stage 1A v2 (600/600)** and **Stage 1B v2 (600/600 @ 3072, zero OOM!)** and is currently running **Stage 2 Frontier RLVR**.

### Training Progress & Hardware Telemetry

| Track | Base Precision | Hardware | Stage 1A v2 (600 @ 2k) | Stage 1B v2 (600 @ 4k/3k) | Stage 2 RLVR (200) + HaltingHead | Step-0 Parity | Peak VRAM | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Track A (BF16)** | `ai-sage/GigaChat4-37B-A4B-bf16` | Colab G4 (RTX PRO 6000 96 GB) | **Done (600/600)** (`r_jacc: 0.976→0.76`) | **Done (600/600 @ 4k)** (`r_jacc: 0.78`) | **Done (200 + 200)** (`export_v2/`) | `0.00e+00` | `86.2 GB` (2k) / `95.8 GB` (4k) | `~5.5 s/step` (2k) / `~3.8 s/step` (4k) |
| **Track B (NVFP4)** | `primitive-ai/GigaChat4-37B-A4B-NVFP4` | Local RTX 5090M 24 GB | **Done (600/600)** (`r_jacc: 0.976→0.70`) | **Done (600/600 @ 3k)** *(zero OOM!)* | *Running Stage 2 RLVR* | `0.00e+00` | `22.15 GB` (2k) / `24.54 GB` (3k) | `~29 s/step` (2k) / `~17 s/step` (3k) |

### Suite 1 — Paired Verified Python Bugfix Benchmark (`seed=999001`, 20 Problems, `max_new_tokens=1536`)

#### Track A — Native BF16 (`ai-sage/GigaChat4-37B-A4B-bf16`, RTX PRO 6000 96 GB)

| Configuration | Pass Rate (%) | Passed / Total | Paired `+Wins / -Losses` (vs `T=1`) | Mean Tokens | Token Δ vs `T=1` | Length Caps | Wall Time | Avg Effective Passes | LoopSpec Accept / `T=1` Exit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock `T=1`** *(baseline)* | `55.0%` | `11 / 20` | — | `1029.7` | `0.0%` | `9` | `1242.0 s` | `1.000` | — |
| **Looped `T=2` (`LoopSpec K=4`)** | **`95.0%`** | **`19 / 20`** | **`+8 / -0` (`+8`)** | **`318.4`** | **`-69.1%`** | **`0`** | **`900.4 s`** *(-27.5%)* | `2.000` | `61.5%` (`3.46 tok/verify`) |
| **Looped `T=3` (`LoopSpec K=4` + Adaptive `LoopCD`)** | **`95.0%`** | **`19 / 20`** | **`+8 / -0` (`+8`)** | **`366.2`** | **`-64.4%`** | **`0`** | **`1067.3 s`** *(-14.1%)* | `3.000` | `68.1%` (`3.71 tok/verify`) |
| **Looped `T=3` (`HaltingHead`, $\tau=0.70$)** | **`100.0%`** | **`20 / 20`** | **`+9 / -0` (`+9`)** | **`729.1`** | **`-29.2%`** | **`0`** | **`1192.6 s`** *(-3.5%)* | **`1.245`** | **`87.8%` `T=1` early exits** |

> **Takeaway:** All three looped configurations achieved **zero regressions (`-0 losses`)**, eliminated every length cap (`9 → 0`), and were **faster in real wall-clock latency than Stock `T=1`**! Notably, the post-hoc calibrated `HaltingHead` exited **87.8% of tokens at `T=1`** (`1.245` average passes) while pushing accuracy from **`55.0%` → `100.0%` (`+45 pp`)**.

### Suite 2 — 100% Unseen Real Coding Benchmark (`stage1_v3/rlvr_pool.jsonl`, 14 KodCode + 5 LeetCode + 1 Bugfix, Offset 64)

#### Track A — Native BF16 (`ai-sage/GigaChat4-37B-A4B-bf16`, RTX PRO 6000 96 GB)

| Configuration | Pass Rate (%) | Passed / Total | Paired `+Wins / -Losses` (vs `T=1`) | Mean Tokens | Token Δ vs `T=1` | Length Caps | Wall Time | Avg Effective Passes | LoopSpec Accept / `T=1` Exit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock `T=1`** *(baseline)* | `40.0%` | `8 / 20` | — | `1032.1` | `0.0%` | `7` | `1242.8 s` | `1.000` | — |
| **Looped `T=2` (`LoopSpec K=4`)** | `45.0%` | `9 / 20` | **`+1 / -0` (`+1`)** | `753.8` | **`-27.0%`** | `4` | `1628.5 s` | `2.000` | `82.3%` (`4.28 tok/verify`) |
| **Looped `T=3` (`LoopSpec K=4` + Adaptive `LoopCD`)** | `40.0%` | `8 / 20` | `+2 / -2` (`0`) | **`668.5`** | **`-35.2%`** | `3` | `1601.9 s` | `3.000` | `82.4%` (`4.29 tok/verify`) |
| **Looped `T=3` (`HaltingHead`, $\tau=0.70$)** | **`55.0%`** | **`11 / 20`** | **`+3 / -0` (`+3`)** | `812.0` | **`-21.3%`** | **`3`** | **`1233.2 s`** *(-0.8%)* | **`1.156`** | **`92.2%` `T=1` early exits** |

> **Takeaway:** On 100% unseen real KodCode + LeetCode problems (strictly disjoint from all SFT/RLVR data), **Adaptive `HaltingHead` (`T=3`)** outperforms even fixed `T=3` — raising accuracy from **`40.0%` → `55.0%` (`+15.0 pp`, `+3 / -0` zero regressions!)**, cutting tokens by **`-21.3%`** and length caps by more than half (`7 → 3`), while running **faster than Stock `T=1`** (`1233.2 s` vs `1242.8 s`) at only **`1.156` average passes per token** (`92.2%` `T=1` early exits)!

### Suite 3 — Official GigaChat 4 Model-Card Benchmarks (`scripts/eval_official_benchmarks.py`)

*Currently running on Track A (RTX PRO 6000 96 GB) — paired Stock `T=1` vs Looped `T=2 / T=3 / HaltingHead` across Reasoning and Instant modes:*

| Benchmark | Split | Official Sber Ref (Reasoning / Instant) | Stock `T=1` | Looped `T=2` | Looped `T=3` | Looped `T=3` (`HaltingHead`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **AIME 2025** | `math-ai/aime25` (30/30) | `88.0%` / `39.0%` | *Running* | *Running* | *Running* | *Running* |
| **GPQA Diamond** | `fingertap/GPQA-Diamond` (60) | `70.0%` / `55.0%` | *Queued* | *Queued* | *Queued* | *Queued* |
| **LiveCodeBench v6** | `code_generation_lite` `test6` (40) | `85.0%` / `52.0%` | *Queued* | *Queued* | *Queued* | *Queued* |

#### Track B — Local 24 GB NVFP4 (`primitive-ai/GigaChat4-37B-A4B-NVFP4`)

| Configuration | Pass Rate (%) | Passed / Total | Paired `+Wins / -Losses` (vs `T=1`) | Mean Tokens | Token Δ vs `T=1` | Avg Effective Passes | LoopSpec Accept / `T=1` Exit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock `T=1`** *(baseline)* | *TBD* | *TBD* | — | *TBD* | `0.0%` | `1.00` | — |
| **Looped `T=2` (`LoopSpec K=4`)** | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | `2.00` | *TBD* |
| **Looped `T=3` (`LoopSpec K=4` + Adaptive `LoopCD`)** | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | `3.00` | *TBD* |
| **Looped `T=3` (`HaltingHead`, $\tau=0.70$)** | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## Quickstart

```bash
# 1. Verify all 18 architectural, VRAM, decode & eval invariant gates locally (CPU, ~25 s)
pytest -v tests/test_loop_invariants.py

# 2. Run the full 1-click 6-stage v2 + v3 pipeline (auto-resumes across all stages)
#    BF16 (96 GB): --model ai-sage/GigaChat4-37B-A4B-bf16
#    NVFP4 (24 GB): add --stage1b-seq-len 3072 --rlvr-max-train-seq-len 2560
USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u scripts/run_v2_pipeline.py \
  --model primitive-ai/GigaChat4-37B-A4B-NVFP4 \
  --dtype bfloat16 \
  --data-dir data/stage1_v3 \
  --runs-dir runs_v2 \
  --export-dir export_v2

# 3. Single-load paired evaluation (T=1 vs T=2 vs T=3 LoopSpec + Adaptive LoopCD + HaltingHead)
USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u scripts/eval_looped.py \
  --model primitive-ai/GigaChat4-37B-A4B-NVFP4 \
  --dtype bfloat16 --compile-gated-norm \
  --adapter export_v2/ckpt_final.safetensors \
  --passes 1,2,3 --loopspec --draft-k 4 \
  --loop-cd-omega 0.15 --loop-cd-adaptive \
  --also-adaptive-halt --halting-head export_v2/halting_head.safetensors --halt-threshold 0.70 \
  --eval-pool data/stage1_v3/rlvr_pool.jsonl --pool-offset 64 \
  --n-items 20 --max-new-tokens 1536 \
  --out export_v2/scoreboard.json
```

---

## Colab Notebooks & Repository Layout

- [`notebooks/colab_rtx6000_looped_gigachat4.ipynb`](notebooks/colab_rtx6000_looped_gigachat4.ipynb) — Native BF16 / FP8 Colab pipeline (G4 96 GB / H100 / A100); **Cell 7** runs the complete self-contained 6-stage `v2 + stage1_v3` pipeline and **Cell 8** runs single-load paired evaluation & Drive export.
- [`notebooks/colab_nvfp4_turbo_looped_gigachat4.ipynb`](notebooks/colab_nvfp4_turbo_looped_gigachat4.ipynb) — Zero-dependency NVFP4 + `torch._grouped_mm` turbo pipeline (works on 24–96 GB GPUs including RTX 5090M / 4090 / L4 / A100 / G4) with automatic VRAM-aware sequence-length selection.
- `looped_gigachat4/` — Core model wrapper (`model.py`), v2 recurrent & halting modules (`modules.py`), hybrid GDN+DSA-MLA rollback cache (`cache.py`), loss stack (`losses.py`), config (`config.py`), dataset utilities (`data.py`), and CPU reference model (`mini_gigachat4.py`).
- `scripts/` — `run_v2_pipeline.py`, `build_dataset_v3.py`, `train_stage1.py`, `train_stage2_rlvr.py`, `train_halting.py`, `eval_looped.py`.
- `sglang_looped_gigachat4/` — Zero-duplication pre-folded runtime adapter and SGLang serving notes.
- `tests/test_loop_invariants.py` — 18 automated verification gates (`F0–F15`).

---

## Credits & Acknowledgments

This project builds directly upon open-source work, models, datasets, and research from the community:

- **Core Looped-Adapter Architecture & Training Invariants:**
  - [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) — Original frozen-trunk recurrent-depth adapter architecture (`WorkspaceEntry`, `CrossPassMixer`, detached stem outside autograd, pass-conditioned LoRAs, `LoopCD-Hidden`, Stage 1A/1B + Stage 2 RLVR pipeline design, and core Step-0 parity invariants).
  - [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) — Stage 1A/1B/2 RLVR hyperparameter recipe, DFlash2 tap-alignment bridge concept, and pre-folded runtime adapter serving pattern (`vllm_looped_qwen38` → adapted here for `sglang_looped_gigachat4`).
- **Base Models & Quantization:**
  - **AI-SAGE / Sber** — [`ai-sage/GigaChat4-37B-A4B`](https://huggingface.co/ai-sage/GigaChat4-37B-A4B) and [`ai-sage/GigaChat4-37B-A4B-bf16`](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-bf16) (hybrid GatedDeltaNet + DSA-MLA MoE base weights, modeling code, and ChatML v5 tokenizer).
  - **Primitive AI** — [`primitive-ai/GigaChat4-37B-A4B-NVFP4`](https://huggingface.co/primitive-ai/GigaChat4-37B-A4B-NVFP4) (4-bit NVFP4 compressed-tensors MoE expert checkpoint that enabled our zero-dependency 24 GB direct loader).
- **Open Datasets (`scripts/build_dataset_v3.py`):**
  - [`KodCode/KodCode-V1-SFT-R1`](https://huggingface.co/datasets/KodCode/KodCode-V1-SFT-R1) — Verified Python coding tasks and pytest suites.
  - [`newfacade/LeetCodeDataset`](https://huggingface.co/datasets/newfacade/LeetCodeDataset) — Algorithmic Python problems and test harnesses.
  - [`nvidia/OpenCodeReasoning`](https://huggingface.co/datasets/nvidia/OpenCodeReasoning) — Long-context code reasoning traces.
  - [`open-thoughts/OpenThoughts3-1.2M`](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) & [`open-r1/OpenR1-Math-220k`](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) — Curated multi-domain and mathematical reasoning traces.
  - [`SWE-bench/SWE-smith-trajectories`](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) — Software engineering bug-diagnosis and patch trajectories.
  - [`evalplus/humanevalplus`](https://huggingface.co/datasets/evalplus/humanevalplus), [`evalplus/mbppplus`](https://huggingface.co/datasets/evalplus/mbppplus), and [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) — Decontamination / evaluation references.
- **Research & Tooling Foundations:**
  - **GSPO (Group Sequence Policy Optimization)** (Qwen Team) for the sequence-level clipped RLVR surrogate objective.
  - **Manifold-Constrained Hyper-Connections (`mHC` / Sinkhorn-Knopp)**, **Depth-Wise Attention Residuals (`DepthAttnRes`)**, **Self-Speculative Looped Decoding**, and **Post-Hoc Decoupled Adaptive Halting** (*Adaptive Depth in Looped Transformers*; *Learning When to Invoke the Head*) for the v2 architectural and inference upgrades.
  - **PyTorch** (`torch._grouped_mm`, `torch.compile`), **HuggingFace Transformers / Safetensors**, **SGLang** (`sgl-project/sglang`), and **Flash Linear Attention (`fla`)**.

