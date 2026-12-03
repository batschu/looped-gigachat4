# `LoopedGigaChat4` (`ai-sage/GigaChat4-37B-A4B`)

Frozen-trunk **Recurrent-Depth („Looped“) Adapter**-Toolkit für **`ai-sage/GigaChat4-37B-A4B`** (BF16, FP8 **und** lokales 24-GB-NVFP4 via `primitive-ai/GigaChat4-37B-A4B-NVFP4` mit `torch._grouped_mm` + Pinned-RAM Smart-Offload + kompiliertem `GigaChat4GatedNorm`).

Entwickelt auf Basis der exakten Invarianten aus [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) und [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) — erweitert um **v2-Architektur-, MoE-Routing-, Loss-, Self-Speculative-Inferenz- und Post-Hoc-Halting-Upgrades (Prioritäten 1–5)**.

---

## Architektur & Features

- **100 % eingefrorenes Basismodell:** `GigaChat4-37B-A4B` (32 Layer = 8× `[3 GDN + 1 DSA-MLA]`, 192 geroutete MoE-Experten + 1 Shared Expert, `hidden_size = 2560`, `final_logit_softcapping = 30.0`).
  - **Prelude:** Layer `0..7` (inkl. Dense-Layer 0 → läuft 1×)
  - **Recurrent Core:** Layer `8..19` (12 Layer = 3 Makroblöcke → läuft `T`-mal)
  - **Coda:** Layer `20..31` (Coda-LoRA auf `20..27`)
  - **Schutz vor `transformers >= 5.25` Hub-Kernel-Bug:** Erzwingt `USE_HUB_KERNELS=NO` + `use_kernels=False` + `_assert_gated_norms_intact()`, damit `LigerRMSNorm` die 145 `GigaChat4GatedNorm`-Layer nicht kaputt-überschreibt.
- **v1 Adapter (Standard, ~24,0M FP32 Params / 96 MB):**
  - `WorkspaceEntry`, `12× CrossPassMixer`, pass-konditionierte Core-/Coda-LoRAs (`PassLoRALinear`), `LoopedRouterWrapper`, `4× ResidualTapBridge` (DFlash2-Taps `[8, 15, 22, 29]`).
  - **Bit-genaue Step-0-Identität** (`max |dlogit| = 0.0`) für jedes `T = 1, 2, 3, 4`.
- **v2 Upgrades (`--v2` / `GigaChat4LoopConfig.v2_preset()` — 100 % rückwärtskompatibel zu v1):**
  1. **Self-Speculative Looped Decoding (`LoopSpec`) + Adaptives `LoopCD-Hidden`:**
     - `LoopedGigaChat4.generate_tokens_loopspec()` draftet `K` Tokens mit `T=1` und verifiziert den ganzen Block in **einem parallelen `T`-Pass-Forward** — mit O(1)-KV / exaktem GDN-State-Rollback (`snapshot_for_rollback` / `restore_rollback`).
     - Greedy (`temperature=0`): **100 % Token-für-Token identisch** zu regulärem `T`-Pass-Decode; Sampling: exaktes Speculative Rejection Sampling.
     - Velocity-adaptives `LoopCD-Hidden` (`--loop-cd-adaptive`) dämpft konvergierte Füll-Tokens und verstärkt aktive Denk-Tokens.
  2. **Error-Gated KL + Monotone Pass-Margin-Loss + Truncated BPTT:**
     - `compute_error_gated_kl_weights` gewichtet `KL(T=1 || T=p)` pro Token mit $\exp(-\alpha \cdot \text{CE}_{T=1}(t))$ (Anker auf leichten Tokens, volle Freiheit auf schweren `T=1`-Fehlern).
     - `monotonic_pass_margin_loss` belohnt explizit $\text{CE}_p < \text{CE}_{p-1} - m$.
     - `--truncate-bptt K` erlaubt tiefes Loop-Training (`T = 6..8`) bei konstantem VRAM.
  3. **MoE-Routing-Durchbruch (`LoopedRouterWrapper` v2):**
     - **Straight-Through Soft-Router (`--router-ste`):** Behält bit-identische Forward-`topk_weights`, leitet aber im Backward Softmax-Wettbewerbsgradienten an **alle 192 Experten** (statt nur an Pass-0s Top-8!).
     - Null-initialisierte Pass-/Restpass-Experten-Bias-Deltas (`--router-pass-bias`) + `router_pass_diversity_loss` + Live-Telemetry (`r_jacc` Top-K-Überlappung & `r_ent` Router-Entropie).
  4. **Architektur v2 (`modules.py`):**
     - **Token-adaptive SwiGLU-Gates** (`--token-adaptive-gates`) + beschränktes `tanh(delta_kappa)` in `WorkspaceEntry` und `CrossPassMixer`.
     - **Depth-Wise Attention Residuals (`DepthAttnRes`, `--depth-attn`):** Block-Bank-Attention über alle vorigen Passes `[anchor, s_0, ..., s_{p-1}]`.
     - **Manifold-Constrained Multi-Stream Mixing (`ManifoldHyperMixer` / `mHC`, `--mhc-streams 2`):** Sinkhorn-Knopp-Projektion aufs Birkhoff-Polytop (doppelt-stochastisch, Spektralnorm $\le 1$) für nicht-explodierende Extrapolation auf tiefe `T`.
     - **Disentangled / Relay Pass-LoRA (`--pass-lora-rank 4`):** Orthogonale pass-spezifische LoRA-Unterräume pro Pass.
  5. **Post-Hoc Router-Entropy Halting & Frontier RLVR (Priorität 5):**
     - **Entkoppelter `HaltingHead` + `scripts/train_halting.py`:** Wird strikt post-hoc bei eingefrorenem Basismodell *und* eingefrorenem Looped-Adapter trainiert (kein Readout-Entanglement!, streng kalibrierte ungewichtete BCE) — nutzt Hidden-Velocity + MoE-Router-Entropie + Expert-Jaccard-Stabilität **ohne `128k`-`lm_head`-Aufruf**.
     - **Lazy-Batch Catch-Up Adaptive Decode (`generate_tokens_adaptive`):** Einfache Tokens laufen nur auf `T=1`; erst bei einem schweren Denk-Token holt der `T_max`-Cache alle übersprungenen Tokens in **einem parallelen Batch** nach (100 % exakte GDN- & DSA-MLA-Caches, unterstützt gelernten `HaltingHead` oder trainingsfreies Router-Entropy-Early-Exit!).
     - **Loop-Leverage-Frontier-Mining & CoT-Compression-Reward (`scripts/train_stage2_rlvr.py`):** Filtert triviale `100 %`-`T=1`-Aufgaben heraus (`--frontier-k 2 --frontier-max-pass 0.50`), nutzt Zero-Padding Batched Decode (`generate_tokens_batch`, ~3,5× schneller bei `G=4`), erkennt GigaChat4s echten Turn-Terminator (`128001 = <|message_sep|>`) und belohnt korrekte `T>=2`-Lösungen mit kürzerem `<think>` (`--cot-compression-weight 0.15`).
  6. **v3 Leak-Free Dataset Curriculum + Hardware-Speedups:**
     - **`scripts/build_dataset_v3.py`:** Garantiert **0 SFT↔RLVR-Leakage**, echtes `75 %`-Langkontext-Curriculum (`>= 1536` Tokens) für Stage 1B, echte SWE-smith Patch-Turns, CoT-Bloat-Filter, 2 neue direkte Latent-State-Familien (`latent_stack_vm`, `latent_mod_chain`), Difficulty-Tagging & Pre-Tokenisierung.
     - **Deterministisches MoE-Combine (0 `atomicAdd`-Drift → `Step-0 max |dlogit| = 0.00e+00`)**, **24× Sparse Active-Expert NVFP4 Decode**, **Bit-exakter DSA-Indexer-Fast-Path** (`kv_len <= 2048`) und **Single-Output Inline-Checkpoint Router-Div** (~8,5 GB weniger Peak-VRAM bei `T=4`, sodass das volle 43,85M-v2-Training locker auf 24 GB VRAM läuft!).

---

## Schnellstart (1-Klick Full-Pipeline & Einzelbefehle)

```bash
# 1. Alle 17 Invarianten-Gates lokal testen (CPU, ~20 Sek.)
pytest -v tests/test_loop_invariants.py

# 2. Vollautomatische 6-Stage v2 + v3 Pipeline (auto-resumend: Dataset v3 -> 1A -> 1B -> RLVR -> Halting -> Eval/Export)
#    (für 96 GB BF16: --model ai-sage/GigaChat4-37B-A4B-bf16, für 24 GB NVFP4: --stage1b-seq-len 3072 --rlvr-max-train-seq-len 2560)
USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u scripts/run_v2_pipeline.py \
  --model primitive-ai/GigaChat4-37B-A4B-NVFP4 \
  --dtype bfloat16 \
  --data-dir data/stage1_v3 \
  --runs-dir runs_v2 \
  --export-dir export_v2

# 3. v2 Mini-Smoke (Training + LoopSpec Eval auf CPU)
python scripts/train_stage1.py --mini-smoke --v2 --steps 4 --grad-accum 2 --out runs/smoke_v2 --no-auto-resume
python scripts/eval_looped.py --mini-smoke --loopspec --loop-cd-adaptive --adapter runs/smoke_v2/ckpt_4.safetensors --out runs/smoke_v2/eval.json

# 4. Einzelne Stage 1A v2 auf GigaChat4 (96 GB BF16 oder 24 GB NVFP4)
python scripts/train_stage1.py \
  --model primitive-ai/GigaChat4-37B-A4B-NVFP4 \
  --preset stage1a --v2 --compile-gated-norm \
  --code-data data/stage1_v3/sft_train_2k.jsonl \
  --out runs_v2/stage1a_2k

# 5. Paired Eval mit LoopSpec (T=1 Draft -> T=3 Parallel Verify) + Adaptive LoopCD
python scripts/eval_looped.py \
  --model primitive-ai/GigaChat4-37B-A4B-NVFP4 \
  --adapter runs_v2/stage1a_2k/ckpt_600.safetensors \
  --passes 1,2,3 --loopspec --draft-k 4 --loop-cd-omega 0.15 --loop-cd-adaptive

# 6. Post-Hoc Router-Entropy Halting Head + Batched Frontier RLVR (Priorität 5)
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

## Colab-Notebooks

- `notebooks/colab_rtx6000_looped_gigachat4.ipynb` — BF16 / FP8 Pipeline für Colab G4 (RTX PRO 6000, 96 GB); **Zelle 7** ist ein eigenständiger 1-Klick-Launcher für die volle 6-Stage `v2 + stage1_v3` Pipeline (`scripts/run_v2_pipeline.py`).
- `notebooks/colab_nvfp4_turbo_looped_gigachat4.ipynb` — NVFP4 + `torch._grouped_mm` Turbo-Pipeline (auch für 24 GB GPUs wie RTX 5090M / 4090 / L4); **Zelle 7** startet ebenfalls per 1-Klick die volle 6-Stage `v2 + stage1_v3` NVFP4-Pipeline mit automatischer VRAM-Erkennung.
