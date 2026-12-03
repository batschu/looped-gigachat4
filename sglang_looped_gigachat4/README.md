# `sglang_looped_gigachat4` — Runtime Adapter & Serving Notes

SGLang (`sgl-project/sglang` `main`) supports `ai-sage/GigaChat4-37B-A4B` natively via `python/sglang/srt/models/gigachat4.py`.

## Runtime Pre-Folded Adapter

`modeling_looped_gigachat4.py` loads any trained `ckpt_final.safetensors` + `ckpt_final.json` and pre-folds all `(p_idx, rem_idx)` gates into `PreFoldedWorkspaceEntry` and `PreFoldedCrossPassMixer` buffers with **zero base-weight duplication** (all 192 MoE experts per layer are shared by reference across passes).

Environment variables:
- `SGLANG_LOOPED_CKPT=/path/to/ckpt_final.safetensors` (or `org/repo:ckpt_final.safetensors`)
- `SGLANG_LOOPED_NUM_PASSES=2` (`1..8`; `1` = bit-exact Stock GigaChat 4)
- `SGLANG_LOOPED_CD_OMEGA=0.15` (optional `LoopCD-Hidden` at `T=3`)
- `SGLANG_LOOPED_CD_REF=prev` (`prev` or `first`)

> **Per-pass KV/GDN Cache Note:** To serve `T >= 2` inside SGLang's continuous-batching `HybridReqToTokenPool` / `MambaPool`, each extra core pass `p in [1..T-1]` requires dedicated layer indices `32 + (p - 1) * L_core + i` in the token/mamba pools (exact same architecture as `vllm_looped_qwen38`). For single-user testing and evaluation right after training in Colab, `LoopedGigaChat4.generate_tokens(...)` works out of the box with zero SGLang patches via `LoopedGigaChat4DynamicCache`.
