# `vllm_looped_gigachat4`

Out-of-tree vLLM plugin that serves the trained LoopedGigaChat4 adapter (frozen `ai-sage/GigaChat4-37B-A4B-bf16` plus `ckpt_final.safetensors`) with extra-pass decoder shells, isolated MLA/GDN caches, and the v2 recurrent ops from `looped_gigachat4.modules`.

Stock GigaChat4 support is vendored from [vllm-project/vllm#69762](https://github.com/vllm-project/vllm/pull/69762) (`c0c9083`) because that PR is not merged in vLLM 0.34.0.

## Install

```bash
# inside the vLLM 0.34 venv
pip install --no-deps -e /path/to/looped-gigachat4/vllm_plugin
```

## Serve

`T` is fixed per process. Core/coda LoRAs are off at `T=1`.

```bash
export VLLM_LOOPED_CKPT=/path/to/ckpt_final.safetensors
export VLLM_LOOPED_NUM_PASSES=2
export VLLM_LOOPED_CD_OMEGA=0.15
export VLLM_LOOPED_OVERRIDE_GIGACHAT4=1

vllm serve ai-sage/GigaChat4-37B-A4B-bf16 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 4096
```

Or keep stock `GigaChat4ForCausalLM` and pass `--hf-overrides '{"architectures":["LoopedGigaChat4ForCausalLM"]}'`.

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `VLLM_LOOPED_CKPT` | required | Local `ckpt_final.safetensors` (JSON sidecar required) |
| `VLLM_LOOPED_NUM_PASSES` | `2` | Fixed `T`. Rejected if `> max_passes` in the checkpoint |
| `VLLM_LOOPED_CD_OMEGA` | `0.15` if `T>=2` else `0` | LoopCD-Hidden |
| `VLLM_LOOPED_CD_REF` | `prev` | `prev` or `first` |
| `VLLM_LOOPED_OVERRIDE_GIGACHAT4` | unset | Map stock architecture to the looped class |

HaltingHead and LoopSpec stay on the PyTorch path (`scripts/eval_official_benchmarks.py`).
