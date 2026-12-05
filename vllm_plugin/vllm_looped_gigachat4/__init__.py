"""vLLM general plugin registering stock GigaChat4 and LoopedGigaChat4."""
from __future__ import annotations

import os


def _register_config() -> None:
    from vllm_looped_gigachat4.vendor.config import GigaChat4Config

    try:
        from vllm.transformers_utils import configs as vllm_configs

        setattr(vllm_configs, "GigaChat4Config", GigaChat4Config)
    except Exception:
        pass
    try:
        from vllm.transformers_utils.config import _CONFIG_REGISTRY

        _CONFIG_REGISTRY["gigachat4"] = GigaChat4Config
    except Exception:
        try:
            from vllm.transformers_utils.config import _CONFIG_REGISTRY as reg

            reg["gigachat4"] = "GigaChat4Config"
        except Exception:
            pass


def register() -> None:
    """Register architectures with lazy string imports so CUDA stays in the worker."""
    from vllm import ModelRegistry

    _register_config()
    ModelRegistry.register_model(
        "GigaChat4ForCausalLM",
        "vllm_looped_gigachat4.vendor.gigachat4:GigaChat4ForCausalLM",
    )
    ModelRegistry.register_model(
        "LoopedGigaChat4ForCausalLM",
        "vllm_looped_gigachat4.modeling:LoopedGigaChat4ForCausalLM",
    )
    if os.environ.get("VLLM_LOOPED_OVERRIDE_GIGACHAT4", "").strip() == "1":
        ModelRegistry.register_model(
            "GigaChat4ForCausalLM",
            "vllm_looped_gigachat4.modeling:LoopedGigaChat4ForCausalLM",
        )
    try:
        from vllm.model_executor.models import config as _model_cfg

        cfg_map = getattr(_model_cfg, "MODELS_CONFIG_MAP", None)
        if isinstance(cfg_map, dict) and "GigaChat4ForCausalLM" in cfg_map:
            cfg_map["LoopedGigaChat4ForCausalLM"] = cfg_map["GigaChat4ForCausalLM"]
    except Exception:
        pass
