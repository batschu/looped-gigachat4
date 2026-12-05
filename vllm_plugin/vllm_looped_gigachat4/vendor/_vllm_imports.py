"""Resolve vLLM internal modules that moved between package layouts."""
from __future__ import annotations

import importlib
from typing import Any


def _import_attr(module_names: tuple[str, ...], attr: str) -> Any:
    last: Exception | None = None
    for name in module_names:
        try:
            mod = importlib.import_module(name)
            return getattr(mod, attr)
        except (ModuleNotFoundError, AttributeError) as exc:
            last = exc
    raise ImportError(f"Could not import {attr!r} from {module_names}") from last


_MODEL_ROOTS = (
    "vllm.model_executor.models",
    "vllm.models",
)

DeepSeekV2FusedQkvAProjLinear = _import_attr(
    tuple(f"{root}.deepseek_v2" for root in _MODEL_ROOTS),
    "DeepSeekV2FusedQkvAProjLinear",
)

_iface = None
_iface_err: Exception | None = None
for _root in _MODEL_ROOTS:
    try:
        _iface = importlib.import_module(f"{_root}.interfaces")
        break
    except ModuleNotFoundError as exc:
        _iface_err = exc
if _iface is None:
    raise ImportError("Could not import vLLM model interfaces") from _iface_err

EagleModelMixin = getattr(_iface, "EagleModelMixin")
HasInnerState = getattr(_iface, "HasInnerState")
IsHybrid = getattr(_iface, "IsHybrid")
MixtureOfExperts = getattr(_iface, "MixtureOfExperts")
SupportsEagle3 = getattr(_iface, "SupportsEagle3")
SupportsPP = getattr(_iface, "SupportsPP")

_utils = None
_utils_err: Exception | None = None
for _root in _MODEL_ROOTS:
    try:
        _utils = importlib.import_module(f"{_root}.utils")
        break
    except ModuleNotFoundError as exc:
        _utils_err = exc
if _utils is None:
    raise ImportError("Could not import vLLM model utils") from _utils_err

AutoWeightsLoader = _utils.AutoWeightsLoader
PPMissingLayer = _utils.PPMissingLayer
extract_layer_index = _utils.extract_layer_index
is_pp_missing_parameter = _utils.is_pp_missing_parameter
make_empty_intermediate_tensors_factory = _utils.make_empty_intermediate_tensors_factory
make_layers = _utils.make_layers
maybe_prefix = _utils.maybe_prefix
sequence_parallel_chunk = _utils.sequence_parallel_chunk
spec_decode_needs_target_embed = _utils.spec_decode_needs_target_embed
