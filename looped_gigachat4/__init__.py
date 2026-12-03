"""LoopedGigaChat4: Frozen-trunk recurrent-depth adapters for ai-sage/GigaChat4-37B-A4B."""

from .cache import LoopedGigaChat4DynamicCache
from .config import (
    GIGACHAT4_BOS_TOKEN_ID,
    GIGACHAT4_DEFAULT_MODEL_BF16,
    GIGACHAT4_DEFAULT_MODEL_FP8,
    GIGACHAT4_DFLASH2_TAP_LAYERS,
    GIGACHAT4_EOS_TOKEN_ID,
    GIGACHAT4_THINK_END_ID,
    GIGACHAT4_THINK_START_ID,
    GigaChat4LoopConfig,
)
from .model import LoopedGigaChat4, load_gigachat4_base
from .modules import (
    CoreStep,
    CrossPassMixer,
    DepthAttnRes,
    HaltingHead,
    LoopedRouterWrapper,
    ManifoldHyperMixer,
    PassLoRALinear,
    ResidualTapBridge,
    WorkspaceEntry,
    apply_loop_cd_hidden,
    compute_router_jaccard,
    compute_thinking_token_mask,
    sinkhorn_knopp,
)

__all__ = [
    "GIGACHAT4_BOS_TOKEN_ID",
    "GIGACHAT4_DEFAULT_MODEL_BF16",
    "GIGACHAT4_DEFAULT_MODEL_FP8",
    "GIGACHAT4_DFLASH2_TAP_LAYERS",
    "GIGACHAT4_EOS_TOKEN_ID",
    "GIGACHAT4_THINK_END_ID",
    "GIGACHAT4_THINK_START_ID",
    "GigaChat4LoopConfig",
    "LoopedGigaChat4",
    "load_gigachat4_base",
    "LoopedGigaChat4DynamicCache",
    "PassLoRALinear",
    "LoopedRouterWrapper",
    "WorkspaceEntry",
    "CrossPassMixer",
    "DepthAttnRes",
    "ManifoldHyperMixer",
    "HaltingHead",
    "ResidualTapBridge",
    "CoreStep",
    "apply_loop_cd_hidden",
    "compute_router_jaccard",
    "compute_thinking_token_mask",
    "sinkhorn_knopp",
]
