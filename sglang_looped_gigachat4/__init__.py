"""SGLang plugin package for LoopedGigaChat4 (``ai-sage/GigaChat4-37B-A4B``)."""

from .modeling_looped_gigachat4 import (
    LoopedGigaChat4RuntimeAdapter,
    PreFoldedCrossPassMixer,
    PreFoldedWorkspaceEntry,
    load_loop_adapter_from_env,
)

__all__ = [
    "LoopedGigaChat4RuntimeAdapter",
    "PreFoldedWorkspaceEntry",
    "PreFoldedCrossPassMixer",
    "load_loop_adapter_from_env",
]
