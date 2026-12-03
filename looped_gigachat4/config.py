"""Configuration dataclass for LoopedGigaChat4 recurrent-depth adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple


# Official ai-sage/GigaChat4-37B-A4B constants (verified from config.json & tokenizer.json)
GIGACHAT4_DEFAULT_MODEL_BF16 = "ai-sage/GigaChat4-37B-A4B-bf16"
GIGACHAT4_DEFAULT_MODEL_FP8 = "ai-sage/GigaChat4-37B-A4B"
GIGACHAT4_BOS_TOKEN_ID = 1
GIGACHAT4_EOS_TOKEN_ID = 2
GIGACHAT4_MESSAGE_SEP_ID = 128001  # <|message_sep|>\n\n — chatml v5 assistant turn terminator!
GIGACHAT4_THINK_START_ID = 128014
GIGACHAT4_THINK_END_ID = 128015
GIGACHAT4_DFLASH2_TAP_LAYERS: Tuple[int, ...] = (1, 8, 15, 22, 29)


@dataclass
class GigaChat4LoopConfig:
    """Recurrent-depth adapter configuration for GigaChat4-37B-A4B (32L, 3:1 GDN:DSA-MLA).

    Default 32-layer partition keeps whole 4-layer [3 GDN + 1 DSA-MLA] macro-blocks
    and leaves dense Layer 0 strictly inside the frozen prelude:
      - Prelude: [0..7]   (8 layers = 2 macro-blocks; runs once per token)
      - Core:    [8..19]  (12 layers = 3 macro-blocks; runs T times per token)
      - Coda:    [20..31] (12 layers; Coda LoRAs on first 8 layers [20..27])
    """

    core_start: int = 8
    core_end: int = 20
    num_passes: int = 4
    mode: str = "gated_workspace"  # "gated_workspace" | "anchor_reset" | "residual_refine"
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "routing_and_out"  # "routing_and_out" | "out_only"
    lora_moe_router: bool = True
    router_lora_rank: int = 16
    coda_lora_rank: int = 16
    coda_lora_layers: int = 8
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    enable_dflash_bridges: bool = True
    dflash_bridge_rank: int = 64
    dflash_tap_layers: Tuple[int, ...] = GIGACHAT4_DFLASH2_TAP_LAYERS
    deep_supervision: bool = True
    grad_checkpoint: bool = True
    max_passes: int = 8
    t_max: Optional[int] = None
    # LoopCD-Hidden inference-time latent contrastive extrapolation
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "prev"  # "prev" | "first"
    loop_cd_rms_match: bool = True
    loop_cd_thinking: bool = True
    loop_cd_adaptive: bool = False
    loop_cd_vel_scale: float = 0.15
    loop_cd_max_mult: float = 1.5
    think_start_id: int = GIGACHAT4_THINK_START_ID
    think_end_id: int = GIGACHAT4_THINK_END_ID
    # v2 Architecture upgrades (all default off/0 for 100% v1 checkpoint compatibility)
    token_adaptive_gates: bool = False
    enable_depth_attn: bool = False
    depth_attn_rank: int = 32
    mhc_num_streams: int = 1  # 1 = standard single stream; >=2 enables Birkhoff/Sinkhorn mHC
    mhc_sinkhorn_iters: int = 20
    pass_specific_lora_rank: int = 0  # >0 adds orthogonal per-pass Relay LoRA alongside shared LoRA
    router_ste: bool = False  # Straight-Through soft-router grad path to all 192 experts
    router_ste_tau: float = 1.0
    router_pass_bias: bool = False  # Zero-init pass/rem expert logit bias delta
    truncate_bptt_passes: int = 0  # >0 differentiates only final K passes for deep T>4 training

    def __post_init__(self) -> None:
        if self.core_start < 1:
            raise ValueError(f"core_start must be >= 1 so dense layer 0 stays in prelude, got {self.core_start}")
        if self.core_end <= self.core_start:
            raise ValueError(f"core_end ({self.core_end}) must be > core_start ({self.core_start})")
        if self.mode not in ("gated_workspace", "anchor_reset", "residual_refine"):
            raise ValueError(f"Unsupported loop mode: {self.mode!r}")
        if self.lora_targets not in ("routing_and_out", "out_only"):
            raise ValueError(f"Unsupported lora_targets: {self.lora_targets!r}")
        if self.loop_cd_ref not in ("prev", "first"):
            raise ValueError(f"Unsupported loop_cd_ref: {self.loop_cd_ref!r}")
        if self.mhc_num_streams < 1:
            raise ValueError(f"mhc_num_streams must be >= 1, got {self.mhc_num_streams}")
        if self.pass_specific_lora_rank < 0:
            raise ValueError(f"pass_specific_lora_rank must be >= 0, got {self.pass_specific_lora_rank}")
        self.dflash_tap_layers = tuple(int(x) for x in self.dflash_tap_layers)
        if self.max_passes < max(2, self.num_passes):
            self.max_passes = max(2, self.num_passes)

    @classmethod
    def v2_preset(cls, **overrides: Any) -> "GigaChat4LoopConfig":
        """Create a full v2 configuration enabling Priorities 1-4 upgrades."""
        base_kwargs: Dict[str, Any] = {
            "token_adaptive_gates": True,
            "enable_depth_attn": True,
            "depth_attn_rank": 32,
            "mhc_num_streams": 2,
            "mhc_sinkhorn_iters": 20,
            "pass_specific_lora_rank": 4,
            "router_ste": True,
            "router_ste_tau": 1.0,
            "router_pass_bias": True,
            "loop_cd_adaptive": True,
        }
        base_kwargs.update(overrides)
        return cls(**base_kwargs)

    @property
    def num_core_layers(self) -> int:
        return self.core_end - self.core_start

    @property
    def max_extra_passes(self) -> int:
        return max(1, self.max_passes - 1)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["dflash_tap_layers"] = list(self.dflash_tap_layers)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GigaChat4LoopConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        if "dflash_tap_layers" in filtered and filtered["dflash_tap_layers"] is not None:
            filtered["dflash_tap_layers"] = tuple(int(x) for x in filtered["dflash_tap_layers"])
        return cls(**filtered)
