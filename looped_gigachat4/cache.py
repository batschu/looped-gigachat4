"""Per-pass isolated hybrid cache for LoopedGigaChat4.

GigaChat4 layers index directly into five state arrays on ``past_key_values``:
  - Full/DSA-MLA layers: ``key_cache[layer_idx]``, ``value_cache[layer_idx]``,
    ``index_key_cache[layer_idx]`` (via ``update`` / ``update_index_k``)
  - GatedDeltaNet layers: ``conv_states[layer_idx]``, ``recurrent_states[layer_idx]``
    (via direct list ``__getitem__`` / ``__setitem__`` AND ``has_previous_state``)

``LoopedGigaChat4DynamicCache`` allocates ``num_layers + (num_passes - 1) * L_core``
physical slots and transparently remaps ``layer_idx -> physical_slot(layer_idx, active_pass)``
whenever ``active_pass`` changes, giving each recurrent core pass 100% isolated
memory without modifying or duplicating a single frozen base decoder layer.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import weakref

import torch


class _PassSlotProxy:
    """List-like view routing ``proxy[layer_idx]`` to the active pass's physical slot.

    Uses a ``weakref.ref`` to its owning ``LoopedGigaChat4DynamicCache`` so Python's reference
    counter frees GPU KV/GDN cache tensors immediately when ``cache`` leaves scope (no cyclic
    GC leak across consecutive rollout/eval generations!).
    """

    def __init__(self, owner: "LoopedGigaChat4DynamicCache", backing: List[Optional[torch.Tensor]]) -> None:
        self._owner_ref = weakref.ref(owner)
        self._backing = backing

    def __len__(self) -> int:
        owner = self._owner_ref()
        return owner.num_layers if owner is not None else 0

    def __getitem__(self, layer_idx: int) -> Optional[torch.Tensor]:
        owner = self._owner_ref()
        if owner is None:
            raise ReferenceError("LoopedGigaChat4DynamicCache has already been freed")
        slot = owner.slot_for(layer_idx)
        return self._backing[slot]

    def __setitem__(self, layer_idx: int, value: Optional[torch.Tensor]) -> None:
        owner = self._owner_ref()
        if owner is None:
            raise ReferenceError("LoopedGigaChat4DynamicCache has already been freed")
        slot = owner.slot_for(layer_idx)
        self._backing[slot] = value


class LoopedGigaChat4DynamicCache:
    """Drop-in replacement for ``GigaChat4DynamicCache`` supporting ``T`` recurrent core passes."""

    is_compileable = False

    def __init__(
        self,
        config: Any,
        core_start: int,
        core_end: int,
        num_passes: int = 2,
    ) -> None:
        self.config = config
        self.num_layers = int(config.num_hidden_layers)
        self.core_start = int(core_start)
        self.core_end = int(core_end)
        self.num_core_layers = self.core_end - self.core_start
        self.num_passes = max(1, int(num_passes))
        self.total_slots = self.num_layers + max(0, self.num_passes - 1) * self.num_core_layers

        if hasattr(config, "layer_types"):
            self.layer_types = list(config.layer_types)
        else:
            full_set = set(getattr(config, "full_attention_layers", []))
            self.layer_types = [
                "full_attention" if i in full_set else "linear_attention"
                for i in range(self.num_layers)
            ]

        self.transformer_layers = [
            i for i in range(self.num_layers) if self.layer_types[i] == "full_attention"
        ]
        linear_layers = [i for i, kind in enumerate(self.layer_types) if kind == "linear_attention"]
        self.last_linear_layer: Optional[int] = linear_layers[-1] if linear_layers else None
        core_linear = [i for i in range(self.core_start, self.core_end) if self.layer_types[i] == "linear_attention"]
        self._last_core_linear_layer: Optional[int] = core_linear[-1] if core_linear else None

        self._active_pass: int = 0

        self._conv_states: List[Optional[torch.Tensor]] = [None] * self.total_slots
        self._recurrent_states: List[Optional[torch.Tensor]] = [None] * self.total_slots
        self._key_cache: List[Optional[torch.Tensor]] = [None] * self.total_slots
        self._value_cache: List[Optional[torch.Tensor]] = [None] * self.total_slots
        self._index_key_cache: List[Optional[torch.Tensor]] = [None] * self.total_slots

        # Direct list proxies so HF GigaChat4GatedDeltaNetWrapper works unmodified
        self.conv_states = _PassSlotProxy(self, self._conv_states)
        self.recurrent_states = _PassSlotProxy(self, self._recurrent_states)
        self.key_cache = _PassSlotProxy(self, self._key_cache)
        self.value_cache = _PassSlotProxy(self, self._value_cache)
        self.index_key_cache = _PassSlotProxy(self, self._index_key_cache)

    def set_pass(self, pass_idx: int) -> None:
        if pass_idx < 0 or pass_idx >= self.num_passes:
            raise ValueError(f"pass_idx {pass_idx} out of range [0, {self.num_passes - 1}]")
        self._active_pass = int(pass_idx)

    def slot_for(self, layer_idx: int, pass_idx: Optional[int] = None) -> int:
        p = self._active_pass if pass_idx is None else int(pass_idx)
        if p == 0 or layer_idx < self.core_start or layer_idx >= self.core_end:
            return int(layer_idx)
        return self.num_layers + (p - 1) * self.num_core_layers + (int(layer_idx) - self.core_start)

    def __len__(self) -> int:
        return self.num_layers

    def __getitem__(self, layer_idx: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        slot = self.slot_for(layer_idx)
        return self._key_cache[slot], self._value_cache[slot]

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        slot = self.slot_for(layer_idx)
        if self._key_cache[slot] is None:
            self._key_cache[slot] = key_states
            self._value_cache[slot] = value_states
        else:
            self._key_cache[slot] = torch.cat([self._key_cache[slot], key_states], dim=2)
            self._value_cache[slot] = torch.cat([self._value_cache[slot], value_states], dim=2)
        return self._key_cache[slot], self._value_cache[slot]

    def update_index_k(self, index_k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        slot = self.slot_for(layer_idx)
        if self._index_key_cache[slot] is None:
            self._index_key_cache[slot] = index_k
        else:
            self._index_key_cache[slot] = torch.cat([self._index_key_cache[slot], index_k], dim=1)
        return self._index_key_cache[slot]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        if layer_idx is None:
            idx = self.transformer_layers[0] if self.transformer_layers else 0
        else:
            idx = int(layer_idx)
            if self.layer_types[idx] != "full_attention" and self.transformer_layers:
                idx = self.transformer_layers[0]
        slot = self.slot_for(idx, pass_idx=0)
        if self._key_cache[slot] is None:
            return 0
        return int(self._key_cache[slot].shape[2])

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(self, cache_position: Any, layer_idx: int) -> Tuple[int, int]:
        query_length = int(cache_position) if isinstance(cache_position, int) else int(cache_position.shape[0])
        past_seen = self.get_seq_length(layer_idx)
        return query_length + past_seen, 0

    @property
    def has_previous_state(self) -> bool:
        """True iff the active pass has already populated its final GDN conv state."""
        if self._active_pass == 0:
            if self.last_linear_layer is None:
                return False
            return self._conv_states[self.last_linear_layer] is not None
        # For extra core passes p >= 1, check pass p's own last linear core layer
        if self._last_core_linear_layer is None:
            return False
        slot = self.slot_for(self._last_core_linear_layer, pass_idx=self._active_pass)
        return self._conv_states[slot] is not None

    def snapshot(self) -> Dict[str, Any]:
        """Deep-copy snapshot (safe against in-place ``causal_conv1d_update`` mutation)."""
        def _clone_list(xs: List[Optional[torch.Tensor]]) -> List[Optional[torch.Tensor]]:
            return [t.clone() if t is not None else None for t in xs]

        return {
            "active_pass": self._active_pass,
            "conv_states": _clone_list(self._conv_states),
            "recurrent_states": _clone_list(self._recurrent_states),
            "key_cache": _clone_list(self._key_cache),
            "value_cache": _clone_list(self._value_cache),
            "index_key_cache": _clone_list(self._index_key_cache),
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        """Restore exact cache state from a prior ``snapshot()``."""
        def _copy_into(dst: List[Optional[torch.Tensor]], src: List[Optional[torch.Tensor]]) -> None:
            for i, val in enumerate(src):
                dst[i] = val.clone() if val is not None else None

        self._active_pass = int(snap["active_pass"])
        _copy_into(self._conv_states, snap["conv_states"])
        _copy_into(self._recurrent_states, snap["recurrent_states"])
        _copy_into(self._key_cache, snap["key_cache"])
        _copy_into(self._value_cache, snap["value_cache"])
        _copy_into(self._index_key_cache, snap["index_key_cache"])

    def snapshot_for_rollback(self) -> Dict[str, Any]:
        """O(1)-KV lightweight snapshot for LoopSpec speculative rollback.

        Full-attention ``key_cache``, ``value_cache``, and ``index_key_cache`` are append-only
        (never mutated in-place), so we record only their per-slot sequence lengths while deep-cloning
        only the tiny fixed-size GatedDeltaNet ``conv_states`` and ``recurrent_states``.
        """
        def _clone_list(xs: List[Optional[torch.Tensor]]) -> List[Optional[torch.Tensor]]:
            return [t.clone() if t is not None else None for t in xs]

        return {
            "active_pass": self._active_pass,
            "conv_states": _clone_list(self._conv_states),
            "recurrent_states": _clone_list(self._recurrent_states),
            "key_lens": [int(t.shape[2]) if t is not None else -1 for t in self._key_cache],
            "val_lens": [int(t.shape[2]) if t is not None else -1 for t in self._value_cache],
            "idx_lens": [int(t.shape[1]) if t is not None else -1 for t in self._index_key_cache],
        }

    def restore_rollback(self, snap: Dict[str, Any]) -> None:
        """Restore exact cache state from ``snapshot_for_rollback()`` without copying KV tensors."""
        self._active_pass = int(snap["active_pass"])
        for i, val in enumerate(snap["conv_states"]):
            self._conv_states[i] = val.clone() if val is not None else None
        for i, val in enumerate(snap["recurrent_states"]):
            self._recurrent_states[i] = val.clone() if val is not None else None
        for i, klen in enumerate(snap["key_lens"]):
            if klen < 0:
                self._key_cache[i] = None
            elif self._key_cache[i] is not None and int(self._key_cache[i].shape[2]) != klen:
                self._key_cache[i] = self._key_cache[i][:, :, :klen, :].contiguous()
        for i, vlen in enumerate(snap["val_lens"]):
            if vlen < 0:
                self._value_cache[i] = None
            elif self._value_cache[i] is not None and int(self._value_cache[i].shape[2]) != vlen:
                self._value_cache[i] = self._value_cache[i][:, :, :vlen, :].contiguous()
        for i, ilen in enumerate(snap["idx_lens"]):
            if ilen < 0:
                self._index_key_cache[i] = None
            elif self._index_key_cache[i] is not None and int(self._index_key_cache[i].shape[1]) != ilen:
                self._index_key_cache[i] = self._index_key_cache[i][:, :ilen, :].contiguous()

    def clone(self) -> "LoopedGigaChat4DynamicCache":
        out = LoopedGigaChat4DynamicCache(
            self.config,
            core_start=self.core_start,
            core_end=self.core_end,
            num_passes=self.num_passes,
        )
        out.restore(self.snapshot())
        return out
