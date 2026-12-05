"""Thinking-span mask matching looped_gigachat4.modules.compute_thinking_token_mask."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch


def compute_thinking_token_mask(
    input_ids: torch.Tensor,
    think_start_id: int = 128014,
    think_end_id: int = 128015,
) -> torch.Tensor:
    """Boolean mask [B, S] True strictly inside ``<think>...</think>`` including the start id."""
    bsz, seq_len = input_ids.shape
    mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=input_ids.device)
    ids_cpu = input_ids.detach().cpu().tolist()
    for b in range(bsz):
        inside = False
        for t, tok in enumerate(ids_cpu[b]):
            if tok == think_start_id:
                inside = True
                mask[b, t] = True
            elif tok == think_end_id:
                mask[b, t] = False
                inside = False
            else:
                mask[b, t] = inside
    return mask


def advance_think_state(state: bool, tok: int, start_id: int, end_id: int) -> bool:
    """Decode-step update used by LoopedGigaChat4.generate_tokens (update, then consume)."""
    if tok == start_id:
        return True
    if tok == end_id:
        return False
    return bool(state)


def scan_thinking_slots(
    input_ids: torch.Tensor,
    slot_mapping: torch.Tensor,
    state: torch.Tensor,
    start_id: int,
    end_id: int,
    reset_slots: Optional[Sequence[int]] = None,
    positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Prefill/decode scan over a flattened token batch.

    Tensor-only so vLLM fullgraph compile can trace it. Start ids are inside the
    span, end ids are outside. Position 0 resets the slot (new request / first chunk).
    """
    tokens = input_ids.reshape(-1)
    slots = slot_mapping.reshape(-1).to(dtype=torch.long)
    cap = state.numel()
    safe = slots.clamp(min=0, max=max(0, cap - 1))
    if reset_slots and not torch.compiler.is_compiling():
        r = torch.as_tensor(list(reset_slots), device=state.device, dtype=torch.long)
        r = r[(r >= 0) & (r < cap)]
        if r.numel():
            state.index_fill_(0, r, False)
    if positions is not None:
        first_pos = positions.reshape(-1)[0]
        keep = state.index_select(0, safe[0:1])
        state.index_copy_(
            0,
            safe[0:1],
            torch.where(first_pos.eq(0), torch.zeros_like(keep), keep),
        )
    is_start = tokens.eq(start_id)
    is_end = tokens.eq(end_id)
    init = state.index_select(0, safe[0:1]).to(dtype=torch.int32)
    level = init + is_start.to(dtype=torch.int32).cumsum(0) - is_end.to(dtype=torch.int32).cumsum(0)
    mask = level > 0
    state.index_copy_(0, safe[-1:], mask[-1:])
    return mask


def slot_mapping_from_vllm(
    num_tokens: int,
    device: torch.device,
    max_slots: int,
) -> Tuple[torch.Tensor, List[int]]:
    """Map the current forward's tokens to request slots; collect first-chunk resets.

    Prefill of a new request must reset its slot to False. Later chunked-prefill
    chunks inherit the flag from the previous chunk end.
    """
    slots = torch.zeros(num_tokens, dtype=torch.long, device=device)
    reset: List[int] = []
    try:
        from vllm.forward_context import get_forward_context

        ctx = get_forward_context()
    except Exception:
        return slots, reset
    meta = getattr(ctx, "attn_metadata", None)
    if meta is None:
        return slots, reset
    mapping = getattr(meta, "slot_mapping", None)
    if mapping is None and hasattr(meta, "decode") and getattr(meta, "decode") is not None:
        mapping = getattr(meta.decode, "slot_mapping", None)
    if mapping is None and hasattr(meta, "prefill") and getattr(meta, "prefill") is not None:
        mapping = getattr(meta.prefill, "slot_mapping", None)
    if mapping is not None:
        flat = mapping.reshape(-1).to(device=device, dtype=torch.long)
        n = min(int(flat.numel()), num_tokens)
        slots[:n] = flat[:n].clamp(min=0, max=max(0, max_slots - 1))
    req_ids = getattr(meta, "request_ids", None) or getattr(ctx, "request_ids", None)
    computed = getattr(meta, "num_computed_tokens", None)
    if computed is None:
        computed = getattr(meta, "context_lens", None)
    if req_ids is not None and computed is not None:
        for i, n_comp in enumerate(list(computed)[: max_slots]):
            if int(n_comp) == 0:
                reset.append(int(i) if i < max_slots else 0)
    return slots, reset
