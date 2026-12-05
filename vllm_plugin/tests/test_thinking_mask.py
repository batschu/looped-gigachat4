"""Thinking-mask scan vs generate_tokens / compute_thinking_token_mask."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PLUGIN = Path(__file__).resolve().parents[1]
if str(PLUGIN) not in sys.path:
    sys.path.insert(0, str(PLUGIN))

from looped_gigachat4.modules import compute_thinking_token_mask as ref_mask  # noqa: E402
from vllm_looped_gigachat4.thinking import (  # noqa: E402
    advance_think_state,
    compute_thinking_token_mask,
    scan_thinking_slots,
)

START, END = 128014, 128015


def test_prefill_matches_modules() -> None:
    ids = torch.tensor([[1, START, 7, 8, END, 9, START, 3]])
    torch.testing.assert_close(
        compute_thinking_token_mask(ids, START, END).to(torch.int),
        ref_mask(ids, START, END).to(torch.int),
    )


def test_decode_update_then_consume() -> None:
    state = False
    tokens = [1, START, 7, END, 9]
    masks = []
    for tok in tokens:
        state = advance_think_state(state, tok, START, END)
        masks.append(state)
    # start inside, end outside
    assert masks == [False, True, True, False, False]


def test_chunked_prefill_carries_slot_state() -> None:
    ids = torch.tensor([1, START, 7, 8, END, 9])
    slots = torch.zeros_like(ids)
    state = torch.zeros(4, dtype=torch.bool)
    first = scan_thinking_slots(ids[:3], slots[:3], state, START, END, reset_slots=[0])
    second = scan_thinking_slots(ids[3:], slots[3:], state, START, END)
    full = scan_thinking_slots(ids, slots, torch.zeros(4, dtype=torch.bool), START, END, reset_slots=[0])
    torch.testing.assert_close(torch.cat([first, second]).to(torch.int), full.to(torch.int))
    assert bool(full.tolist() == [False, True, True, True, False, False])


def test_position_zero_resets_slot() -> None:
    ids = torch.tensor([START, 7])
    slots = torch.zeros_like(ids)
    state = torch.ones(4, dtype=torch.bool)
    mask = scan_thinking_slots(
        ids, slots, state, START, END, positions=torch.tensor([0, 1])
    )
    assert mask.tolist() == [True, True]


def test_decode_one_token_tensorized() -> None:
    state = torch.zeros(2, dtype=torch.bool)
    slots = torch.zeros(1, dtype=torch.long)
    m0 = scan_thinking_slots(torch.tensor([START]), slots, state, START, END, positions=torch.tensor([4]))
    assert bool(m0.item()) is True
    m1 = scan_thinking_slots(torch.tensor([9]), slots, state, START, END, positions=torch.tensor([5]))
    assert bool(m1.item()) is True
    m2 = scan_thinking_slots(torch.tensor([END]), slots, state, START, END, positions=torch.tensor([6]))
    assert bool(m2.item()) is False
