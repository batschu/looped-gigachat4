#!/usr/bin/env python3
"""Decoupled Post-Hoc Router-Entropy Halting Head trainer (Priority 5A).

Trains a lightweight ``HaltingHead`` (<1 MB FP32) strictly post-hoc while keeping BOTH
the base model AND the trained LoopedGigaChat4 adapter 100% frozen (zero readout
entanglement, per *Adaptive Depth in Looped Transformers*, 2026 & *Learning When to
Invoke the Head*, 2026).

Supervision target per token ``t`` at pass ``p < T_max - 1``:
  ``y_halt(p, t) = 1.0`` iff ``argmax(logits_p[t]) == argmax(logits_{T_max}[t])``
  (optionally gated by ``KL(p_final || p_p) <= kl_tol``), else ``0.0``.

Use ``--mini-smoke`` for an end-to-end local CPU test in seconds.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from looped_gigachat4.config import GIGACHAT4_DEFAULT_MODEL_BF16, GigaChat4LoopConfig
from looped_gigachat4.data import (
    DIRECT_RETENTION_ITEMS,
    build_latent_tasks,
    build_verified_coding_split,
    encode_retention,
    encode_supervised,
    load_external_jsonl_or_parquet,
)
from looped_gigachat4.mini_gigachat4 import MiniGigaChat4Config, MiniGigaChat4ForCausalLM
from looped_gigachat4.model import LoopedGigaChat4, load_gigachat4_base
from looped_gigachat4.modules import HaltingHead


class _DummySmokeTokenizer:
    chat_template = None

    def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
        import re

        tokens = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s)
        return [3 + (sum((i + 1) * ord(ch) for i, ch in enumerate(tok)) % 240) for tok in tokens]


@torch.no_grad()
def _extract_halt_targets(
    model: LoopedGigaChat4,
    traj: Dict[str, Any],
    *,
    token_slice: slice,
    kl_tol: float = 0.0,
    chunk_size: int = 64,
) -> List[torch.Tensor]:
    """Compute binary halting labels ``y_halt[p]`` for passes ``p = 0 .. T-2`` against final pass ``T-1``."""
    core_outs: List[torch.Tensor] = traj["core_outs"]
    aux_ctx = traj["aux_ctx"]
    T = len(core_outs)
    h_final = model.head_from_core(
        core_outs[-1], aux_ctx, ablate_coda_lora=False, apply_bridge=True, logit_slice=token_slice, skip_lm_head=True
    )
    bsz, width, _ = h_final.shape
    device = h_final.device

    # Pre-decode final pass top-1 (and optionally log-probs if kl_tol > 0) chunked to stay VRAM-frugal
    final_argmax_parts: List[torch.Tensor] = []
    final_logp_parts: List[torch.Tensor] = []
    step = max(1, int(chunk_size))
    for st in range(0, width, step):
        en = min(width, st + step)
        lg_f = model._project_logits(h_final[:, st:en, :]).float()
        final_argmax_parts.append(torch.argmax(lg_f, dim=-1))
        if kl_tol > 0.0:
            final_logp_parts.append(F.log_softmax(lg_f, dim=-1))
    final_top1 = torch.cat(final_argmax_parts, dim=1)  # [B, W]

    labels: List[torch.Tensor] = []
    for p in range(T - 1):
        h_p = model.head_from_core(
            core_outs[p],
            aux_ctx,
            ablate_coda_lora=(p == 0),
            apply_bridge=(p > 0),
            logit_slice=token_slice,
            skip_lm_head=True,
        )
        ok_parts: List[torch.Tensor] = []
        for idx_c, st in enumerate(range(0, width, step)):
            en = min(width, st + step)
            lg_p = model._project_logits(h_p[:, st:en, :]).float()
            top1_match = torch.argmax(lg_p, dim=-1) == final_top1[:, st:en]
            if kl_tol > 0.0:
                lp_f = final_logp_parts[idx_c]
                lp_p = F.log_softmax(lg_p, dim=-1)
                kl = torch.sum(torch.exp(lp_f) * (lp_f - lp_p), dim=-1)
                ok_parts.append((top1_match & (kl <= float(kl_tol))).float())
            else:
                ok_parts.append(top1_match.float())
        labels.append(torch.cat(ok_parts, dim=1).to(device=device))
    return labels


def train_halting_head(
    model: LoopedGigaChat4,
    halting_head: HaltingHead,
    sequences: List[Tuple[torch.LongTensor, slice]],
    *,
    num_passes: int = 3,
    steps: int = 100,
    lr: float = 1e-3,
    kl_tol: float = 0.0,
    chunk_size: int = 64,
    threshold: float = 0.70,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train ``halting_head`` on frozen ``model`` trajectories and return summary metrics."""
    # Guarantee 100% frozen base + looped adapter (zero readout entanglement!)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    halting_head.train()
    opt = torch.optim.AdamW(halting_head.parameters(), lr=lr, weight_decay=1e-2)
    rng = random.Random(seed)
    device = next(halting_head.parameters()).device

    history: List[Dict[str, float]] = []
    for step in range(steps):
        ids, tok_slice = rng.choice(sequences)
        ids = ids.to(device=device)
        traj = model.extract_pass_trajectories(ids, num_passes=num_passes)
        labels = _extract_halt_targets(model, traj, token_slice=tok_slice, kl_tol=kl_tol, chunk_size=chunk_size)

        anchor = traj["anchor"]
        core_outs = traj["core_outs"]
        ents = traj["router_entropies"]
        jaccs = traj["router_jaccards"]
        T = len(core_outs)

        opt.zero_grad(set_to_none=True)
        losses: List[torch.Tensor] = []
        correct = 0
        total = 0
        halt_pred = 0
        halt_true_pos = 0
        p0_total = 0
        p0_halt_pred = 0
        p0_halt_tp = 0

        for p in range(T - 1):
            h_cur = core_outs[p][:, tok_slice, :].detach()
            h_prev = (anchor if p == 0 else core_outs[p - 1])[:, tok_slice, :].detach()
            e_p = ents[p][:, tok_slice].detach()
            j_p = jaccs[p][:, tok_slice].detach()
            p_frac = float(p) / float(max(1, T - 1))

            logits = halting_head(h_cur, h_prev, router_entropy=e_p, router_jaccard=j_p, pass_frac=p_frac)
            y = labels[p]

            # Strictly proper unweighted BCE keeps sigmoid(logits) calibrated to true P(agree | x)
            # so halt_threshold (e.g. 0.70 / 0.85) directly matches empirical precision!
            losses.append(F.binary_cross_entropy_with_logits(logits, y))

            with torch.no_grad():
                probs = torch.sigmoid(logits)
                pred_h = probs >= threshold
                correct += int(((probs >= 0.5) == (y >= 0.5)).sum().item())
                total += int(y.numel())
                halt_pred += int(pred_h.sum().item())
                halt_true_pos += int((pred_h & (y >= 0.5)).sum().item())
                if p == 0:
                    p0_total += int(y.numel())
                    p0_halt_pred += int(pred_h.sum().item())
                    p0_halt_tp += int((pred_h & (y >= 0.5)).sum().item())

        loss = sum(losses) / float(max(1, len(losses)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(halting_head.parameters(), 1.0)
        opt.step()

        rec = {
            "step": step,
            "loss": round(float(loss.item()), 5),
            "acc": round(correct / max(1, total), 4),
            "halt_rate": round(halt_pred / max(1, total), 4),
            "halt_precision": round(halt_true_pos / max(1, halt_pred), 4) if halt_pred > 0 else 1.0,
            "p0_halt_rate": round(p0_halt_pred / max(1, p0_total), 4),
            "p0_halt_precision": round(p0_halt_tp / max(1, p0_halt_pred), 4) if p0_halt_pred > 0 else 1.0,
        }
        history.append(rec)
        if step == 0 or (step + 1) % max(1, steps // 10) == 0 or (step + 1) == steps:
            print(
                f"[halting] step {step+1:4d}/{steps} loss={rec['loss']:.4f} "
                f"acc={rec['acc']:.3f} p0_halt={rec['p0_halt_rate']:.3f} p0_prec={rec['p0_halt_precision']:.3f}",
                flush=True,
            )

    return {
        "steps": steps,
        "initial_loss": history[0]["loss"] if history else 0.0,
        "final_loss": history[-1]["loss"] if history else 0.0,
        "final_acc": history[-1]["acc"] if history else 0.0,
        "final_halt_rate": history[-1]["halt_rate"] if history else 0.0,
        "final_halt_precision": history[-1]["halt_precision"] if history else 1.0,
        "final_p0_halt_rate": history[-1]["p0_halt_rate"] if history else 0.0,
        "final_p0_halt_precision": history[-1]["p0_halt_precision"] if history else 1.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=GIGACHAT4_DEFAULT_MODEL_BF16)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "auto"])
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--compile-gated-norm", action="store_true")
    ap.add_argument("--adapter", default=None, help="Trained LoopedGigaChat4 adapter .safetensors")
    ap.add_argument("--data", default=None, help="Optional jsonl/parquet calibration data")
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--window", type=int, default=128, help="Trailing token window per sequence")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--proj-rank", type=int, default=64)
    ap.add_argument("--mlp-dim", type=int, default=128)
    ap.add_argument("--kl-tol", type=float, default=0.0, help="Optional KL agreement tolerance alongside top-1 match")
    ap.add_argument("--threshold", type=float, default=0.70)
    ap.add_argument("--out", default="runs/halting/halting_head.safetensors")
    ap.add_argument("--backup-dir", default=None, help="Optional backup directory (e.g. Google Drive) to mirror saved head")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mini-smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)

    if args.mini_smoke:
        device = torch.device("cpu")
        mcfg = MiniGigaChat4Config(
            vocab_size=256,
            hidden_size=48,
            intermediate_size=96,
            moe_intermediate_size=24,
            num_hidden_layers=12,
            num_attention_heads=4,
            num_key_value_heads=4,
            n_routed_experts=6,
            kv_lora_rank=12,
            q_lora_rank=24,
            qk_rope_head_dim=8,
            qk_nope_head_dim=8,
            v_head_dim=8,
            qk_head_dim=16,
            full_attention_layers=[3, 7, 11],
            index_topk=8,
        )
        base = MiniGigaChat4ForCausalLM(mcfg)
        if args.adapter and Path(args.adapter).with_suffix(".json").exists():
            meta = json.loads(Path(args.adapter).with_suffix(".json").read_text(encoding="utf-8"))
            cfg = GigaChat4LoopConfig.from_dict(meta["loop_config"])
        else:
            cfg = GigaChat4LoopConfig.v2_preset(
                core_start=4, core_end=8, num_passes=3, mixer_rank=16, entry_rank=16,
                lora_rank=4, router_lora_rank=4, coda_lora_rank=4, coda_lora_layers=4,
                depth_attn_rank=12, mhc_num_streams=2, pass_specific_lora_rank=2,
                dflash_tap_layers=(1, 4, 7, 10), think_start_id=250, think_end_id=251,
            )
        model = LoopedGigaChat4(base, cfg)
        if args.adapter:
            model.load_adapters(args.adapter, strict=False)
        else:
            # Small non-zero adapter perturbation so Pass 0 vs Pass 2 have real disagreement signal
            g = torch.Generator().manual_seed(args.seed + 7)
            with torch.no_grad():
                for p in model.canonical_trainable_params().values():
                    p.add_(torch.randn(p.shape, generator=g) * 0.08)
        tok = _DummySmokeTokenizer()
        args.seq_len = 64
        args.window = 24
        args.proj_rank = 16
        args.mlp_dim = 32
        args.steps = min(args.steps, 20)
    else:
        from transformers import AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.adapter and Path(args.adapter).with_suffix(".json").exists():
            meta = json.loads(Path(args.adapter).with_suffix(".json").read_text(encoding="utf-8"))
            cfg = GigaChat4LoopConfig.from_dict(meta["loop_config"])
        else:
            cfg = GigaChat4LoopConfig()
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        base = load_gigachat4_base(
            args.model,
            dtype=args.dtype,
            attn_implementation="sdpa",
            device=device,
            load_in_4bit=args.load_in_4bit,
            compile_gated_norm=args.compile_gated_norm,
            core_start=cfg.core_start,
            core_end=cfg.core_end,
            vram_headroom_gb=5.5,
        )
        model = LoopedGigaChat4(base, cfg)
        if args.adapter:
            model.load_adapters(args.adapter, strict=False)

    # Build balanced calibration sequences (deterministically shuffled across dataset sources)
    if args.data:
        ext_rows = load_external_jsonl_or_parquet(args.data)
        random.Random(args.seed).shuffle(ext_rows)
        pool = ext_rows[:128]
    else:
        pool = build_verified_coding_split(n=12, seed=args.seed) + build_latent_tasks(n=8, seed=args.seed + 1)
    sequences: List[Tuple[torch.LongTensor, slice]] = []
    for item in pool:
        enc = encode_supervised(tok, item, seq_len=args.seq_len, enable_thinking=True, drop_truncated=False)
        if enc is not None:
            ids, plen = enc
            s_len = int(ids.shape[1])
            if s_len >= 2:
                w = min(args.window, max(1, s_len - plen), s_len - 1)
                start_idx = max(0, s_len - 1 - w)
                sequences.append((ids, slice(start_idx, s_len - 1)))
    for ret in DIRECT_RETENTION_ITEMS[:4]:
        ids = encode_retention(tok, ret, seq_len=args.seq_len, enable_thinking=False)
        s_len = int(ids.shape[1])
        if s_len >= 2:
            w = min(args.window, s_len)
            sequences.append((ids, slice(s_len - w, s_len)))
    if not sequences:
        raise RuntimeError("No valid calibration sequences available for HaltingHead training.")

    head = HaltingHead(
        hidden_size=int(model.hidden_size),
        proj_rank=args.proj_rank,
        mlp_dim=args.mlp_dim,
    ).to(device=device)

    metrics = train_halting_head(
        model,
        head,
        sequences,
        num_passes=args.num_passes,
        steps=args.steps,
        lr=args.lr,
        kl_tol=args.kl_tol,
        chunk_size=32 if args.mini_smoke else 64,
        threshold=args.threshold,
        seed=args.seed,
    )
    out_p = Path(args.out)
    head.save_checkpoint(out_p)
    if args.backup_dir:
        bdir = Path(args.backup_dir)
        bdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_p, bdir / out_p.name)
        meta_p = out_p.with_suffix(".json")
        if meta_p.exists():
            shutil.copy2(meta_p, bdir / meta_p.name)
    metrics["wall_sec"] = round(time.time() - t0, 2)
    metrics["saved"] = str(out_p)
    print(f"[halting] DONE -> {json.dumps(metrics)}", flush=True)


if __name__ == "__main__":
    main()
