#!/usr/bin/env python3
"""Stage 1A (2k) & Stage 1B (4k) LoopedGigaChat4 PyTorch/CUDA trainer.

Faithfully mirrors ``jasontitus/loopedqwen``'s ``train_loop.py`` / ``train_flash_loop.py``
and ``alesha-pro/Looped-Qwen3.8-Flash-Next``'s training recipe:
  - 100% frozen ``ai-sage/GigaChat4-37B-A4B-bf16`` (default on 96 GB RTX PRO 6000) or FP8
  - Detached frozen stem (``compute_stem``) running Prelude + Pass-0 Core once outside autograd
  - Random depth sampling ``T in {2, 3, 4}`` + quadratic multi-pass deep supervision
  - Chunked checkpointed CE + top-K sparse KL + one-sided ``</think>`` (ID 128015) stop-guard
    (``lam_stop = 0.50``) + DFlash2 hidden-tap alignment (``lam_dflash = 0.02``)
  - 4 optimizer parameter groups (zero weight decay on all 1D norms/gates/pass_delta/rem_delta)
  - Built-in Step-0 identity self-check before step 0
  - Atomic Drive-safe ``--auto-resume`` (full AdamW + RNG + step counter) & optional ``--backup-dir``

Use ``--mini-smoke`` to test the full training + checkpoint + auto-resume loop locally on CPU in seconds.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from looped_gigachat4.config import (
    GIGACHAT4_DEFAULT_MODEL_BF16,
    GIGACHAT4_DFLASH2_TAP_LAYERS,
    GIGACHAT4_THINK_END_ID,
    GIGACHAT4_THINK_START_ID,
    GigaChat4LoopConfig,
)
from looped_gigachat4.data import (
    DIRECT_RETENTION_ITEMS,
    build_latent_tasks,
    build_verified_coding_split,
    encode_retention,
    encode_supervised,
    load_external_jsonl_or_parquet,
)
from looped_gigachat4.losses import (
    chunked_sparse_kl_loss,
    compute_error_gated_kl_weights,
    dflash_tap_alignment_loss,
    extract_topk_teacher_chunked,
    lr_at,
    monotonic_pass_margin_loss,
    pass_weights,
    router_pass_diversity_loss,
    sample_depth,
)
from looped_gigachat4.mini_gigachat4 import MiniGigaChat4Config, MiniGigaChat4ForCausalLM
from looped_gigachat4.model import LoopedGigaChat4, load_gigachat4_base


class _DummySmokeTokenizer:
    chat_template = None

    def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
        import re

        tokens = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s)
        out: List[int] = []
        for tok in tokens:
            h = sum((i + 1) * ord(ch) for i, ch in enumerate(tok))
            out.append(3 + (h % 240))
        return out


def _mirror_to_backup(src: Path, backup_dir: Optional[Path]) -> None:
    if backup_dir is None or not src.exists():
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    dst = backup_dir / src.name
    tmp = backup_dir / f".{src.name}.tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _load_base_and_tokenizer(args: argparse.Namespace) -> Tuple[torch.nn.Module, Any, torch.device, Tuple[int, ...], int]:
    if args.mini_smoke:
        device = torch.device("cpu")
        torch.manual_seed(args.seed)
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
        base = MiniGigaChat4ForCausalLM(mcfg).to(device)
        tok = _DummySmokeTokenizer()
        return base, tok, device, (1, 4, 7, 10), 251

    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[init] Loading tokenizer & frozen base model: {args.model} "
        f"(dtype={args.dtype}, 4bit={args.load_in_4bit}, device={device})",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    base = load_gigachat4_base(
        args.model,
        dtype=args.dtype,
        attn_implementation=args.attn_impl,
        device=device,
        load_in_4bit=args.load_in_4bit,
        compile_gated_norm=args.compile_gated_norm,
        core_start=args.core_start,
        core_end=args.core_end,
    )

    n_layers = int(base.config.num_hidden_layers)
    valid_taps = tuple(l for l in GIGACHAT4_DFLASH2_TAP_LAYERS if 0 <= l < n_layers)
    return base, tok, device, valid_taps, GIGACHAT4_THINK_END_ID


def _build_optimizer(
    model: LoopedGigaChat4,
    lr: float,
    lora_lr: float,
    weight_decay: float = 0.01,
) -> Tuple[torch.optim.AdamW, List[float]]:
    params = model.canonical_trainable_params()

    def _is_lora(k: str) -> bool:
        return ("lora_" in k) or ("pass_delta" in k) or ("rem_delta" in k) or ("router_bias" in k)

    groups_spec = [
        ("gate_nowd", lr, 0.0, [p for k, p in params.items() if not _is_lora(k) and LoopedGigaChat4.is_no_weight_decay_key(k)]),
        ("gate_wd", lr, weight_decay, [p for k, p in params.items() if not _is_lora(k) and not LoopedGigaChat4.is_no_weight_decay_key(k)]),
        ("lora_wd", lora_lr, weight_decay, [p for k, p in params.items() if _is_lora(k) and not LoopedGigaChat4.is_no_weight_decay_key(k)]),
        ("lora_nowd", lora_lr, 0.0, [p for k, p in params.items() if _is_lora(k) and LoopedGigaChat4.is_no_weight_decay_key(k)]),
    ]
    param_groups = []
    base_lrs = []
    for name, g_lr, g_wd, plist in groups_spec:
        if not plist:
            continue
        param_groups.append({"name": name, "params": plist, "lr": g_lr, "weight_decay": g_wd})
        base_lrs.append(g_lr)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    return opt, base_lrs


def _verify_step0_identity(model: LoopedGigaChat4, device: torch.device) -> None:
    model.eval()
    ids = torch.tensor([[1, 42, 17, 99, 55, 13, 88, 21]], dtype=torch.long, device=device)
    with torch.no_grad():
        lg1 = model(ids, num_passes=1).float()
        lg2 = model(ids, num_passes=2).float()
        diff = torch.max(torch.abs(lg1 - lg2)).item()
    print(f"[verify] Step-0 T=1 vs T=2 max |dlogit| = {diff:.2e}", flush=True)
    if diff > 1e-3:
        raise RuntimeError(f"Step-0 identity check failed (max |dlogit|={diff})!")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=GIGACHAT4_DEFAULT_MODEL_BF16, help="HF model ID or local path")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "auto"])
    ap.add_argument("--load-in-4bit", action="store_true", help="Load BF16 base in 4-bit NF4 via bitsandbytes")
    ap.add_argument("--compile-gated-norm", action="store_true", help="Fuse all 145 GigaChat4GatedNorm layers with shared torch.compile")
    ap.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--preset", default="custom", choices=["custom", "stage1a", "stage1b"])
    ap.add_argument("--resume", default=None, help="Warm-start adapter .safetensors checkpoint")
    ap.add_argument("--core-start", type=int, default=8)
    ap.add_argument("--core-end", type=int, default=20)
    ap.add_argument("--coda-lora-layers", type=int, default=8)
    ap.add_argument("--mode", default="gated_workspace", choices=["gated_workspace", "anchor_reset", "residual_refine"])
    ap.add_argument("--lora-targets", default="routing_and_out", choices=["routing_and_out", "out_only"])
    ap.add_argument("--mixer-rank", type=int, default=128)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--router-lora-rank", type=int, default=16)
    ap.add_argument("--no-router-lora", action="store_true")
    ap.add_argument("--no-fast-moe", action="store_true")

    # v2 Architecture & Loss Upgrades (Priorities 1-4; all default off for 100% v1 compat)
    ap.add_argument("--v2", action="store_true", help="Enable full LoopedGigaChat4 v2 architecture & loss suite")
    ap.add_argument("--token-adaptive-gates", action="store_true", help="Token-adaptive SwiGLU gates in WorkspaceEntry & CrossPassMixer")
    ap.add_argument("--depth-attn", action="store_true", help="Enable Depth-Wise Attention Residuals (AttnRes / Block-Bank)")
    ap.add_argument("--depth-attn-rank", type=int, default=32)
    ap.add_argument("--mhc-streams", type=int, default=1, help="Manifold-Constrained Hyper-Connection stream count (1=off, 2 or 4=mHC)")
    ap.add_argument("--pass-lora-rank", type=int, default=0, help="Orthogonal per-pass Relay LoRA rank (e.g. 4)")
    ap.add_argument("--router-ste", action="store_true", help="Straight-Through soft-router gradient path to all 192 experts")
    ap.add_argument("--router-pass-bias", action="store_true", help="Zero-init per-pass expert logit bias deltas")
    ap.add_argument("--kl-error-gate-alpha", type=float, default=0.0, help="Error-Gated KL decay alpha on T=1 CE (e.g. 1.0 in v2)")
    ap.add_argument("--lam-mono", type=float, default=0.0, help="Monotonic pass-to-pass CE margin loss weight (e.g. 0.10 in v2)")
    ap.add_argument("--mono-margin", type=float, default=0.02)
    ap.add_argument("--lam-router-div", type=float, default=0.0, help="Gentle cross-pass MoE router diversity loss weight (e.g. 0.01 in v2)")
    ap.add_argument("--router-div-cos", type=float, default=0.85, help="Target cosine ceiling between Pass 0 and Pass p>=1 router probs")
    ap.add_argument("--truncate-bptt", type=int, default=0, help="Differentiate only final K passes when training deep T>4")
    ap.add_argument("--log-router-stats", action="store_true", help="Log cross-pass MoE Jaccard overlap & router entropy")

    # Training schedule (Qwen Stage 1A defaults; override or pass --preset stage1b)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--max-train-passes", type=int, default=4)
    ap.add_argument("--force-passes", type=int, default=0)
    ap.add_argument("--t2-prob", type=float, default=0.45)
    ap.add_argument("--multi-coda-ds", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-lr", type=float, default=3e-5)
    ap.add_argument("--lam-kl", type=float, default=0.20)
    ap.add_argument("--lam-stop", type=float, default=0.50)
    ap.add_argument("--lam-dflash", type=float, default=0.02)
    ap.add_argument("--kl-window", type=int, default=128)
    ap.add_argument("--kl-topk", type=int, default=64)
    ap.add_argument("--kl-on-direct", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--kl-on-all", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ret-frac", type=float, default=0.25)
    ap.add_argument("--thinking-mix", type=float, default=0.75)
    ap.add_argument("--ce-chunk-size", type=int, default=128)
    ap.add_argument("--kl-chunk-size", type=int, default=64)
    ap.add_argument("--drop-truncated", action=argparse.BooleanOptionalAction, default=True)

    # Data
    ap.add_argument("--code-data", default=None, help="Path to sft_train_2k.jsonl / sft_train_4k.jsonl")
    ap.add_argument("--ext-coding-frac", type=float, default=0.80)
    ap.add_argument("--difficulty-weighted", action="store_true", help="Sample hard/medium/easy external items with 1.5/1.0/0.6 weights (auto-on in --v2)")
    ap.add_argument("--n-coding", type=int, default=400)
    ap.add_argument("--n-latent", type=int, default=200)

    # Checkpointing & Colab Drive safety
    ap.add_argument("--out", default="runs/stage1a_2k")
    ap.add_argument("--backup-dir", default=None, help="Optional Google Drive mirror dir for checkpoints & resume")
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--resume-every", type=int, default=10)
    ap.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--verify-step0", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mini-smoke", action="store_true", help="Fast local CPU smoke run on MiniGigaChat4")
    args = ap.parse_args()

    # Presets only fill values the caller did NOT pass explicitly on the CLI, so e.g. the pipeline's
    # ``--seq-len 3072`` for 24 GB GPUs is honoured instead of being silently reset to 4096.
    explicit = {a.split("=", 1)[0].lstrip("-").replace("-", "_") for a in sys.argv[1:] if a.startswith("--")}
    preset_vals: Dict[str, Any] = {}
    if args.preset == "stage1a":
        preset_vals = dict(steps=600, seq_len=2048, grad_accum=4, lr=1e-4, lora_lr=3e-5, t2_prob=0.45, thinking_mix=0.75)
    elif args.preset == "stage1b":
        preset_vals = dict(steps=600, seq_len=4096, grad_accum=2, lr=2e-5, lora_lr=7e-6, t2_prob=0.65, thinking_mix=0.80)
    for k, v in preset_vals.items():
        if k not in explicit:
            setattr(args, k, v)

    # Apply v2 preset defaults (explicit CLI flags override)
    if args.v2:
        args.token_adaptive_gates = True
        args.depth_attn = True
        if args.mhc_streams <= 1:
            args.mhc_streams = 2
        if args.pass_lora_rank <= 0:
            args.pass_lora_rank = 2 if args.mini_smoke else 4
        args.router_ste = True
        args.router_pass_bias = True
        if args.kl_error_gate_alpha <= 0.0:
            args.kl_error_gate_alpha = 1.0
        if args.lam_mono <= 0.0:
            args.lam_mono = 0.10
        if args.lam_router_div <= 0.0:
            args.lam_router_div = 0.01
        args.log_router_stats = True
        args.difficulty_weighted = True

    if args.mini_smoke:
        args.core_start = 4
        args.core_end = 8
        args.coda_lora_layers = 4
        args.mixer_rank = 16
        args.lora_rank = 4
        args.router_lora_rank = 4
        args.depth_attn_rank = min(args.depth_attn_rank, 12)
        if args.pass_lora_rank > 2:
            args.pass_lora_rank = 2
        args.seq_len = 256
        args.kl_window = 32
        args.kl_topk = 16
        args.ce_chunk_size = 32
        args.kl_chunk_size = 16
        args.n_coding = 16
        args.n_latent = 8
        args.drop_truncated = False

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Pre-read resumed loop_config BEFORE loading base model so NVFP4 VRAM residency uses exact core_start/core_end
    resume_cfg_loaded: Optional[GigaChat4LoopConfig] = None
    resume_meta_path = Path(args.resume).with_suffix(".json") if args.resume else None
    if resume_meta_path is not None and resume_meta_path.exists():
        rmeta = json.loads(resume_meta_path.read_text(encoding="utf-8"))
        if "loop_config" in rmeta:
            resume_cfg_loaded = GigaChat4LoopConfig.from_dict(rmeta["loop_config"])
            args.core_start = resume_cfg_loaded.core_start
            args.core_end = resume_cfg_loaded.core_end

    base, tok, device, valid_taps, stop_token_id = _load_base_and_tokenizer(args)
    if resume_cfg_loaded is not None:
        cfg = resume_cfg_loaded
        cfg.num_passes = args.max_train_passes
        cfg.deep_supervision = True
        cfg.grad_checkpoint = True
        cfg.max_passes = max(8, args.max_train_passes, cfg.max_passes)
        if args.truncate_bptt > 0:
            cfg.truncate_bptt_passes = args.truncate_bptt
        print(f"[init] Adopted saved loop_config from {resume_meta_path}", flush=True)
    else:
        cfg = GigaChat4LoopConfig(
            core_start=args.core_start,
            core_end=args.core_end,
            num_passes=args.max_train_passes,
            mode=args.mode,
            mixer_rank=args.mixer_rank,
            entry_rank=args.mixer_rank,
            lora_rank=args.lora_rank,
            lora_targets=args.lora_targets,
            lora_moe_router=not args.no_router_lora,
            router_lora_rank=args.router_lora_rank,
            coda_lora_rank=args.lora_rank,
            coda_lora_layers=args.coda_lora_layers,
            enable_dflash_bridges=args.lam_dflash > 0.0,
            dflash_tap_layers=valid_taps,
            deep_supervision=True,
            grad_checkpoint=True,
            max_passes=max(8, args.max_train_passes),
            think_start_id=250 if args.mini_smoke else GIGACHAT4_THINK_START_ID,
            think_end_id=stop_token_id,
            token_adaptive_gates=args.token_adaptive_gates,
            enable_depth_attn=args.depth_attn,
            depth_attn_rank=args.depth_attn_rank,
            mhc_num_streams=args.mhc_streams,
            pass_specific_lora_rank=args.pass_lora_rank,
            router_ste=args.router_ste,
            router_pass_bias=args.router_pass_bias,
            truncate_bptt_passes=args.truncate_bptt,
            loop_cd_adaptive=args.v2,
        )
    model = LoopedGigaChat4(base, cfg, fast_moe_dispatch=not args.no_fast_moe)
    if args.resume:
        miss, unexp = model.load_adapters(args.resume, strict=False)
        print(f"[init] Warm-started adapters from {args.resume}", flush=True)
        if miss or unexp:
            print(f"[warn] Warm-start key diff: missing={len(miss)} ({miss[:4]}), unexpected={len(unexp)} ({unexp[:4]})", flush=True)
    elif args.verify_step0:
        _verify_step0_identity(model, device)

    print(
        f"[init] LoopedGigaChat4 ready: {model.num_trainable_parameters():,} trainable FP32 params "
        f"(~{model.num_trainable_parameters() * 4 / 1e6:.1f} MB) | fp8_autograd_patched={model._num_fp8_patched}",
        flush=True,
    )

    opt, base_lrs = _build_optimizer(model, lr=args.lr, lora_lr=args.lora_lr)

    # Restore from atomic auto-resume bundle if present (check local out_dir, else backup_dir)
    resume_path = out_dir / "_resume_state.pt"
    if not resume_path.exists() and backup_dir is not None and (backup_dir / "_resume_state.pt").exists():
        shutil.copy2(backup_dir / "_resume_state.pt", resume_path)

    start_step = 0
    if args.auto_resume and resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        start_step = int(state["next_step"])
        with torch.no_grad():
            for k, p in model.canonical_trainable_params().items():
                if k in state["adapters"]:
                    p.copy_(state["adapters"][k].to(device=p.device, dtype=p.dtype))
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["py_rng"])
        torch.set_rng_state(state["torch_rng"])
        print(f"[resume] Restored exact training state at step {start_step} from {resume_path}", flush=True)

    # Build/load data pools (v3-aware: diverse Direct retention + difficulty-weighted sampling + pre-tokenized fast path)
    coding_items = build_verified_coding_split(n=args.n_coding, seed=args.seed)
    latent_items = build_latent_tasks(n=args.n_latent, seed=args.seed + 1)
    ext_items = load_external_jsonl_or_parquet(args.code_data) if args.code_data else []
    ext_direct = [x for x in ext_items if x.get("is_direct")]
    ret_bank = list(DIRECT_RETENTION_ITEMS) + ext_direct[: min(400, len(ext_direct))] + coding_items[: min(50, len(coding_items))]

    diff_w_map = {"hard": 1.5, "medium": 1.0, "easy": 0.6}
    ext_weights: Optional[List[float]] = None
    if args.difficulty_weighted and ext_items:
        ext_weights = [diff_w_map.get(str(x.get("difficulty", "medium")).lower(), 1.0) for x in ext_items]
    n_pretok = sum(1 for x in ext_items if "input_ids" in x and "prompt_len" in x)
    print(
        f"[data] Pools: ext={len(ext_items)} (pretok={n_pretok}, diff_weighted={ext_weights is not None}), "
        f"coding={len(coding_items)}, latent={len(latent_items)}, ret={len(ret_bank)}",
        flush=True,
    )

    log_path = out_dir / "train.jsonl"
    use_dflash = args.lam_dflash > 0.0 and len(valid_taps) > 0
    trainable_list = list(model.canonical_trainable_params().values())

    model.train()
    with log_path.open("a", encoding="utf-8") as logf:
        for step in range(start_step, args.steps):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)

            step_losses: List[float] = []
            step_ces: List[float] = []
            step_kls: List[float] = []
            step_taps: List[float] = []
            step_monos: List[float] = []
            step_rdivs: List[float] = []
            step_rjaccs: List[float] = []
            step_rents: List[float] = []
            sampled_ts: List[int] = []

            want_router_telemetry = bool(args.lam_router_div > 0.0 or args.log_router_stats)
            micro_n = max(1, int(args.grad_accum))
            inv_micro = 1.0 / float(micro_n)

            for _ in range(micro_n):
                T = args.force_passes if args.force_passes > 0 else sample_depth(rng, args.max_train_passes, args.t2_prob)
                sampled_ts.append(T)
                weights = pass_weights(T, final_only=not args.multi_coda_ds)
                active_passes = [p for p, w in enumerate(weights) if w > 0.0]

                use_think = rng.random() < args.thinking_mix
                is_ret = rng.random() < args.ret_frac and bool(ret_bank)

                if is_ret:
                    if ext_items and rng.random() < 0.35:
                        item = rng.choice(ext_items)
                    else:
                        item = rng.choice(ret_bank)
                    ids = encode_retention(tok, item, args.seq_len, enable_thinking=use_think)
                    prompt_len = 0
                    chosen_think = use_think
                else:
                    ext_p = float(args.ext_coding_frac) if ext_items else 0.0
                    code_cut = ext_p + 0.60 * (1.0 - ext_p)
                    encoded = None
                    chosen_think = use_think
                    for _try in range(16):
                        r_pool = rng.random()
                        if ext_items and r_pool < ext_p:
                            cand = rng.choices(ext_items, weights=ext_weights, k=1)[0] if ext_weights is not None else rng.choice(ext_items)
                        elif r_pool < code_cut:
                            cand = rng.choice(coding_items)
                        else:
                            cand = rng.choice(latent_items)
                        cand_think = bool(cand.get("reasoning")) and (not cand.get("is_direct", False)) and use_think
                        encoded = encode_supervised(
                            tok,
                            cand,
                            args.seq_len,
                            enable_thinking=cand_think,
                            drop_truncated=args.drop_truncated,
                        )
                        if encoded is not None:
                            chosen_think = cand_think
                            break
                    if encoded is None:
                        chosen_think = False
                        for fb in (rng.choice(DIRECT_RETENTION_ITEMS), rng.choice(latent_items)):
                            encoded = encode_supervised(
                                tok, fb, args.seq_len, enable_thinking=False, drop_truncated=False
                            )
                            if encoded is not None:
                                break
                    if encoded is None:
                        # Last-resort synthetic sequence so long-prompt edge cases never crash a run
                        fb_ids = encode_retention(tok, rng.choice(DIRECT_RETENTION_ITEMS), args.seq_len, enable_thinking=False)
                        encoded = (fb_ids, max(1, fb_ids.shape[1] // 2))
                    ids, prompt_len = encoded

                ids = ids.to(device=device)
                seq_len = int(ids.shape[1])

                # 1. Detached frozen stem (Prelude + Pass-0 Core) outside autograd
                need_taps = use_dflash and is_ret
                anchor, s0, stem_cap, aux_ctx = model.compute_stem(
                    ids,
                    capture_layers=valid_taps if need_taps else None,
                    capture_router_stats=want_router_telemetry,
                )

                # 2. Extract T=1 teacher top-K logprobs (+ exact full-sequence ref_ce0 for Mono & per-token CE for Error-Gated KL)
                ref_idx = ref_top_lp = ref_stop_lp = ref_taps = ref_token_ce = ref_ce0 = None
                step_is_direct = (not is_ret) and (not chosen_think)
                want_ret_kl = is_ret and args.lam_kl > 0.0
                want_sup_kl = (not is_ret) and args.lam_kl > 0.0 and (args.kl_on_all or (step_is_direct and args.kl_on_direct))
                want_error_gate = (not is_ret) and args.kl_error_gate_alpha > 0.0
                want_mono_ref = (not is_ret) and args.lam_mono > 0.0

                ce_slice = slice(max(0, seq_len - args.kl_window), seq_len) if is_ret else slice(prompt_len - 1, -1)
                if want_ret_kl or need_taps or want_sup_kl or want_mono_ref:
                    with torch.no_grad():
                        kl_len = (seq_len - max(0, seq_len - args.kl_window)) if is_ret else (seq_len - prompt_len)
                        kl_w = min(args.kl_window, kl_len)
                        kl_slice = slice(seq_len - kl_w, seq_len) if is_ret else slice(seq_len - 1 - kl_w, seq_len - 1)
                        kl_targets = ids[:, seq_len - kl_w : seq_len] if (want_error_gate and want_sup_kl) else None
                        # Run teacher Coda ONCE on ce_slice when mono ref is needed so ref_ce0 matches pass_ces apples-to-apples!
                        teacher_slice = ce_slice if want_mono_ref else kl_slice
                        was_tr = model.training
                        model.eval()
                        if need_taps:
                            ref_normed_t, coda_taps = model.head_from_core(
                                s0,
                                aux_ctx,
                                ablate_coda_lora=True,
                                apply_bridge=False,
                                logit_slice=teacher_slice,
                                skip_lm_head=True,
                                capture_layers=valid_taps,
                            )
                            ref_taps = {**stem_cap, **coda_taps}
                        else:
                            ref_normed_t = model.head_from_core(
                                s0,
                                aux_ctx,
                                ablate_coda_lora=True,
                                apply_bridge=False,
                                logit_slice=teacher_slice,
                                skip_lm_head=True,
                            )
                        if want_mono_ref:
                            ref_ce0 = model.chunked_lm_ce_loss(
                                ref_normed_t, ids[:, prompt_len:], chunk_size=args.ce_chunk_size
                            ).detach()
                        if want_ret_kl or want_sup_kl:
                            ref_normed = ref_normed_t[:, -kl_w:, :] if want_mono_ref else ref_normed_t
                            if kl_targets is not None:
                                ref_idx, ref_top_lp, ref_stop_lp, ref_token_ce = extract_topk_teacher_chunked(
                                    model._project_logits,
                                    ref_normed,
                                    k=args.kl_topk,
                                    chunk_size=args.kl_chunk_size,
                                    stop_token_id=stop_token_id if args.lam_stop > 0.0 else None,
                                    targets=kl_targets,
                                    return_token_ce=True,
                                )
                            else:
                                ref_idx, ref_top_lp, ref_stop_lp = extract_topk_teacher_chunked(
                                    model._project_logits,
                                    ref_normed,
                                    k=args.kl_topk,
                                    chunk_size=args.kl_chunk_size,
                                    stop_token_id=stop_token_id if args.lam_stop > 0.0 else None,
                                )
                        if was_tr:
                            model.train()

                # 3. Forward passes p = 1..T-1 + Coda inside autograd with grad checkpointing.
                # Attach router diversity loss inline inside each single-output checkpoint frame
                # so sequential backward never unpacks all (T-1)*L_core frames simultaneously!
                single_final = active_passes == [T - 1]
                fwd_out = model.forward_from_stem(
                    anchor,
                    s0,
                    aux_ctx,
                    num_passes=T,
                    deep_supervision=not single_final,
                    decode_passes=None if single_final else active_passes,
                    logit_slice=ce_slice,
                    skip_lm_head=True,
                    capture_layers=valid_taps if need_taps else None,
                    stem_captured=stem_cap if need_taps else None,
                    capture_router_stats=want_router_telemetry,
                    keep_router_probs_grad=False,
                    inline_router_div_weight=(inv_micro * args.lam_router_div) if args.lam_router_div > 0.0 else 0.0,
                    inline_router_div_target_cos=args.router_div_cos,
                )
                if need_taps:
                    head_raw, cur_taps = fwd_out
                else:
                    head_raw, cur_taps = fwd_out, None
                head_list = ([None] * (T - 1) + [head_raw]) if single_final else head_raw

                total_loss = torch.zeros((), dtype=torch.float32, device=device)
                ce_val = 0.0
                kl_val = 0.0
                tap_val = 0.0
                mono_val = 0.0
                rdiv_val = 0.0

                if not is_ret:
                    targets = ids[:, prompt_len:]
                    ce_sum = torch.zeros((), dtype=torch.float32, device=device)
                    pass_ces: List[torch.Tensor] = []
                    for p in active_passes:
                        hp = head_list[p]
                        if hp is None:
                            continue
                        ce_p = model.chunked_lm_ce_loss(hp, targets, chunk_size=args.ce_chunk_size)
                        pass_ces.append(ce_p)
                        ce_sum = ce_sum + weights[p] * ce_p
                    total_loss = total_loss + ce_sum
                    ce_val = float(ce_sum.detach().item())

                    if args.lam_mono > 0.0 and pass_ces:
                        mono_l = monotonic_pass_margin_loss(pass_ces, ref_ce0=ref_ce0, margin=args.mono_margin)
                        total_loss = total_loss + args.lam_mono * mono_l
                        mono_val = float(mono_l.detach().item())

                if is_ret and ref_idx is not None and ref_top_lp is not None:
                    kl_sum = torch.zeros((), dtype=torch.float32, device=device)
                    kl_w = int(ref_idx.shape[1])
                    for p in active_passes:
                        hp = head_list[p]
                        if hp is None:
                            continue
                        kl_p = chunked_sparse_kl_loss(
                            model._project_logits,
                            hp[:, -kl_w:, :],
                            ref_idx,
                            ref_top_lp,
                            chunk_size=args.kl_chunk_size,
                            stop_token_id=stop_token_id,
                            ref_stop_lp=ref_stop_lp,
                            lam_stop=args.lam_stop,
                            use_checkpoint=True,
                        )
                        kl_sum = kl_sum + weights[p] * kl_p
                    total_loss = total_loss + args.lam_kl * kl_sum
                    kl_val = float(kl_sum.detach().item())
                elif want_sup_kl and ref_idx is not None and ref_top_lp is not None:
                    h_last = head_list[-1]
                    assert h_last is not None
                    kl_w = int(ref_idx.shape[1])
                    kl_tok_w = (
                        compute_error_gated_kl_weights(ref_token_ce, alpha=args.kl_error_gate_alpha)
                        if (args.kl_error_gate_alpha > 0.0 and ref_token_ce is not None)
                        else None
                    )
                    kl_p = chunked_sparse_kl_loss(
                        model._project_logits,
                        h_last[:, -kl_w:, :],
                        ref_idx,
                        ref_top_lp,
                        chunk_size=args.kl_chunk_size,
                        stop_token_id=stop_token_id,
                        ref_stop_lp=ref_stop_lp,
                        lam_stop=args.lam_stop,
                        token_weights=kl_tok_w,
                        use_checkpoint=True,
                    )
                    total_loss = total_loss + (0.5 * args.lam_kl) * kl_p
                    kl_val = float(kl_p.detach().item())

                if need_taps and cur_taps is not None and ref_taps is not None:
                    tap_l = dflash_tap_alignment_loss(
                        cur_taps, ref_taps, valid_taps, core_start=cfg.core_start, token_slice=ce_slice
                    )
                    total_loss = total_loss + args.lam_dflash * tap_l
                    tap_val = float(tap_l.detach().item())

                if want_router_telemetry and model.last_router_telemetry:
                    rt = model.last_router_telemetry
                    if args.lam_router_div > 0.0:
                        rdiv_val = float(rt.get("inline_router_div", 0.0))
                    if rt.get("mean_jaccard") is not None:
                        step_rjaccs.append(float(rt["mean_jaccard"]))
                    if rt.get("per_pass_entropy"):
                        step_rents.append(float(rt["per_pass_entropy"][-1]))
                    del rt
                    model.last_router_telemetry = {}

                (total_loss * inv_micro).backward()

                step_losses.append(float(total_loss.detach().item()) + args.lam_router_div * rdiv_val)
                step_ces.append(ce_val)
                step_kls.append(kl_val)
                step_taps.append(tap_val)
                step_monos.append(mono_val)
                step_rdivs.append(rdiv_val)
                del anchor, s0, stem_cap, aux_ctx, head_raw, head_list, ref_idx, ref_top_lp, ref_stop_lp, ref_taps, ref_token_ce, cur_taps, total_loss

            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_list, max_norm=1.0).item())
            loss_mean = sum(step_losses) / len(step_losses)
            if not math.isfinite(gnorm) or not math.isfinite(loss_mean):
                raise RuntimeError(f"Non-finite training state at step {step}: loss={loss_mean}, gnorm={gnorm}")

            scale = lr_at(step, args.steps)
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * scale
            opt.step()

            peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            rec = {
                "step": step,
                "Ts": sampled_ts,
                "loss": round(loss_mean, 5),
                "ce": round(sum(step_ces) / len(step_ces), 5),
                "kl": round(sum(step_kls) / len(step_kls), 5),
                "dflash": round(sum(step_taps) / len(step_taps), 5),
                "gnorm": round(gnorm, 4),
                "lr_scale": round(scale, 5),
                "sec": round(time.time() - t0, 2),
                "peak_gb": round(peak_gb, 2),
            }
            if args.lam_mono > 0.0:
                rec["mono"] = round(sum(step_monos) / len(step_monos), 5)
            if args.lam_router_div > 0.0:
                rec["rdiv"] = round(sum(step_rdivs) / len(step_rdivs), 5)
            if step_rjaccs:
                rec["r_jacc"] = round(sum(step_rjaccs) / len(step_rjaccs), 4)
            if step_rents:
                rec["r_ent"] = round(sum(step_rents) / len(step_rents), 4)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            extra_str = ""
            if "mono" in rec:
                extra_str += f" mono={rec['mono']:.4f}"
            if "r_jacc" in rec:
                extra_str += f" rjacc={rec['r_jacc']:.3f}"
            if "r_ent" in rec:
                extra_str += f" rent={rec['r_ent']:.3f}"
            print(
                f"step {step:4d}/{args.steps} Ts={sampled_ts} loss={rec['loss']:.4f} "
                f"ce={rec['ce']:.4f} kl={rec['kl']:.4f} df={rec['dflash']:.4f}{extra_str} "
                f"gnorm={rec['gnorm']:.3f} {rec['sec']:.1f}s peak={rec['peak_gb']:.2f}GB",
                flush=True,
            )

            # Periodic adapter checkpoint
            if (step + 1) % args.ckpt_every == 0 or (step + 1) == args.steps:
                ckpt_p = out_dir / f"ckpt_{step + 1}.safetensors"
                model.save_adapters(
                    ckpt_p,
                    extra={"step": step + 1, "stage": args.preset, "T_max": args.max_train_passes, "seq_len": args.seq_len},
                )
                _mirror_to_backup(ckpt_p, backup_dir)
                _mirror_to_backup(ckpt_p.with_suffix(".json"), backup_dir)
                _mirror_to_backup(log_path, backup_dir)
                print(f"  [ckpt] saved {ckpt_p}", flush=True)

            # Atomic Drive-safe auto-resume bundle
            if args.auto_resume and (((step + 1) % args.resume_every == 0) or ((step + 1) == args.steps)):
                bundle = {
                    "next_step": step + 1,
                    "adapters": {k: p.detach().cpu() for k, p in model.canonical_trainable_params().items()},
                    "optimizer": opt.state_dict(),
                    "py_rng": rng.getstate(),
                    "torch_rng": torch.get_rng_state(),
                }
                tmp_r = out_dir / "_resume_state.tmp.pt"
                torch.save(bundle, tmp_r)
                os.replace(tmp_r, resume_path)
                _mirror_to_backup(resume_path, backup_dir)
                _mirror_to_backup(log_path, backup_dir)

            if torch.cuda.is_available() and (step + 1) % 25 == 0:
                gc.collect()
                torch.cuda.empty_cache()

    print("[done] Stage 1 training complete!", flush=True)


if __name__ == "__main__":
    main()
