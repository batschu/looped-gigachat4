"""LoopedGigaChat4 vLLM model: frozen GigaChat4 + recurrent-depth adapter."""
from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.sequence import IntermediateTensors

from vllm_looped_gigachat4.adapters import (
    LoopRuntime,
    apply_folded_lora,
    consume_prefix,
    expected_asserts,
    fold_linear_lora,
    fold_router,
    load_loop_runtime,
    unused_keys,
)
from vllm_looped_gigachat4.layers import (
    AdapterTensorBank,
    apply_loop_cd_hidden,
    cross_pass_mixer_forward,
    depth_attn_forward,
    mhc_init_streams,
    mhc_mix_in,
    mhc_mix_out,
    workspace_entry_forward,
)
from vllm_looped_gigachat4.share import (
    assert_experts_aliased,
    extra_layer_factory,
    share_decoder_layer,
    sync_router_bias,
)
from vllm_looped_gigachat4.thinking import scan_thinking_slots
from vllm_looped_gigachat4.vendor.gigachat4 import (
    GigaChat4DecoderLayer,
    GigaChat4ForCausalLM,
    GigaChat4Model,
    GigaChat4MoE,
)
from vllm_looped_gigachat4.vendor._vllm_imports import maybe_prefix


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else float(default)


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name, "").strip()
    return raw if raw else default


def _debug_begin(hidden_states: torch.Tensor, positions: torch.Tensor):
    path = os.environ.get("VLLM_LOOPED_DEBUG_DUMP", "").strip()
    want = os.environ.get("VLLM_LOOPED_DEBUG_LEN", "").strip()
    if not path or not want:
        return None
    if int(hidden_states.shape[0]) != int(want) or int(positions.reshape(-1)[0].item()) != 0:
        return None
    return {"_path": path}


def _debug_put(dbg, key: str, value: torch.Tensor) -> None:
    if dbg is not None:
        dbg[key] = value.detach().float().cpu()


_INJECT_CACHE: dict = {}
_PROBE: dict = {}
_LAST_FOLD = ["?"]


def _probe(name: str, x: torch.Tensor, before: torch.Tensor, after: torch.Tensor, w: Optional[torch.Tensor] = None) -> None:
    want = os.environ.get("VLLM_LOOPED_LORA_PROBE", "").strip()
    if not want or torch.compiler.is_compiling():
        return
    if int(x.shape[0]) != int(want):
        return
    d = (after.float() - before.float())
    ent = _PROBE.setdefault(name, [0, 0.0, 0.0, 0.0, 0.0])
    ent[0] += 1
    ent[3] = float(x.float().pow(2).mean().sqrt())
    ent[4] = float(w.float().pow(2).mean().sqrt()) if w is not None else -1.0
    ent[1] = float(d.pow(2).mean().sqrt())
    ent[2] = float(before.float().pow(2).mean().sqrt())

def _debug_inject(dbg, key: str, x: torch.Tensor, scope: str) -> torch.Tensor:
    """Replace a layer input with the PyTorch reference input (isolates per-layer error)."""
    path = os.environ.get("VLLM_LOOPED_DEBUG_INJECT", "").strip()
    if dbg is None or not path:
        return x
    scopes = os.environ.get("VLLM_LOOPED_DEBUG_INJECT_SCOPE", "").split(",")
    if scope not in scopes:
        return x
    if path not in _INJECT_CACHE:
        _INJECT_CACHE[path] = torch.load(path)
    ref = _INJECT_CACHE[path].get(key)
    if ref is None:
        return x
    return ref.to(device=x.device, dtype=x.dtype)


def _debug_end(dbg) -> None:
    if dbg is None:
        return
    path = dbg.pop("_path")
    for k, v in sorted(_PROBE.items()):
        print(f"PROBE {k} calls={v[0]} delta_rms={v[1]:.5f} base_rms={v[2]:.5f} x_rms={v[3]:.5f} w_rms={v[4]:.5f}", flush=True)
    torch.save(dbg, path)


class _SideLoRA(nn.Module):
    """Calls a shared vLLM linear and adds a folded LoRA delta to its output."""

    def __init__(
        self,
        shared: nn.Module,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        lora_a_ps: Optional[torch.Tensor] = None,
        lora_b_ps: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.probe_name = _LAST_FOLD[0]
        object.__setattr__(self, "_shared", shared)
        self.register_buffer("lora_a", lora_a, persistent=False)
        self.register_buffer("lora_b", lora_b, persistent=False)
        if lora_a_ps is not None and lora_b_ps is not None:
            self.register_buffer("lora_a_ps", lora_a_ps, persistent=False)
            self.register_buffer("lora_b_ps", lora_b_ps, persistent=False)
        else:
            self.lora_a_ps = None
            self.lora_b_ps = None

    def forward(self, x, *args, **kwargs):
        out = self._shared(x, *args, **kwargs)
        if isinstance(out, tuple):
            y = apply_folded_lora(x, out[0], self.lora_a, self.lora_b, self.lora_a_ps, self.lora_b_ps)
            _probe(self.probe_name, x, out[0], y)
            return (y,) + out[1:]
        y = apply_folded_lora(x, out, self.lora_a, self.lora_b, self.lora_a_ps, self.lora_b_ps)
        _probe(self.probe_name, x, out, y)
        return y

    def __getattr__(self, name: str):
        if name in {"_shared", "lora_a", "lora_b", "lora_a_ps", "lora_b_ps", "probe_name"}:
            return super().__getattr__(name)
        return getattr(object.__getattribute__(self, "_shared"), name)


class _SplitFusedLoRA(nn.Module):
    """LoRA on fused_qkv_a_proj = cat(q_a_proj, kv_a_proj_with_mqa)."""

    def __init__(
        self,
        shared: nn.Module,
        q_split: int,
        q_pack: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
        kv_pack: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
    ) -> None:
        super().__init__()
        self.probe_name = "split|" + _LAST_FOLD[0]
        object.__setattr__(self, "_shared", shared)
        self.q_split = int(q_split)
        self.register_buffer("q_a", q_pack[0], persistent=False)
        self.register_buffer("q_b", q_pack[1], persistent=False)
        self.register_buffer("kv_a", kv_pack[0], persistent=False)
        self.register_buffer("kv_b", kv_pack[1], persistent=False)
        if q_pack[2] is not None:
            self.register_buffer("q_a_ps", q_pack[2], persistent=False)
            self.register_buffer("q_b_ps", q_pack[3], persistent=False)
        else:
            self.q_a_ps = self.q_b_ps = None
        if kv_pack[2] is not None:
            self.register_buffer("kv_a_ps", kv_pack[2], persistent=False)
            self.register_buffer("kv_b_ps", kv_pack[3], persistent=False)
        else:
            self.kv_a_ps = self.kv_b_ps = None

    def forward(self, x, *args, **kwargs):
        out = self._shared(x, *args, **kwargs)
        packed = out[0] if isinstance(out, tuple) else out
        q = packed[..., : self.q_split]
        kv = packed[..., self.q_split :]
        q = apply_folded_lora(x, q, self.q_a, self.q_b, self.q_a_ps, self.q_b_ps)
        kv = apply_folded_lora(x, kv, self.kv_a, self.kv_b, self.kv_a_ps, self.kv_b_ps)
        y = torch.cat([q, kv], dim=-1)
        _probe(self.probe_name, x, packed, y)
        if isinstance(out, tuple):
            return (y,) + out[1:]
        return y


class _GateDelta(nn.Module):
    """Extra-pass / coda gate: same weight storage as pass 0, plus folded LoRA + bias.

    MoERunner calls ``router_logits, _ = self.gate(hidden_states)``. Pass 0 keeps
    the original GateLinear object.
    """

    def __init__(
        self,
        base: nn.Module,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> None:
        super().__init__()
        self.probe_name = "gate|" + _LAST_FOLD[0]
        object.__setattr__(self, "_base", base)
        self.weight = base.weight
        if hasattr(base, "e_score_correction_bias"):
            self.e_score_correction_bias = base.e_score_correction_bias
        self.register_buffer("lora_a", lora_a, persistent=False)
        self.register_buffer("lora_b", lora_b, persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias, persistent=False)
        else:
            self.bias = None

    def forward(self, x, *args, **kwargs):
        out = object.__getattribute__(self, "_base")(x, *args, **kwargs)
        packed = out[0] if isinstance(out, tuple) else out
        xf = x.float()
        delta = torch.nn.functional.linear(
            torch.nn.functional.linear(xf, self.lora_a.float()), self.lora_b.float()
        )
        before = packed
        packed = packed + delta.to(dtype=packed.dtype)
        if self.bias is not None:
            packed = packed + self.bias.to(dtype=packed.dtype)
        _probe(self.probe_name, x, before, packed)
        if isinstance(out, tuple):
            return (packed,) + out[1:]
        return packed

    def __getattr__(self, name: str):
        if name in {"_base", "lora_a", "lora_b", "bias", "weight", "e_score_correction_bias"}:
            return super().__getattr__(name)
        return getattr(object.__getattribute__(self, "_base"), name)


def _wrap_attr(parent: nn.Module, attr: str, wrapper: nn.Module) -> None:
    if not hasattr(parent, attr):
        raise AttributeError(attr)
    setattr(parent, attr, wrapper)
    if attr == "kv_b_proj" and hasattr(parent, "mla_attn"):
        parent.mla_attn.kv_b_proj = wrapper
        impl = getattr(parent.mla_attn, "impl", None)
        if impl is not None and hasattr(impl, "kv_b_proj"):
            impl.kv_b_proj = wrapper


class LoopedGigaChat4Model(GigaChat4Model):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if get_pp_group().world_size != 1:
            raise ValueError("LoopedGigaChat4 requires pipeline_parallel_size == 1")
        self.runtime: LoopRuntime = load_loop_runtime()
        expected_asserts(self.runtime.loop_config)
        cfg = self.runtime.loop_config
        self.loop_cfg = cfg
        self.num_passes = int(self.runtime.num_passes)
        if self.num_passes > int(cfg["max_passes"]):
            raise ValueError("num_passes exceeds checkpoint max_passes")
        self.core_start = int(cfg["core_start"])
        self.core_end = int(cfg["core_end"])
        self.max_slot = self.runtime.max_slot
        self.token_adaptive = bool(cfg["token_adaptive_gates"])
        self.enable_depth = bool(cfg["enable_depth_attn"])
        self.mhc_streams = int(cfg["mhc_num_streams"])
        self.sinkhorn_iters = int(cfg["mhc_sinkhorn_iters"])
        self.eps = float(getattr(self.config, "rms_norm_eps", 1e-6))
        omega_env = os.environ.get("VLLM_LOOPED_CD_OMEGA", "").strip()
        default_omega = 0.15 if self.num_passes >= 2 else 0.0
        self.cd_omega = float(omega_env) if omega_env else default_omega
        self.cd_ref = _env_str("VLLM_LOOPED_CD_REF", str(cfg.get("loop_cd_ref", "prev")))
        self.cd_adaptive = bool(cfg.get("loop_cd_adaptive", True))
        self.cd_thinking = bool(cfg.get("loop_cd_thinking", True))
        self.think_start_id = int(cfg["think_start_id"])
        self.think_end_id = int(cfg["think_end_id"])
        max_seqs = int(vllm_config.scheduler_config.max_num_seqs)
        self.register_buffer(
            "think_state",
            torch.zeros(max_seqs, dtype=torch.bool),
            persistent=False,
        )
        self.adapter_bank = AdapterTensorBank(self.runtime.tensors)
        self.loop_pass_layers = nn.ModuleList()
        n_layers = int(self.config.num_hidden_layers)
        n_nextn = int(getattr(self.config, "num_nextn_predict_layers", 1) or 0)
        virtual_base = n_layers + n_nextn
        T = self.num_passes
        if T > 1:
            for p in range(1, T):
                pass_tag = chr(ord("a") + p)
                pass_layers = nn.ModuleList()
                for i in range(self.core_end - self.core_start):
                    lid = self.core_start + i
                    virtual_lid = virtual_base + (p - 1) * (self.core_end - self.core_start) + i
                    extra_prefix = f"{prefix}.loop_pass_{pass_tag}.layers.{virtual_lid}"
                    src = self.layers[lid]
                    src_experts = getattr(getattr(src, "mlp", None), "experts", None)
                    idx_buf = None
                    idx_builder = None
                    src_attn = src.self_attn
                    if hasattr(src_attn, "indexer") and src_attn.indexer is not None:
                        idx_buf = getattr(src_attn.indexer, "topk_indices_buffer", None)
                    if hasattr(src_attn, "mla_attn"):
                        idx_builder = getattr(src_attn.mla_attn, "index_group_builder", None)
                        idx_buf = idx_buf or getattr(src_attn.mla_attn, "topk_indices_buffer", None)
                    with extra_layer_factory(src_experts):
                        extra = GigaChat4DecoderLayer(
                            vllm_config,
                            idx_buf,
                            idx_builder,
                            extra_prefix,
                            physical_layer_idx=lid,
                        )
                    share_decoder_layer(extra, src)
                    self._attach_pass_loras(
                        extra, core_index=i, p_idx=p - 1, rem_idx=T - 1 - p, src=src
                    )
                    assert_experts_aliased(extra, src)
                    pass_layers.append(extra)
                self.loop_pass_layers.append(pass_layers)
        # Coda LoRAs wrap in-place modules, so they are attached after weight loading.
        consume_prefix(self.runtime, "workspace_entry")
        consume_prefix(self.runtime, "depth_attn")
        consume_prefix(self.runtime, "mhc_mixer")
        consume_prefix(self.runtime, "dflash_bridges")
        self._check_leftover(defer_coda=True)
        device = next((p.device for p in self.parameters() if p.device.type != "meta"), None)
        if device is not None and device.type == "cuda":
            self.to(device)

    def _debug_share_check(self) -> None:
        for p, pass_layers in enumerate(self.loop_pass_layers, start=1):
            for i, extra in enumerate(pass_layers):
                src = self.layers[self.core_start + i]
                sd = dict(src.named_parameters(remove_duplicate=False))
                sd.update(dict(src.named_buffers(remove_duplicate=False)))
                ed = dict(extra.named_parameters(remove_duplicate=False))
                ed.update(dict(extra.named_buffers(remove_duplicate=False)))
                bad = []
                for k, v in sd.items():
                    e = ed.get(k)
                    if e is None:
                        bad.append(f"missing:{k}")
                    elif e.shape != v.shape or (e.data_ptr() != v.data_ptr() and not torch.equal(e, v)):
                        bad.append(f"differs:{k}")
                print(f"SHARECHECK p{p} L{self.core_start + i} n={len(sd)} bad={bad[:12]}", flush=True)

    def _check_leftover(self, defer_coda: bool) -> None:
        leftover = unused_keys(self.runtime)
        if self.num_passes == 1:
            leftover = {
                k
                for k in leftover
                if not k.startswith("core_loras.")
                and not k.startswith("coda_loras.")
                and not k.startswith("core_steps.")
            }
        elif defer_coda:
            leftover = {k for k in leftover if not k.startswith("coda_loras.")}
        if leftover:
            raise ValueError(f"Unmapped adapter keys: {sorted(leftover)[:20]}")

    def _expose_wrapped(self, layer: nn.Module) -> None:
        """Register the hidden base modules as children so post-load hooks can find them."""
        for m in list(layer.modules()):
            if isinstance(m, (_SideLoRA, _SplitFusedLoRA)):
                m.add_module("_inner", object.__getattribute__(m, "_shared"))
            elif isinstance(m, _GateDelta):
                m.add_module("_inner", object.__getattribute__(m, "_base"))

    def _fold(self, prefix: str, p_idx: Optional[int], rem_idx: Optional[int]):
        alpha = float(self.loop_cfg["lora_alpha"])
        pack = fold_linear_lora(
            self.runtime.tensors, prefix, p_idx, rem_idx, self.max_slot, alpha=alpha
        )
        _LAST_FOLD[0] = f"{prefix}|p{p_idx}"
        consume_prefix(self.runtime, prefix)
        eskip = os.environ.get("VLLM_LOOPED_EXTRA_SKIP", "")
        if eskip and prefix.startswith("core_loras."):
            if ("shared" in eskip and ".shared_experts." in prefix) or (
                "attn" in eskip and ".self_attn." in prefix
            ):
                pack = (pack[0], torch.zeros_like(pack[1]), pack[2], pack[3])
            if "ps" in eskip.split(","):
                pack = (pack[0], pack[1], None, None)
        skip = os.environ.get("VLLM_LOOPED_CODA_SKIP", "")
        if skip and prefix.startswith("coda_loras."):
            if ("shared" in skip and ".shared_experts." in prefix) or (
                "attn" in skip and ".self_attn." in prefix
            ):
                pack = (pack[0], torch.zeros_like(pack[1]), pack[2], pack[3])
        return pack

    def _attach_shared_mlp_loras(
        self, sh: nn.Module, layer_prefix: str, p_idx: Optional[int], rem_idx: Optional[int]
    ) -> None:
        gp = f"{layer_prefix}.mlp.shared_experts.gate_proj"
        up = f"{layer_prefix}.mlp.shared_experts.up_proj"
        dn = f"{layer_prefix}.mlp.shared_experts.down_proj"
        if hasattr(sh, "gate_up_proj") and f"{gp}.lora_a" in self.runtime.tensors:
            g_pack = self._fold(gp, p_idx, rem_idx)
            u_pack = self._fold(up, p_idx, rem_idx)
            split = int(g_pack[1].shape[0])
            _wrap_attr(sh, "gate_up_proj", _SplitFusedLoRA(sh.gate_up_proj, split, g_pack, u_pack))
        else:
            self._attach_linear_lora(sh, "gate_proj", gp, p_idx, rem_idx)
            self._attach_linear_lora(sh, "up_proj", up, p_idx, rem_idx)
        self._attach_linear_lora(sh, "down_proj", dn, p_idx, rem_idx)

    def _attach_linear_lora(self, parent: nn.Module, attr: str, prefix: str, p_idx: Optional[int], rem_idx: Optional[int]) -> None:
        if f"{prefix}.lora_a" not in self.runtime.tensors:
            return
        pack = self._fold(prefix, p_idx, rem_idx)
        _wrap_attr(parent, attr, _SideLoRA(getattr(parent, attr), *pack))

    def _attach_pass_loras(
        self,
        extra: GigaChat4DecoderLayer,
        *,
        core_index: int,
        p_idx: int,
        rem_idx: int,
        src: Optional[GigaChat4DecoderLayer] = None,
    ) -> None:
        prefix = f"core_loras.{core_index}"
        attn = extra.self_attn
        if hasattr(attn, "in_proj_qkvz") or hasattr(attn, "in_proj_qkv"):
            qkv_name = "in_proj_qkvz" if hasattr(attn, "in_proj_qkvz") else "in_proj_qkv"
            self._attach_linear_lora(attn, qkv_name, f"{prefix}.self_attn.in_proj_qkvz", p_idx, rem_idx)
            ba_name = "in_proj_ba" if hasattr(attn, "in_proj_ba") else "in_proj_a"
            if hasattr(attn, ba_name):
                self._attach_linear_lora(attn, ba_name, f"{prefix}.self_attn.in_proj_ba", p_idx, rem_idx)
            out_name = "out_proj" if hasattr(attn, "out_proj") else "o_proj"
            self._attach_linear_lora(attn, out_name, f"{prefix}.self_attn.out_proj", p_idx, rem_idx)
        elif hasattr(attn, "fused_qkv_a_proj"):
            q_pack = self._fold(f"{prefix}.self_attn.q_a_proj", p_idx, rem_idx)
            kv_pack = self._fold(f"{prefix}.self_attn.kv_a_proj_with_mqa", p_idx, rem_idx)
            q_split = int(q_pack[1].shape[0])
            _wrap_attr(
                attn,
                "fused_qkv_a_proj",
                _SplitFusedLoRA(attn.fused_qkv_a_proj, q_split, q_pack, kv_pack),
            )
            self._attach_linear_lora(attn, "q_b_proj", f"{prefix}.self_attn.q_b_proj", p_idx, rem_idx)
            self._attach_linear_lora(attn, "kv_b_proj", f"{prefix}.self_attn.kv_b_proj", p_idx, rem_idx)
            if getattr(attn, "gate_proj", None) is not None:
                self._attach_linear_lora(attn, "gate_proj", f"{prefix}.self_attn.gate_proj", p_idx, rem_idx)
            self._attach_linear_lora(attn, "o_proj", f"{prefix}.self_attn.o_proj", p_idx, rem_idx)
        mlp = extra.mlp
        if isinstance(mlp, GigaChat4MoE) or hasattr(mlp, "experts"):
            gate_prefix = f"{prefix}.mlp.gate"
            a, b, bias = fold_router(
                self.runtime.tensors,
                gate_prefix,
                p_idx,
                rem_idx,
                self.max_slot,
                alpha=float(self.loop_cfg["lora_alpha"]),
            )
            consume_prefix(self.runtime, gate_prefix)
            sh = mlp.shared_experts
            if sh is not None:
                self._attach_shared_mlp_loras(sh, prefix, p_idx, rem_idx)
            _es = os.environ.get("VLLM_LOOPED_EXTRA_SKIP", "").split(",")
            if "gate" in _es:
                b = torch.zeros_like(b)
            if "bias" in _es:
                bias = None
            extra.mlp.gate = _GateDelta(mlp.gate, a, b, bias)
            src_experts = getattr(getattr(src, "mlp", None), "experts", None) if src is not None else None
            if hasattr(extra.mlp.experts, "gate") and extra.mlp.experts is not src_experts:
                extra.mlp.experts.gate = extra.mlp.gate
        consume_prefix(self.runtime, f"core_steps.{core_index}.mixer")

    def _attach_coda_loras(self) -> None:
        n_coda = int(self.loop_cfg["coda_lora_layers"])
        for c_idx in range(n_coda):
            lid = self.core_end + c_idx
            layer = self.layers[lid]
            prefix = f"coda_loras.{c_idx}"
            attn = layer.self_attn
            if hasattr(attn, "in_proj_qkvz") or hasattr(attn, "in_proj_qkv"):
                qkv_name = "in_proj_qkvz" if hasattr(attn, "in_proj_qkvz") else "in_proj_qkv"
                self._attach_linear_lora(attn, qkv_name, f"{prefix}.self_attn.in_proj_qkvz", None, None)
                ba_name = "in_proj_ba" if hasattr(attn, "in_proj_ba") else "in_proj_a"
                if hasattr(attn, ba_name):
                    self._attach_linear_lora(attn, ba_name, f"{prefix}.self_attn.in_proj_ba", None, None)
                out_name = "out_proj" if hasattr(attn, "out_proj") else "o_proj"
                self._attach_linear_lora(attn, out_name, f"{prefix}.self_attn.out_proj", None, None)
            elif hasattr(attn, "fused_qkv_a_proj"):
                q_pack = self._fold(f"{prefix}.self_attn.q_a_proj", None, None)
                kv_pack = self._fold(f"{prefix}.self_attn.kv_a_proj_with_mqa", None, None)
                q_split = int(q_pack[1].shape[0])
                _wrap_attr(
                    attn,
                    "fused_qkv_a_proj",
                    _SplitFusedLoRA(attn.fused_qkv_a_proj, q_split, q_pack, kv_pack),
                )
                self._attach_linear_lora(attn, "q_b_proj", f"{prefix}.self_attn.q_b_proj", None, None)
                self._attach_linear_lora(attn, "kv_b_proj", f"{prefix}.self_attn.kv_b_proj", None, None)
                if getattr(attn, "gate_proj", None) is not None:
                    self._attach_linear_lora(attn, "gate_proj", f"{prefix}.self_attn.gate_proj", None, None)
                self._attach_linear_lora(attn, "o_proj", f"{prefix}.self_attn.o_proj", None, None)
            mlp = layer.mlp
            if hasattr(mlp, "gate") and f"{prefix}.mlp.gate.lora_a" in self.runtime.tensors:
                a, b, bias = fold_router(
                    self.runtime.tensors,
                    f"{prefix}.mlp.gate",
                    None,
                    None,
                    None,
                    alpha=float(self.loop_cfg["lora_alpha"]),
                )
                consume_prefix(self.runtime, f"{prefix}.mlp.gate")
                sh = mlp.shared_experts
                if sh is not None:
                    self._attach_shared_mlp_loras(sh, prefix, None, None)
                if "gate" in os.environ.get("VLLM_LOOPED_CODA_SKIP", ""):
                    b = torch.zeros_like(b)
                    bias = None
                layer.mlp.gate = _GateDelta(mlp.gate, a, b, bias)
                if hasattr(layer.mlp.experts, "gate"):
                    layer.mlp.experts.gate = layer.mlp.gate

    def _thinking_mask(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor | None,
    ) -> Optional[torch.Tensor]:
        if not self.cd_thinking or self.cd_omega == 0.0 or self.num_passes < 2:
            return None
        if input_ids is None:
            return None
        ids = input_ids.reshape(-1)
        n_h = hidden_states.shape[0]
        if ids.shape[0] != n_h:
            ids = ids[-n_h:]
        slots = torch.zeros(ids.shape[0], dtype=torch.long, device=ids.device)
        pos = None
        if positions is not None:
            pos = positions.reshape(-1)
            if pos.shape[0] != ids.shape[0]:
                pos = pos[-ids.shape[0] :]
        mask = scan_thinking_slots(
            ids,
            slots,
            self.think_state,
            self.think_start_id,
            self.think_end_id,
            positions=pos,
        )
        return mask

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            )
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
        tensors = self.adapter_bank.as_dict()
        dbg = _debug_begin(hidden_states, positions)
        if dbg is not None and os.environ.get("VLLM_LOOPED_DEBUG_SHARE"):
            self._debug_share_check()
        for lid in range(self.core_start):
            hidden_states = _debug_inject(dbg, f"L{lid}.c0.in", hidden_states, "p0")
            hidden_states = self.layers[lid](positions, hidden_states)
            _debug_put(dbg, f"L{lid}.c0.out", hidden_states)
        anchor = hidden_states
        s0 = hidden_states
        for lid in range(self.core_start, self.core_end):
            s0 = _debug_inject(dbg, f"L{lid}.c0.in", s0, "p0")
            s0 = self.layers[lid](positions, s0)
            _debug_put(dbg, f"L{lid}.c0.out", s0)
        core_outs = [s0]
        history: List[torch.Tensor] = [anchor, s0]
        streams = (
            mhc_init_streams(anchor, s0, self.mhc_streams) if self.mhc_streams >= 2 else None
        )
        T = self.num_passes
        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            x = workspace_entry_forward(
                tensors,
                anchor,
                core_outs[-1],
                p_idx,
                rem_idx,
                self.max_slot,
                token_adaptive=self.token_adaptive,
                eps=self.eps,
            )
            if self.enable_depth:
                x = depth_attn_forward(
                    tensors, x, history, p_idx, rem_idx, self.max_slot, eps=self.eps
                )
            streams_mixed = None
            if streams is not None:
                x, streams_mixed = mhc_mix_in(
                    tensors,
                    x,
                    streams,
                    p_idx,
                    rem_idx,
                    self.max_slot,
                    sinkhorn_iters=self.sinkhorn_iters,
                    eps=self.eps,
                )
            s_prev = core_outs[-1]
            pass_layers = self.loop_pass_layers[p - 1]
            for i, layer in enumerate(pass_layers):
                x = cross_pass_mixer_forward(
                    tensors,
                    f"core_steps.{i}.mixer",
                    x,
                    s_prev,
                    p_idx,
                    rem_idx,
                    self.max_slot,
                    token_adaptive=self.token_adaptive,
                    eps=self.eps,
                )
                x = _debug_inject(dbg, f"L{self.core_start + i}.c{p}.in", x, "extra")
                _debug_put(dbg, f"L{self.core_start + i}.c{p}.in", x)
                if dbg is not None and os.environ.get("VLLM_LOOPED_DEBUG_P0ALT"):
                    alt = self.layers[self.core_start + i](positions, x)
                    x = layer(positions, x)
                    _debug_put(dbg, f"L{self.core_start + i}.c{p}.out", alt)
                    continue
                x = layer(positions, x)
                _debug_put(dbg, f"L{self.core_start + i}.c{p}.out", x)
            if streams_mixed is not None:
                x, streams = mhc_mix_out(
                    tensors,
                    x,
                    streams_mixed,
                    p_idx,
                    rem_idx,
                    self.max_slot,
                    num_streams=self.mhc_streams,
                    eps=self.eps,
                )
            core_outs.append(x)
            history.append(x)
        final_core = core_outs[-1]
        if T >= 2 and self.cd_omega != 0.0:
            m_ref = core_outs[0] if self.cd_ref == "first" else core_outs[-2]
            tmask = self._thinking_mask(final_core, input_ids, positions)
            final_core = apply_loop_cd_hidden(
                final_core,
                m_ref,
                omega=self.cd_omega,
                rms_match_enabled=bool(self.loop_cfg.get("loop_cd_rms_match", True)),
                thinking_mask=tmask,
                adaptive=self.cd_adaptive,
                vel_scale=float(self.loop_cfg.get("loop_cd_vel_scale", 0.15)),
                max_mult=float(self.loop_cfg.get("loop_cd_max_mult", 1.5)),
            )
        hidden_states = final_core
        _debug_put(dbg, f"L{self.core_end}.c0.in", hidden_states)
        n_layers = int(self.config.num_hidden_layers)
        for lid in range(self.core_end, n_layers):
            hidden_states = _debug_inject(dbg, f"L{lid}.c0.in", hidden_states, "coda")
            hidden_states = self.layers[lid](positions, hidden_states)
            _debug_put(dbg, f"L{lid}.c0.out", hidden_states)
        hidden_states = self.norm(hidden_states)
        _debug_put(dbg, "norm.out", hidden_states)
        _debug_end(dbg)
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        filtered = (
            (name, weight)
            for name, weight in weights
            if ".loop_pass_" not in name
        )
        loaded = super().load_weights(filtered)
        if self.num_passes > 1:
            for p, pass_layers in enumerate(self.loop_pass_layers, start=1):
                for i, extra in enumerate(pass_layers):
                    src = self.layers[self.core_start + i]
                    share_decoder_layer(extra, src)
                    nb = sync_router_bias(extra, src)
                    if os.environ.get("VLLM_LOOPED_DEBUG_SHARE"):
                        print(f"ROUTERBIAS p{p} L{self.core_start + i} synced={nb}", flush=True)
                    assert_experts_aliased(extra, src)
        if self.num_passes >= 2 and not getattr(self, "_coda_attached", False):
            self._attach_coda_loras()
            self._coda_attached = True
            for c_idx in range(int(self.loop_cfg["coda_lora_layers"])):
                self._expose_wrapped(self.layers[self.core_end + c_idx])
            self._check_leftover(defer_coda=False)
            device = next((q.device for q in self.parameters() if q.device.type != "meta"), None)
            if device is not None and device.type == "cuda":
                self.to(device)
        return loaded


class LoopedGigaChat4ForCausalLM(GigaChat4ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        import vllm_looped_gigachat4.vendor.gigachat4 as gigachat4_mod

        orig = gigachat4_mod.GigaChat4Model
        gigachat4_mod.GigaChat4Model = LoopedGigaChat4Model
        try:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            gigachat4_mod.GigaChat4Model = orig

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        nextn_prefixes = tuple(
            f"model.layers.{idx}."
            for idx in range(
                self.config.num_hidden_layers,
                self.config.num_hidden_layers + self.config.num_nextn_predict_layers,
            )
        )
        weights = (
            (name, weight)
            for name, weight in weights
            if not name.startswith(nextn_prefixes) and ".loop_pass_" not in name
        )
        return super().load_weights(weights)
