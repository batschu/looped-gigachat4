"""Share frozen GigaChat4 tensors across extra-pass shells without duplicating MoE experts."""
from __future__ import annotations

from typing import Any, Optional, Sequence

from torch import nn


def assign_named_parameter(module: nn.Module, dotted: str, value: nn.Parameter) -> None:
    parts = dotted.split(".")
    cur: Any = module
    for part in parts[:-1]:
        cur = getattr(cur, part)
    setattr(cur, parts[-1], value)


def share_stateless_parameters(dst: nn.Module, src: nn.Module, skip_prefixes: Sequence[str] = ()) -> int:
    """Alias dst parameters to src parameters.

    Cache *modules* stay distinct objects so vLLM can give extra passes their own
    KV / GDN / indexer state. Weight tensors inside those modules are still shared.
    """
    skip = tuple(skip_prefixes)
    src_params = dict(src.named_parameters(remove_duplicate=False))
    n = 0
    for name, dst_param in list(dst.named_parameters(remove_duplicate=False)):
        if any(name == pfx or name.startswith(pfx + ".") for pfx in skip):
            continue
        src_param = src_params.get(name)
        if src_param is None or src_param is dst_param:
            continue
        assign_named_parameter(dst, name, src_param)
        n += 1
    return n


def _wrapper_inner(mod: nn.Module) -> Optional[nn.Module]:
    for key in ("_shared", "_base"):
        inner = mod.__dict__.get(key)
        if isinstance(inner, nn.Module):
            return inner
    return None


def share_decoder_layer(dst_layer: nn.Module, src_layer: nn.Module) -> None:
    """Share every weight tensor; never alias cache-owning module objects."""
    share_stateless_parameters(dst_layer, src_layer)
    src_mods = dict(src_layer.named_modules())
    for name, dst_mod in dst_layer.named_modules():
        inner = _wrapper_inner(dst_mod)
        if inner is None:
            continue
        src_mod = src_mods.get(name)
        if src_mod is None:
            continue
        src_inner = _wrapper_inner(src_mod) or src_mod
        share_stateless_parameters(inner, src_inner)


def sync_router_bias(dst_layer: nn.Module, src_layer: nn.Module) -> int:
    """The MoE router captures ``e_score_correction_bias`` at construction, so the
    shell's router keeps its own (never loaded) tensor; copy pass-0 values into it."""
    src_gate = getattr(getattr(src_layer, "mlp", None), "gate", None)
    src_bias = getattr(_wrapper_inner(src_gate) or src_gate, "e_score_correction_bias", None)
    dst_experts = getattr(getattr(dst_layer, "mlp", None), "experts", None)
    if src_bias is None or dst_experts is None:
        return 0
    n = 0
    cands = list(dst_experts.modules())
    router = getattr(dst_experts, "router", None)
    if router is not None:
        cands.append(router)
    for mod in cands:
        b = getattr(mod, "e_score_correction_bias", None)
        if b is None or b is src_bias or b.shape != src_bias.shape:
            continue
        b.data.copy_(src_bias.data)
        n += 1
    return n


class _ReuseRoutedExperts:
    """``FusedMoEFactory`` constructs ``routed_experts_cls(...)``; returning the
    pass-0 ``RoutedExperts`` instance skips the ~2 GiB expert allocation."""

    def __init__(self, src_routed: nn.Module) -> None:
        self.src_routed = src_routed

    def __call__(self, *args: Any, **kwargs: Any) -> nn.Module:
        return self.src_routed


class _FactoryPatch:
    def __init__(self, src_experts: nn.Module) -> None:
        self.src_experts = src_experts
        self._restore: list[tuple[Any, str, Any]] = []

    def __enter__(self):
        src_routed = getattr(self.src_experts, "routed_experts", self.src_experts)
        reuse = _ReuseRoutedExperts(src_routed)

        import vllm.model_executor.layers.fused_moe as fm
        import vllm.model_executor.layers.fused_moe.layer as layer_mod
        import vllm_looped_gigachat4.vendor.gigachat4 as g4

        orig = g4.FusedMoEFactory

        def factory(*args: Any, **kwargs: Any):
            kwargs = dict(kwargs)
            kwargs["routed_experts_cls"] = reuse
            return orig(*args, **kwargs)

        for mod in (layer_mod, fm, g4):
            if hasattr(mod, "FusedMoEFactory"):
                self._restore.append((mod, "FusedMoEFactory", getattr(mod, "FusedMoEFactory")))
                setattr(mod, "FusedMoEFactory", factory)
        return self

    def __exit__(self, *exc: Any) -> None:
        for mod, name, orig in self._restore:
            setattr(mod, name, orig)


def extra_layer_factory(src_experts: Optional[nn.Module]):
    if src_experts is None:

        class _Null:
            def __enter__(self):
                return self

            def __exit__(self, *exc: Any) -> None:
                return None

        return _Null()
    return _FactoryPatch(src_experts)


def assert_experts_aliased(dst_layer: nn.Module, src_layer: nn.Module) -> None:
    dst_exp = getattr(getattr(dst_layer, "mlp", None), "experts", None)
    src_exp = getattr(getattr(src_layer, "mlp", None), "experts", None)
    if src_exp is None:
        return
    if dst_exp is None:
        raise RuntimeError("extra-pass MoE shell has no experts module")
    dst_routed = getattr(dst_exp, "routed_experts", dst_exp)
    src_routed = getattr(src_exp, "routed_experts", src_exp)
    if dst_routed is src_routed:
        return
    src_w = dict(src_routed.named_parameters())
    dst_w = dict(dst_routed.named_parameters())
    for name, param in src_w.items():
        other = dst_w.get(name)
        if other is None:
            continue
        if other.data_ptr() != param.data_ptr():
            raise RuntimeError(f"extra-pass expert tensor {name} is not shared with pass 0")
