"""Attach a LoRA stack to a cached denoiser as live adapters, so a swap never rebuilds the base."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from .. import config
from . import kron
from . import lora as lora_module

if TYPE_CHECKING:
    import torch

    from ..graph.loader_runners import LoraRef

logger = logging.getLogger("inline_core.lora")

T = TypeVar("T")

#: A module path the load reshapes after planning, so a plan made on the meta model cannot see it.
Reshaped = Callable[[str], bool]

_STATE = "_inline_live_lora"
_TERMS = "_inline_lora_terms"
_SCALES = "_inline_lora_scales"
#: Per slot, whether its two buffers are LoKR factors rather than a down/up pair.
_KRONS = "_inline_lora_krons"
_HOOK = "_inline_lora_hook"
_DOWN = "_inline_lora_down_"
_UP = "_inline_lora_up_"

#: Fallbacks already announced, so a stack that cannot go live is explained once, not every run.
_ANNOUNCED: set[tuple[str, tuple[str, ...]]] = set()


@dataclass(frozen=True)
class _Attached:
    #: ``(path, mtime_ns, size)`` per LoRA: a retrained file at the same path is a different stack.
    files: tuple[tuple[str, int, int], ...]
    strengths: tuple[float, ...]
    modules: tuple[str, ...]


def live_enabled() -> bool:
    return config.lora_mode() == "live"


def load_with_stack(
    load: Callable[[tuple[LoraRef, ...]], T],
    denoiser: Callable[[T], Any],
    loras: tuple[LoraRef, ...],
    *,
    label: str,
    alias: lora_module.Alias | None = None,
    translate: lora_module.Translate | None = None,
    precheck: Callable[[], list[str]] | None = None,
) -> T:
    """``load(fused_stack)`` a pipeline, attaching ``loras`` live when they can go live."""
    # No lock needed: RunManager's single worker serialises attach-then-render across runs.
    if loras and live_enabled():
        blocked = precheck() if precheck is not None else []
        if not blocked:
            pipe = load(())
            blocked = attach(denoiser(pipe), loras, alias=alias, translate=translate)
            if not blocked:
                return pipe
            # Dropped before the fused build, which evicts this one and must not find it still held.
            del pipe
        _announce(label, loras, blocked)
    pipe = load(loras)
    # A base reused for a plain or fused run must not keep the previous run's adapters.
    detach(denoiser(pipe))
    return pipe


def attach(
    model: Any,
    loras: Sequence[LoraRef],
    *,
    alias: lora_module.Alias | None = None,
    translate: lora_module.Translate | None = None,
    reshaped: Reshaped | None = None,
) -> list[str]:
    """Make ``model`` carry exactly ``loras``; returns the targets that cannot go live, if any."""
    model = _unwrap(model)
    if model is None:
        return ["the pipeline holds no denoiser to attach to"] if loras else []
    files = tuple(file_identity(ref.file) for ref in loras)
    strengths = tuple(float(ref.strength) for ref in loras)
    state: _Attached | None = getattr(model, _STATE, None)
    if state is not None and state.files == files:
        if state.strengths != strengths:
            _rescale(model, state, strengths)
        return []
    if not loras:
        detach(model)
        return []
    plans = plan_stack(model, loras, alias=alias, translate=translate)
    blocked = blockers(model, plans, reshaped)
    detach(model)
    if blocked:
        return blocked
    touched: list[str] = []
    try:
        _install(model, plans, strengths, touched)
    except BaseException:
        # A half-installed stack (an OOM copying factors) must not pass as attached next run.
        setattr(model, _STATE, _Attached((), (), tuple(touched)))
        detach(model)
        raise
    modules = tuple(touched)
    setattr(model, _STATE, _Attached(files, strengths, modules))
    logger.info(
        "Live LoRA: %d layer(s) from %s",
        len(modules),
        ", ".join(f"{os.path.basename(r.file)}@{r.strength:g}" for r in loras),
    )
    return []


def detach(model: Any) -> None:
    """Remove every live adapter; the base weights were never touched, so nothing is restored."""
    model = _unwrap(model)
    state: _Attached | None = getattr(model, _STATE, None) if model is not None else None
    if model is None or state is None:
        return
    modules = dict(model.named_modules())
    for name in state.modules:
        module = modules.get(name)
        if module is None:
            continue
        getattr(module, _HOOK).remove()
        for buffer, _ in list(module.named_buffers(recurse=False)):
            if buffer.startswith((_DOWN, _UP)):
                delattr(module, buffer)
        for attr in (_HOOK, _SCALES, _TERMS, _KRONS):
            delattr(module, attr)
    delattr(model, _STATE)


def plan_stack(
    model: Any,
    loras: Sequence[LoraRef],
    *,
    alias: lora_module.Alias | None = None,
    translate: lora_module.Translate | None = None,
) -> list[lora_module.LoraPlan]:
    """One plan per LoRA at unit strength, so a strength change is a rescale and never a re-read."""
    from ..graph.loader_runners import LoraRef

    return [
        lora_module.plan_loras(model, (LoraRef(ref.file, 1.0),), alias, translate)
        for ref in loras
    ]


def blockers(
    model: Any, plans: Sequence[lora_module.LoraPlan], reshaped: Reshaped | None = None
) -> list[str]:
    """Targets that cannot go live: not a Linear, a shape the load changed, or ``reshaped``."""
    import torch

    modules = dict(_unwrap(model).named_modules())
    out: list[str] = []
    for name in sorted({name for plan in plans for name in plan}):
        module = modules.get(name)
        dims = _dims(module)
        if dims is None or (reshaped is not None and reshaped(name)):
            out.append(name)
            continue
        for plan in plans:
            for down, up, _ in plan.get(name, ()):
                if isinstance(down, kron.Kron):
                    ok = kron.shape_of(down.w1, down.w2) == (dims[1], dims[0])
                else:
                    ok = (
                        isinstance(down, torch.Tensor) and isinstance(up, torch.Tensor)
                        and down.dim() == 2 and up.dim() == 2 and up.shape[1] == down.shape[0]
                        and (down.shape[1], up.shape[0]) == dims
                    )
                if not ok and name not in out:
                    out.append(name)
    return out


def _install(
    model: Any,
    plans: Sequence[lora_module.LoraPlan],
    strengths: tuple[float, ...],
    touched: list[str],
) -> None:
    modules = dict(model.named_modules())
    for index, plan in enumerate(plans):
        for name, deltas in plan.items():
            module = modules[name]
            if not hasattr(module, _TERMS):
                setattr(module, _TERMS, [])
                setattr(module, _SCALES, [])
                setattr(module, _KRONS, [])
                setattr(module, _HOOK, module.register_forward_hook(_forward, with_kwargs=True))
                touched.append(name)
            for down, up, unit in deltas:
                _add_term(module, index, down, up, unit, strengths[index])


def _add_term(module: Any, index: int, down: Any, up: Any, unit: float, strength: float) -> None:
    anchor = _anchor(module)
    dtype = getattr(module, "compute_dtype", None)
    if dtype is None and anchor is not None and anchor.dtype.is_floating_point:
        dtype = anchor.dtype
    # Follows the weight where the policy put it; a meta weight (accelerate offload) has no home.
    device = anchor.device if anchor is not None and not anchor.is_meta else down.device
    slot = len(getattr(module, _SCALES))
    is_kron = isinstance(down, kron.Kron)
    if is_kron:
        # Factors stay fp32: they are small, and the Kronecker product amplifies rounding.
        down, up = down.w1.float(), down.w2.float()
        dtype = None
    # Non-persistent buffers: ``.to()`` and model offload carry them, and no state_dict sees them.
    module.register_buffer(f"{_DOWN}{slot}", down.to(device, dtype or down.dtype), persistent=False)
    module.register_buffer(f"{_UP}{slot}", up.to(device, dtype or up.dtype), persistent=False)
    getattr(module, _KRONS).append(is_kron)
    getattr(module, _TERMS).append((index, unit))
    getattr(module, _SCALES).append(unit * strength)


def _rescale(model: Any, state: _Attached, strengths: tuple[float, ...]) -> None:
    modules = dict(model.named_modules())
    for name in state.modules:
        module = modules[name]
        terms: list[tuple[int, float]] = getattr(module, _TERMS)
        setattr(module, _SCALES, [unit * strengths[index] for index, unit in terms])
    setattr(model, _STATE, _Attached(state.files, strengths, state.modules))


def _forward(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
    import torch.nn.functional as F  # noqa: N812

    x: torch.Tensor = args[0] if args else kwargs["input"]
    out: torch.Tensor = output
    krons: list[bool] = getattr(module, _KRONS)
    for slot, scale in enumerate(getattr(module, _SCALES)):
        if not scale:
            continue
        down: torch.Tensor = module.get_buffer(f"{_DOWN}{slot}")
        up: torch.Tensor = module.get_buffer(f"{_UP}{slot}")
        # Group offload with streams moves only the tensors it saw at install, so this one may lag.
        if down.device != x.device:
            down, up = down.to(x.device, non_blocking=True), up.to(x.device, non_blocking=True)
        if krons[slot]:
            delta = kron.apply(x.to(down.dtype), down, up)
        else:
            delta = F.linear(F.linear(x.to(down.dtype), down), up)
        out = out + (delta * scale).to(out.dtype)
    return out


def _anchor(module: Any) -> torch.Tensor | None:
    """The stored weight, never ``ComfyInt8Linear.weight``, which is a dequantised copy."""
    own = dict(module.named_parameters(recurse=False)) | dict(module.named_buffers(recurse=False))
    return own.get("weight", own.get("qweight"))


def _dims(module: Any) -> tuple[int, int] | None:
    """``(in, out)`` of something a live adapter can ride on; None for a conv or anything else."""
    import torch

    from .int8_linear import ComfyInt8Linear

    if isinstance(module, torch.nn.Linear | ComfyInt8Linear):
        return int(module.in_features), int(module.out_features)
    return None


def _unwrap(model: Any) -> Any:
    # ``torch.compile`` wraps the model, and its module names gain an ``_orig_mod.`` prefix.
    return getattr(model, "_orig_mod", model)


def file_identity(path: str) -> tuple[str, int, int]:
    """``(path, mtime_ns, size)``: a retrained file at the same path must not pass as attached."""
    try:
        stat = os.stat(path)
    except OSError:
        return (path, 0, 0)
    return (path, stat.st_mtime_ns, stat.st_size)


def _announce(label: str, loras: Sequence[LoraRef], blocked: list[str]) -> None:
    key = (label, tuple(ref.file for ref in loras))
    if key in _ANNOUNCED:
        return
    _ANNOUNCED.add(key)
    logger.info(
        "%s: fusing this LoRA stack instead of attaching it live, because %d target(s) cannot take "
        "a live adapter (e.g. %s); a different stack will rebuild the model",
        label, len(blocked), blocked[0],
    )
