"""Bring diffusers-trained Ideogram 4.6 LoRAs onto the fused module names the vendored model has."""

from __future__ import annotations

from typing import Any

from ...errors import ComponentError
from .. import kron
from ..lora import emit, split_key

_QKV_PARTS = ("attention.to_q", "attention.to_k", "attention.to_v")
_RENAMES = {"attention.to_out.0": "attention.o"}
_WRAPPERS = ("diffusion_model.", "transformer.", "base_model.model.")


def adapt(state: dict[str, Any]) -> dict[str, Any]:
    """An adapter with split q/k/v rewritten onto ``attention.qkv``; a fused one passes through."""
    grouped = _group(state)
    if not any(stem.endswith(_QKV_PARTS + tuple(_RENAMES)) for stem in grouped):
        return state
    out: dict[str, Any] = {}
    fused: dict[str, dict[str, dict[str, Any]]] = {}
    for stem, tensors in grouped.items():
        part = next((p for p in _QKV_PARTS if stem.endswith(p)), None)
        if part is not None:
            fused.setdefault(stem[: -len(part)], {})[part] = tensors
            continue
        renamed = next((stem[: -len(k)] + v for k, v in _RENAMES.items() if stem.endswith(k)), stem)
        _emit(out, renamed, tensors)
    for block, parts in fused.items():
        _emit(out, f"{block}attention.qkv", _fuse(block, parts))
    return out


def _group(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for key, value in state.items():
        if (split := split_key(key)) is None:
            continue
        stem, role = split
        for wrapper in _WRAPPERS:
            stem = stem.removeprefix(wrapper)
        grouped.setdefault(stem, {})[role] = value
    return grouped


def _emit(out: dict[str, Any], stem: str, tensors: dict[str, Any]) -> None:
    emit(out, stem, tensors)


def _fuse(block: str, parts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """``[Bq@Aq; Bk@Ak; Bv@Av]`` as one adapter, each part pre-scaled so no alpha is left over."""
    import torch

    present = [parts[p] for p in _QKV_PARTS if p in parts]
    if any(kron.is_lokr(p) for p in present):
        # A sum of Kronecker products is not one, so split q/k/v LoKRs have no fused form.
        raise ComponentError(f"{block}attention has a LoKR on split q/k/v, which cannot fuse.")
    if any("down" not in p or "up" not in p for p in present):
        raise ComponentError(f"{block}attention has a q/k/v adapter without both halves.")
    template = present[0]
    width = template["up"].shape[0]
    downs: list[Any] = []
    ups: list[Any] = []
    for name in _QKV_PARTS:
        tensors = parts.get(name)
        if tensors is None:
            # An adapter that skipped k or v leaves that third of the fused rows unchanged.
            downs.append(torch.zeros_like(template["down"][:1]))
            ups.append(torch.zeros(width, 1, dtype=template["up"].dtype))
            continue
        rank = tensors["down"].shape[0]
        alpha = tensors.get("alpha")
        scale = 1.0 if alpha is None else float(alpha) / float(rank)
        downs.append(tensors["down"])
        ups.append(tensors["up"].float().mul(scale).to(tensors["up"].dtype))
    diagonal: Any = torch.block_diag  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return {"down": torch.cat(downs, dim=0), "up": diagonal(*ups)}
