"""Bring ComfyUI-named Qwen-Image 2.1 LoRAs onto the vendored model's split SwiGLU names."""

from __future__ import annotations

from typing import Any

from .. import kron
from ..lora import emit, split_key

_FUSED = "img_mlp.gate_up"
#: Gate rows come first in ComfyUI's fused projection, as diffusers' own converter splits them.
_PARTS = ("img_mlp.gate_layer", "img_mlp.proj")
_WRAPPERS = ("diffusion_model.", "transformer.", "base_model.model.")
_SUFFIXES = {"down": "lora_A.weight", "up": "lora_B.weight", "alpha": "alpha"}


def adapt(state: dict[str, Any]) -> dict[str, Any]:
    """An adapter on ``gate_up`` split into two halves; one already split passes through."""
    if not any(_FUSED in key for key in state):
        return state
    out: dict[str, Any] = {}
    fused: dict[str, dict[str, Any]] = {}
    for key, value in state.items():
        split = split_key(key)
        if split is None or _FUSED not in split[0]:
            out[key] = value
            continue
        stem, role = split
        for wrapper in _WRAPPERS:
            stem = stem.removeprefix(wrapper)
        fused.setdefault(stem, {})[role] = value
    for stem, tensors in fused.items():
        if kron.is_lokr(tensors):
            folded = kron.whole(tensors, stem)
            halves = kron.row_parts(folded["lokr_w1"], folded["lokr_w2"], len(_PARTS), stem)
            for part, (w1, w2) in zip(_PARTS, halves, strict=True):
                emit(out, stem.replace(_FUSED, part), {"lokr_w1": w1, "lokr_w2": w2})
            continue
        up = tensors.get("up")
        halves = up.chunk(2, dim=0) if up is not None else (None, None)
        for part, half in zip(_PARTS, halves, strict=True):
            target = stem.replace(_FUSED, part)
            for role, suffix in _SUFFIXES.items():
                value = half if role == "up" else tensors.get(role)
                if value is not None:
                    out[f"{target}.{suffix}"] = value
    return out
