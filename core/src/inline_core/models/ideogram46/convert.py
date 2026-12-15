"""Map Ideogram 4.6 checkpoints onto the vendored transformer, torch-free planning."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ...errors import ComponentError
from ..comfy_int8 import MARKER_SUFFIX
from ..export_plan import Export, Source, invert

#: ComfyUI's per-block int8 attention opt-in; we run the reference SDPA instead.
DROPPED_SUFFIXES = (".comfy_attention.config",)
#: The rotary table the model rebuilds itself in fp32; never read from a file.
DERIVED = ("rotary_emb.inv_freq",)
_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")
_UNSUPPORTED_DTYPES = ("F8_E4M3", "F8_E5M2", "F8_E4M3FN", "U4", "I4")
#: The upstream diffusers port names attention apart; ours fuses q/k/v in [q; k; v] row order.
_SPLIT_QKV = (".attention.to_q.weight", ".attention.to_k.weight", ".attention.to_v.weight")
_SPLIT_OUT = ".attention.to_out.0.weight"


@dataclass(frozen=True)
class Geometry:
    """``Ideogram4_6Config`` arguments, read from a checkpoint's own shapes."""

    emb_dim: int
    num_layers: int
    num_heads: int
    intermediate_size: int
    adanln_dim: int
    in_channels: int
    ref_in_channels: int
    llm_features_dim: int

    def config(self) -> dict[str, Any]:
        return {
            "emb_dim": self.emb_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "intermediate_size": self.intermediate_size,
            "adanln_dim": self.adanln_dim,
            "in_channels": self.in_channels,
            "ref_in_channels": self.ref_in_channels,
            "llm_features_dim": self.llm_features_dim,
        }


def strip_prefix(key: str) -> str:
    for prefix in _PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def is_ideogram46(keys: Iterable[str]) -> bool:
    """Header-only: whether a checkpoint is an Ideogram 4.6 DiT, fused or diffusers-split."""
    names = {strip_prefix(k) for k in keys}
    return "ref_latent_proj.weight" in names and "reference_latent_indicator.weight" in names


def geometry(shapes: Mapping[str, list[int]]) -> Geometry:
    """The model's dimensions from tensor shapes, so a future build loads with no code change."""
    s = {strip_prefix(k): v for k, v in shapes.items()}
    try:
        emb_dim, in_channels = s["input_proj.weight"]
        ref_in = s["ref_latent_proj.weight"][1]
        llm_dim = s["llm_cond_proj.weight"][1]
        adanln = s["adaln_proj.weight"][0]
        head_dim = s["layers.0.attention.norm_q.weight"][0]
        intermediate = s["layers.0.feed_forward.w1.weight"][0]
    except (KeyError, ValueError, IndexError) as error:
        raise ComponentError(f"This is not an Ideogram 4.6 checkpoint (no {error}).") from error
    parts = [k.split(".") for k in s if k.startswith("layers.")]
    layers = {int(p[1]) for p in parts if p[1].isdigit()}
    if not layers or layers != set(range(len(layers))) or emb_dim % head_dim:
        raise ComponentError("This Ideogram 4.6 checkpoint has a malformed block layout.")
    return Geometry(
        emb_dim=emb_dim,
        num_layers=len(layers),
        num_heads=emb_dim // head_dim,
        intermediate_size=intermediate,
        adanln_dim=adanln,
        in_channels=in_channels,
        ref_in_channels=ref_in,
        llm_features_dim=llm_dim,
    )


def check_loadable(dtypes: Mapping[str, str], int8_layers: Iterable[str]) -> None:
    """Refuse a quantisation this loader cannot run, before anything is read."""
    int8 = set(int8_layers)
    for key, dtype in dtypes.items():
        if dtype in _UNSUPPORTED_DTYPES:
            raise ComponentError(
                f"{key} is stored as {dtype}, which this loader cannot run. Use the int8 ConvRot "
                "or bf16 Ideogram 4.6 build from the node's model popup."
            )
        if key.endswith(MARKER_SUFFIX) and key[: -len(MARKER_SUFFIX)] not in int8:
            raise ComponentError(
                f"{key[: -len(MARKER_SUFFIX)]} carries a quantisation other than int8 ConvRot. "
                "Use the int8 ConvRot or bf16 Ideogram 4.6 build."
            )


def source_index(keys: Iterable[str]) -> dict[str, list[str]]:
    """Model tensor name -> the checkpoint keys that fill it, several when q/k/v arrive split."""
    index: dict[str, list[str]] = {}
    split: dict[str, dict[str, str]] = {}
    for key in keys:
        name = strip_prefix(key)
        if name.endswith(DROPPED_SUFFIXES) or name in DERIVED or name.endswith(MARKER_SUFFIX):
            continue
        part = next((p for p in _SPLIT_QKV if name.endswith(p)), None)
        if part is not None:
            split.setdefault(name[: -len(part)], {})[part] = key
        elif name.endswith(_SPLIT_OUT):
            index[name[: -len(_SPLIT_OUT)] + ".attention.o.weight"] = [key]
        else:
            index[name] = [key]
    for stem, parts in split.items():
        if len(parts) != len(_SPLIT_QKV):
            raise ComponentError(f"{stem}.attention is missing part of its split q/k/v.")
        index[f"{stem}.attention.qkv.weight"] = [parts[p] for p in _SPLIT_QKV]
    return index


def model_sources(keys: Iterable[str]) -> dict[str, Source]:
    """``source_index`` in the shared shape the trainer's export and LoRA extraction read."""
    return {name: Source(tuple(found)) for name, found in source_index(keys).items()}


def export_plan(keys: Iterable[str]) -> dict[str, Export]:
    """The inverse of ``source_index``: a split base gets its q/k/v rows back from the fused one."""
    return invert(model_sources(keys))
