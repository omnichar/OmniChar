"""Map ComfyUI's Qwen-Image 2.1 DiT and VAE files onto the vendored diffusers modules."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ...errors import ComponentError
from ..comfy_int8 import MARKER_SUFFIX

_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")
#: ComfyUI's per-block int8 attention opt-in; Core runs the vendored attention instead.
_DROPPED_SUFFIXES = (".comfy_attention.config",)
#: ComfyUI fuses the SwiGLU gate and up projections, gate rows first (diffusers' own converter).
_FUSED_MLP = ".img_mlp.gate_up."
_MLP_PARTS = ("gate_layer", "proj")
_UNSUPPORTED_DTYPES = ("F8_E4M3", "F8_E5M2", "F8_E4M3FN", "U4", "I4")


@dataclass(frozen=True)
class Geometry:
    """``QwenImage21Transformer2DModel`` constructor arguments, read from the file's shapes."""

    num_layers: int
    num_attention_heads: int
    attention_head_dim: int
    in_channels: int
    context_in_dim: int
    mlp_ratio: int

    def config(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "num_attention_heads": self.num_attention_heads,
            "attention_head_dim": self.attention_head_dim,
            "in_channels": self.in_channels,
            "out_channels": self.in_channels,
            "context_in_dim": self.context_in_dim,
            "mlp_ratio": self.mlp_ratio,
        }


def strip_prefix(key: str) -> str:
    for prefix in _PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def is_qwen21(keys: Iterable[str]) -> bool:
    """Header-only: a single-stream DiT with one shared modulation and a txt_in projection."""
    names = {strip_prefix(k) for k in keys}
    return "modulation.1.weight" in names and "txt_in.text_norm.weight" in names


def geometry(shapes: Mapping[str, list[int]]) -> Geometry:
    s = {strip_prefix(k): v for k, v in shapes.items()}
    try:
        inner, in_channels = s["img_in.weight"]
        head_dim = s["transformer_blocks.0.attn.norm_q.weight"][0]
        context = s["txt_in.in_layer.weight"][1]
        mlp = s["transformer_blocks.0.img_mlp.out.weight"][1]
    except (KeyError, ValueError, IndexError) as error:
        raise ComponentError(f"This is not a Qwen-Image 2.1 checkpoint (no {error}).") from error
    blocks = {int(k.split(".")[1]) for k in s if k.startswith("transformer_blocks.")}
    if not blocks or blocks != set(range(len(blocks))) or inner % head_dim or mlp % inner:
        raise ComponentError("This Qwen-Image 2.1 checkpoint has a malformed block layout.")
    return Geometry(
        num_layers=len(blocks),
        num_attention_heads=inner // head_dim,
        attention_head_dim=head_dim,
        in_channels=in_channels,
        context_in_dim=context,
        mlp_ratio=mlp // inner,
    )


def check_loadable(dtypes: Mapping[str, str], int8_layers: Iterable[str]) -> None:
    """Refuse a quantisation this loader cannot run, before anything is read."""
    int8 = set(int8_layers)
    for key, dtype in dtypes.items():
        if dtype in _UNSUPPORTED_DTYPES:
            raise ComponentError(
                f"{key} is stored as {dtype}, which this loader cannot run. Use the int8 ConvRot "
                "or bf16 Qwen-Image 2.1 build."
            )
        if key.endswith(MARKER_SUFFIX) and key[: -len(MARKER_SUFFIX)] not in int8:
            raise ComponentError(
                f"{key[: -len(MARKER_SUFFIX)]} carries a quantisation other than int8 ConvRot. "
                "Use the int8 ConvRot or bf16 Qwen-Image 2.1 build."
            )


def target_names(key: str) -> list[str]:
    """Model tensor names a checkpoint key fills: none if dropped, two for the fused MLP."""
    name = strip_prefix(key)
    if name.endswith(_DROPPED_SUFFIXES) or name.endswith(MARKER_SUFFIX):
        return []
    if _FUSED_MLP in name:
        stem, leaf = name.split(_FUSED_MLP)
        return [f"{stem}.img_mlp.{part}.{leaf}" for part in _MLP_PARTS]
    return [name]


def int8_targets(int8_layers: Iterable[str]) -> list[str]:
    out: list[str] = []
    for layer in int8_layers:
        for name in target_names(f"{layer}.weight"):
            out.append(name.removesuffix(".weight"))
    return out


def source_index(keys: Iterable[str]) -> dict[str, tuple[str, int, int]]:
    """Model name -> (checkpoint key, part, parts): the rows ``part/parts`` of that tensor."""
    index: dict[str, tuple[str, int, int]] = {}
    for key in keys:
        names = target_names(key)
        for part, name in enumerate(names):
            index[name] = (key, part, len(names))
    return index


def rows_of(tensor: Any, part: int, parts: int, key: str) -> Any:
    """Rows ``part/parts`` of a fused tensor; per-row int8 scales split exactly like weights."""
    if parts == 1:
        return tensor
    rows = tensor.shape[0]
    if rows % parts:
        raise ComponentError(f"{key} has {rows} rows, which do not split into {parts}.")
    step = rows // parts
    return tensor[part * step:(part + 1) * step]


# --- VAE ------------------------------------------------------------------------------------------

_VAE_FIXED = {
    "conv1": "quant_conv",
    "conv2": "post_quant_conv",
    "encoder.conv1": "encoder.conv_in",
    "decoder.conv1": "decoder.conv_in",
    "encoder.head.0": "encoder.norm_out",
    "encoder.head.2": "encoder.conv_out",
    "decoder.head.0": "decoder.norm_out",
    "decoder.head.2": "decoder.conv_out",
}
_RESIDUAL = {"0": "norm1", "2": "conv1", "3": "norm2", "6": "conv2"}
_MIDDLE = re.compile(r"^(encoder|decoder)\.middle\.(\d+)\.(.+)$")
_STAGE = re.compile(r"^(encoder|decoder)\.(downsamples|upsamples)\.(\d+)\.\2\.(\d+)\.(.+)$")
_DIFFUSERS_VAE_MARKERS = ("encoder.conv_in.weight", "decoder.mid_block.resnets.0.conv1.weight")


def is_comfy_vae(keys: Iterable[str]) -> bool:
    names = set(keys)
    return "encoder.conv1.weight" in names and "decoder.head.2.weight" in names


def is_diffusers_vae(keys: Iterable[str]) -> bool:
    names = set(keys)
    return all(marker in names for marker in _DIFFUSERS_VAE_MARKERS)


def vae_key(key: str) -> str:
    """ComfyUI's Wan-style VAE key as the diffusers module names it."""
    stem, _, leaf = key.rpartition(".")
    if stem in _VAE_FIXED:
        return f"{_VAE_FIXED[stem]}.{leaf}"
    middle = _MIDDLE.match(key)
    if middle:
        side, index, rest = middle.groups()
        if index == "1":
            return f"{side}.mid_block.attentions.0.{rest}"
        resnet = 0 if index == "0" else 1
        return f"{side}.mid_block.resnets.{resnet}.{_residual(rest, key)}"
    stage = _STAGE.match(key)
    if stage:
        side, kind, block, inner, rest = stage.groups()
        group = "down_blocks" if kind == "downsamples" else "up_blocks"
        if rest.startswith(("resample.", "time_conv.")):
            sampler = "downsampler" if kind == "downsamples" else "upsampler"
            return f"{side}.{group}.{block}.{sampler}.{rest}"
        return f"{side}.{group}.{block}.resnets.{inner}.{_residual(rest, key)}"
    raise ComponentError(f"Unexpected tensor {key} in a ComfyUI Qwen-Image 2.1 VAE.")


def _residual(rest: str, key: str) -> str:
    if rest.startswith("shortcut."):
        return "conv_shortcut." + rest.removeprefix("shortcut.")
    part, _, leaf = rest.removeprefix("residual.").partition(".")
    if not rest.startswith("residual.") or part not in _RESIDUAL:
        raise ComponentError(f"Unexpected tensor {key} in a ComfyUI Qwen-Image 2.1 VAE.")
    return f"{_RESIDUAL[part]}.{leaf}"


def vae_shape(shape: list[int]) -> list[int]:
    """Comfy stores every conv 3D; diffusers' 2.1 VAE is 2D, so the unit time axis goes."""
    return [shape[0], shape[1], *shape[3:]] if len(shape) == 5 and shape[2] == 1 else shape
