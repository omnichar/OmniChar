"""Qwen-Image 2.1's Qwen3-VL 8B encoder (vision tower kept, for edits) and VAE from single files."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ...device.policy import Quantization
from ...errors import ComponentError
from .. import loaders
from ..checkpoint import CheckpointReader
from ..comfy_int8 import MARKER_SUFFIX, SCALE_SUFFIX, int8_layers_of, is_int8_file
from . import convert

logger = logging.getLogger("inline_core.qwenimage21")

ARCH = "qwen-image-2.1"


def encoder_key(key: str) -> str | None:
    """A ComfyUI Qwen3-VL key on ``Qwen3VLModel``; None for the LM head the encoder never runs."""
    if key.startswith("lm_head."):
        return None
    name = key.removeprefix("model.")
    return name if name.startswith("visual.") else f"language_model.{name}"


def load_processor() -> Any:
    import transformers

    lib: Any = transformers
    root = loaders.ensure_assets(ARCH)
    return lib.AutoProcessor.from_pretrained(str(root / "processor"), local_files_only=True)


def build_text_encoder(
    file: str, dtype: torch.dtype, device: str | None, quant: Quantization = Quantization.NONE
) -> tuple[Any, Any]:
    """Uncached, for the training precache, which frees the encoder before the base loads."""
    import transformers
    from accelerate import init_empty_weights  # pyright: ignore[reportMissingTypeStubs]

    from ..int8_linear import dequantize, swap_linears

    lib: Any = transformers
    root = loaders.ensure_assets(ARCH)
    config: Any = lib.AutoConfig.from_pretrained(str(root / "text_encoder"), local_files_only=True)
    with init_empty_weights():
        model: Any = lib.Qwen3VLModel(config)
    name = Path(file).name
    with CheckpointReader(file) as reader:
        modules = dict(model.named_modules())
        int8 = {
            target.removesuffix(".weight"): spec
            for layer, spec in int8_layers_of(reader, name).items()
            if (target := encoder_key(f"{layer}.weight")) is not None
        }
        linears = {k: v for k, v in int8.items() if isinstance(modules.get(k), nn.Linear)}
        swap_linears(model, linears, dtype)
        state: dict[str, torch.Tensor] = {}
        for key in reader.keys():
            target = encoder_key(key)
            if target is None or target.endswith(MARKER_SUFFIX):
                continue
            state[target] = reader.get_tensor(key, device=device or "cpu")
    for table in int8.keys() - linears.keys():
        codes, scale = state.pop(f"{table}.weight"), state.pop(f"{table}{SCALE_SUFFIX}")
        state[f"{table}.weight"] = dequantize(codes, scale, int8[table])
    state = {
        k: v.to(dtype) if v.is_floating_point() and not k.endswith(SCALE_SUFFIX) else v
        for k, v in state.items()
    }
    result = model.load_state_dict(state, strict=False, assign=True)
    odd = [*result.missing_keys, *result.unexpected_keys]
    if odd:
        raise ComponentError(
            f"'{name}' is not a Qwen3-VL 8B encoder with its vision tower: "
            f"{len(result.missing_keys)} missing and {len(result.unexpected_keys)} unexpected "
            f"tensors, starting with {odd[0]}."
        )
    state.clear()
    for module in model.modules():
        if "rotary" in type(module).__name__.lower():
            module.to(device or "cpu")
    if not linears:
        loaders._quantize_in_place(model.language_model, quant)  # pyright: ignore[reportPrivateUsage]
    logger.info("%s: Qwen3-VL with vision, %d int8 ConvRot layers", name, len(linears))
    return model.eval(), load_processor()


def load_text_encoder(
    file: str,
    dtype: torch.dtype,
    quant: Quantization = Quantization.NONE,
    device: str | None = None,
    stream_to: str | None = None,
) -> tuple[Any, Any]:
    """Cached; ``stream_to`` parks the language model on the host and streams its layers."""

    def build() -> tuple[Any, Any]:
        model, processor = build_text_encoder(file, dtype, device, quant)
        if stream_to is not None:
            from ..offload import stream_blocks

            model.visual.to(stream_to)
            language = model.language_model
            for child_name, child in language.named_children():
                if child_name != "layers":
                    child.to(stream_to)
            stream_blocks(language.layers, stream_to)
        return model, processor

    effective = Quantization.NONE if is_int8_file(file) else quant
    key = (
        ARCH, "text_encoder", file, str(dtype), effective.value, device or "cpu",
        f"stream:{stream_to}",
    )
    return loaders._cached(key, build)  # pyright: ignore[reportPrivateUsage]


def build_vae(file: str, dtype: torch.dtype, device: str | None = None) -> Any:
    """The 2.1 VAE from ComfyUI's Wan-style file or diffusers' own, refusing any other VAE."""
    from .vendor.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21

    name = Path(file).name
    with CheckpointReader(file) as reader:
        keys = reader.keys()
        comfy = convert.is_comfy_vae(keys)
        if not comfy and not convert.is_diffusers_vae(keys):
            raise ComponentError(f"'{name}' is not a Qwen-Image 2.1 VAE.")
        state: dict[str, torch.Tensor] = {}
        for key in keys:
            tensor = reader.get_tensor(key, device=device or "cpu")
            if comfy:
                key = convert.vae_key(key)
                tensor = tensor.reshape(convert.vae_shape(list(tensor.shape)))
            state[key] = tensor
    root = loaders.ensure_assets(ARCH)
    cls: Any = AutoencoderKLQwenImage21
    config: Any = cls.load_config(str(root), subfolder="vae", local_files_only=True)
    model: Any = cls.from_config(config)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        # The original Qwen-Image VAE (Krea 2's) has 16 channels at 8x: same family, wrong file.
        raise ComponentError(
            f"'{name}' does not fit the Qwen-Image 2.1 VAE (64 channels, 16x). Download "
            "qwen_image_2.1_vae_bf16.safetensors from the node's model popup."
        ) from error
    return model.to(device=device or "cpu", dtype=dtype).eval()


def load_vae(file: str, dtype: torch.dtype, device: str | None = None) -> Any:
    key = (ARCH, "vae", file, str(dtype), device or "cpu")
    return loaders._cached(key, lambda: build_vae(file, dtype, device))  # pyright: ignore[reportPrivateUsage]
