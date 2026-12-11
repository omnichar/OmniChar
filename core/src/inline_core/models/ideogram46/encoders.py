"""Ideogram 4.6's Qwen3-VL 8B text encoder and FLUX.2 VAE from single files."""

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
from .memory import stream

logger = logging.getLogger("inline_core.ideogram46")

ARCH = "ideogram-4.6"


def encoder_key(key: str) -> str | None:
    """A Qwen3-VL checkpoint key on the text-only model, or None for the vision tower and head."""
    name = key.removeprefix("model.").removeprefix("language_model.")
    if name.startswith(("visual.", "lm_head.")) or key.startswith("lm_head."):
        return None
    return name


def load_text_encoder(
    file: str,
    dtype: torch.dtype,
    quant: Quantization = Quantization.NONE,
    device: str | None = None,
    stream_to: str | None = None,
) -> tuple[Any, Any]:
    """Qwen3-VL 8B's language model and its tokenizer; the vision tower is never loaded."""

    def build() -> tuple[Any, Any]:
        model, tokenizer = _build_text_encoder(file, dtype, quant, device)
        if stream_to is not None:
            stream(getattr(model, "language_model", model), stream_to)
        return model, tokenizer

    effective = Quantization.NONE if is_int8_file(file) else quant
    key = (
        ARCH, "text_encoder", file, str(dtype), effective.value, device or "cpu",
        f"stream:{stream_to}",
    )
    return loaders._cached(key, build)  # pyright: ignore[reportPrivateUsage]


def build_text_encoder(
    file: str, dtype: torch.dtype, device: str | None, quant: Quantization = Quantization.NONE
) -> tuple[Any, Any]:
    """Uncached, for the training precache, which frees the encoder before the base loads."""
    return _build_text_encoder(file, dtype, quant, device)


def _build_text_encoder(
    file: str, dtype: torch.dtype, quant: Quantization, device: str | None
) -> tuple[Any, Any]:
    import transformers
    from accelerate import init_empty_weights  # pyright: ignore[reportMissingTypeStubs]

    from ..int8_linear import dequantize, swap_linears

    lib: Any = transformers
    root = loaders.ensure_assets(ARCH)
    config: Any = lib.AutoConfig.from_pretrained(str(root / "text_encoder"), local_files_only=True)
    tokenizer: Any = lib.AutoTokenizer.from_pretrained(
        str(root / "tokenizer"), local_files_only=True
    )
    with init_empty_weights():
        model: Any = lib.Qwen3VLTextModel(config.text_config)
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
            f"'{name}' is not a Qwen3-VL 8B text encoder: {len(result.missing_keys)} missing and "
            f"{len(result.unexpected_keys)} unexpected tensors, starting with {odd[0]}."
        )
    state.clear()
    model.rotary_emb.to(device or "cpu")
    if not linears:
        loaders._quantize_in_place(model, quant)  # pyright: ignore[reportPrivateUsage]
    logger.info("%s: Qwen3-VL text model, %d int8 ConvRot layers", name, len(linears))
    return model.eval(), tokenizer


def build_vae(file: str, dtype: torch.dtype, device: str | None = None) -> Any:
    """The FLUX.2 autoencoder as the reference builds it, from BFL's layout or diffusers'."""
    import safetensors.torch

    from .vendor.autoencoder import AutoEncoder, AutoEncoderParams, convert_diffusers_state_dict

    reader: Any = safetensors.torch.load_file  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    state: dict[str, torch.Tensor] = reader(file, device=device or "cpu")
    if any(".mid_block." in k or "conv_norm_out" in k for k in state):
        state = convert_diffusers_state_dict(state)
    model: Any = AutoEncoder(AutoEncoderParams())
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ComponentError(
            f"'{Path(file).name}' is not a FLUX.2 VAE. Download the FLUX.2 VAE from the node's "
            "model popup."
        ) from error
    return model.to(device=device or "cpu", dtype=dtype).eval()


def load_vae(file: str, dtype: torch.dtype, device: str | None = None) -> Any:
    key = (ARCH, "vae", file, str(dtype), device or "cpu")

    def build() -> Any:
        return build_vae(file, dtype, device)

    return loaders._cached(key, build)  # pyright: ignore[reportPrivateUsage]
