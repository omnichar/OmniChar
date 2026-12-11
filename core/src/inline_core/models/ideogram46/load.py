"""Ideogram 4.6 components from single files: the DiT streamed per block, int8 kept int8."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from ...device.policy import Quantization
from ...errors import ComponentError
from .. import loaders
from ..checkpoint import CheckpointReader
from ..comfy_int8 import SCALE_SUFFIX, int8_layers_of, is_int8_file
from . import convert, lora_keys
from .encoders import ARCH, load_text_encoder, load_vae
from .memory import STREAM, MemoryPlan, stream
from .vendor.modeling_ideogram4_6 import (
    Ideogram4_6Config,
    Ideogram4_6MRoPE,
    Ideogram4_6Transformer,
)

if TYPE_CHECKING:
    from ...graph.loader_runners import LoraRef

logger = logging.getLogger("inline_core.ideogram46")

#: Every Linear in a block, the set ComfyUI stores int8 and the ConvRot shrink quantizes.
BLOCK_LINEARS = (
    "attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3",
    "adaln_modulation",
)
#: Divides every block input width (512, 4608, 12288) and is a power of four, as ConvRot needs.
CONVROT_GROUP = 256


def build_transformer(
    file: str,
    dtype: torch.dtype,
    quant: Quantization = Quantization.NONE,
    device: str | None = None,
    loras: tuple[LoraRef, ...] = (),
    convrot_int8: bool = False,
) -> Ideogram4_6Transformer:
    """The DiT from a single file, uncached; ``convrot_int8`` stores a bf16 file's blocks int8."""
    from .. import lora as lora_module
    from ..comfy_int8 import Int8Spec
    from ..int8_linear import load_scale, quantize_linears, swap_linears

    name = Path(file).name
    with CheckpointReader(file) as handle:
        keys = handle.keys()
        if not convert.is_ideogram46(keys):
            raise ComponentError(f"'{name}' is not an Ideogram 4.6 diffusion model.")
        int8 = int8_layers_of(handle, name)
        convert.check_loadable(handle.dtypes(), int8)
        geometry = convert.geometry(handle.shapes())
        config = Ideogram4_6Config(**geometry.config())
        with torch.device("meta"):
            model: Any = Ideogram4_6Transformer(config)
        model = model.to(dtype)
        specs = {convert.strip_prefix(k): spec for k, spec in int8.items()}
        swap_linears(model, specs, dtype)
        # Resolved on the meta model, so a mismatched LoRA is refused before the multi-GB read.
        plan = lora_module.plan_loras(model, loras, translate=lora_keys.adapt)
        sources = convert.source_index(keys)
        for layer in specs:
            sources[f"{layer}.qweight"] = sources.pop(f"{layer}.weight")
        target_device = device or "cpu"
        staging = "cpu" if quant is Quantization.NF4 else target_device
        for prefix, chunk in _chunks(model):
            chunk.to_empty(device=staging)
            for tensor_name, target in _named_tensors(chunk, prefix):
                if tensor_name in convert.DERIVED:
                    continue
                found = sources.get(tensor_name)
                if found is None:
                    raise ComponentError(f"'{name}' has no tensor for {tensor_name}.")
                parts = [handle.get_tensor(key, device=staging) for key in found]
                source = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                if tensor_name.endswith(SCALE_SUFFIX):
                    source = load_scale(source, target.shape[0])
                target.data.copy_(source.reshape(target.shape).to(target.dtype))
            # Fuse before quantizing: a full-precision delta cannot be added to quantized weights.
            lora_module.apply_plan(chunk, plan, f"{prefix}.")
            if convrot_int8 and not int8 and prefix.startswith("layers."):
                quantize_linears(chunk, list(BLOCK_LINEARS), Int8Spec(CONVROT_GROUP))
                continue
            loaders._quantize_chunk(chunk, Quantization.NONE if int8 else quant, target_device)  # pyright: ignore[reportPrivateUsage]
    _restore_rotary(model, config, target_device)
    logger.info("%s: %d layers, %d kept int8 ConvRot", name, geometry.num_layers, len(specs))
    return model.eval()


def _restore_rotary(model: Any, config: Ideogram4_6Config, device: str) -> None:
    """A fresh fp32 frequency table: image positions start at 65536, where bf16 rounding shows."""
    head_dim = config.emb_dim // config.num_heads
    fresh = Ideogram4_6MRoPE(
        head_dim=head_dim, base=config.rope_theta, mrope_section=tuple(config.mrope_section)
    )
    model.rotary_emb.inv_freq = fresh.inv_freq.to(device=device, dtype=torch.float32)


def _chunks(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """Each block, then the small top-level modules: a block is the unit that bounds peak memory."""
    layers: nn.ModuleList = model.get_submodule("layers")  # type: ignore[assignment]
    for index, block in enumerate(layers):
        yield f"layers.{index}", block
    for child_name, child in model.named_children():
        if child_name != "layers":
            yield child_name, child


def _named_tensors(module: nn.Module, prefix: str) -> Iterator[tuple[str, torch.Tensor]]:
    for tensor_name, tensor in module.named_parameters():
        yield f"{prefix}.{tensor_name}", tensor
    for tensor_name, tensor in module.named_buffers():
        yield f"{prefix}.{tensor_name}", tensor


def load_transformer(
    file: str,
    dtype: torch.dtype,
    quant: Quantization = Quantization.NONE,
    device: str | None = None,
    loras: tuple[LoraRef, ...] = (),
    stream_to: str | None = None,
) -> Ideogram4_6Transformer:
    """Cached; ``stream_to`` parks the blocks on the host and streams them onto that device."""
    # Any shrink of a bf16 file is ConvRot int8, the same kernel the int8 build ships with.
    shrink = quant is not Quantization.NONE and not is_int8_file(file)
    key = (
        ARCH, "diffusion", file, str(dtype), "convrot-int8" if shrink else "none",
        device or "cpu", f"stream:{stream_to}", *loaders.lora_cache_key(loras),
    )

    def build() -> Ideogram4_6Transformer:
        model = build_transformer(
            file, dtype, Quantization.NONE, device, loras, convrot_int8=shrink
        )
        if stream_to is not None:
            stream(model, stream_to)
        return model

    return loaders._cached(key, build)  # pyright: ignore[reportPrivateUsage]


def assemble(
    *,
    diffusion_file: str,
    vae_file: str,
    text_encoder_file: str,
    dtype: torch.dtype,
    vae_dtype: torch.dtype,
    quant: Quantization = Quantization.NONE,
    exec_device: str = "cuda",
    plan: MemoryPlan | None = None,
    loras: tuple[LoraRef, ...] = (),
    cancel_check: Callable[[], None] | None = None,
) -> Any:
    """An ``Ideogram46Pipeline`` from three local files, each placed as the memory plan says."""
    from .pipeline import Ideogram46Pipeline

    plan = plan or MemoryPlan()
    on_card = plan.device_for_load

    def where(component: str) -> str | None:
        return exec_device if on_card[component] else None

    def streamed(mode: str) -> str | None:
        return exec_device if mode == STREAM and exec_device != "cpu" else None

    release = loaders._release_transient  # pyright: ignore[reportPrivateUsage]
    transformer = load_transformer(
        diffusion_file, dtype, quant, device=where("transformer"), loras=loras,
        stream_to=streamed(plan.transformer),
    )
    release()
    if cancel_check is not None:
        cancel_check()
    vae = load_vae(vae_file, vae_dtype, device=where("vae"))
    release()
    if cancel_check is not None:
        cancel_check()
    text_encoder, tokenizer = load_text_encoder(
        text_encoder_file, dtype, quant, device=where("text_encoder"),
        stream_to=streamed(plan.text_encoder),
    )
    release()
    return Ideogram46Pipeline(
        transformer=transformer,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        vae=vae,
        dtype=dtype,
        vae_dtype=vae_dtype,
        device=exec_device,
        plan=plan,
    )
