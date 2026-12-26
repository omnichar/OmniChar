"""Qwen-Image 2.1 components from single files: the DiT read per block, int8 kept int8."""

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
from .vendor.transformer_qwenimage21 import (
    QwenImage21Rope,
    QwenImage21TemporalTimesteps,
    QwenImage21Transformer2DModel,
)

if TYPE_CHECKING:
    from ...graph.loader_runners import LoraRef

logger = logging.getLogger("inline_core.qwenimage21")

#: Every Linear in a block, the set ComfyUI stores int8 and a ConvRot shrink quantizes.
BLOCK_LINEARS = (
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
    "img_mlp.proj", "img_mlp.gate_layer", "img_mlp.out",
)
#: Divides both block input widths (4096, 12288) and is a power of four, as ConvRot needs.
CONVROT_GROUP = 256
BLOCKS = "transformer_blocks"


def build_transformer(
    file: str,
    dtype: torch.dtype,
    quant: Quantization = Quantization.NONE,
    device: str | None = None,
    loras: tuple[LoraRef, ...] = (),
    convrot_int8: bool = False,
) -> QwenImage21Transformer2DModel:
    """The DiT from a single file, uncached; ``convrot_int8`` stores a bf16 file's blocks int8."""
    from .. import lora as lora_module
    from ..comfy_int8 import Int8Spec
    from ..int8_linear import load_scale, quantize_linears, swap_linears

    name = Path(file).name
    with CheckpointReader(file) as handle:
        keys = handle.keys()
        if not convert.is_qwen21(keys):
            raise ComponentError(f"'{name}' is not a Qwen-Image 2.1 diffusion model.")
        int8 = int8_layers_of(handle, name)
        convert.check_loadable(handle.dtypes(), int8)
        geometry = convert.geometry(handle.shapes())
        with torch.device("meta"):
            model: Any = QwenImage21Transformer2DModel(**geometry.config())
        model = nn.Module.to(model, dtype)
        targets = convert.int8_targets(convert.strip_prefix(k) for k in int8)
        specs = dict(zip(targets, _repeat_specs(int8), strict=True))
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
                found = sources.get(tensor_name)
                if found is None:
                    raise ComponentError(f"'{name}' has no tensor for {tensor_name}.")
                key, part, parts = found
                source = convert.rows_of(handle.get_tensor(key, device=staging), part, parts, key)
                if tensor_name.endswith(SCALE_SUFFIX):
                    source = load_scale(source, target.shape[0])
                target.data.copy_(source.reshape(target.shape).to(target.dtype))
            # Fuse before quantizing: a full-precision delta cannot be added to quantized weights.
            lora_module.apply_plan(chunk, plan, f"{prefix}.")
            if convrot_int8 and not int8 and prefix.startswith(f"{BLOCKS}."):
                quantize_linears(chunk, list(BLOCK_LINEARS), Int8Spec(CONVROT_GROUP))
                continue
            loaders._quantize_chunk(chunk, Quantization.NONE if int8 else quant, target_device)  # pyright: ignore[reportPrivateUsage]
    _restore_constants(model, target_device)
    logger.info("%s: %d blocks, %d kept int8 ConvRot", name, geometry.num_layers, len(specs))
    return model.eval()


def _restore_constants(model: Any, device: str) -> None:
    """RoPE and timestep tables are computed, never stored, so the meta build left them empty."""
    rope: Any = model.pos_embed
    fresh = QwenImage21Rope(theta=rope.theta, axes_dim=list(rope.axes_dim))
    fresh.freqs = [f.to(device) for f in fresh.freqs]
    model.pos_embed = fresh
    timesteps = QwenImage21TemporalTimesteps(timestep_dim=256)
    model.time_text_embed.time_proj = timesteps.to(device)


def _repeat_specs(int8: dict[str, Any]) -> Iterator[Any]:
    """Each source layer's spec once per model Linear it fills, in ``int8_targets`` order."""
    for layer, spec in int8.items():
        for _ in convert.target_names(f"{convert.strip_prefix(layer)}.weight"):
            yield spec


def _chunks(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """Each block, then the small top-level modules: a block is the unit that bounds peak memory."""
    blocks: nn.ModuleList = model.get_submodule(BLOCKS)  # type: ignore[assignment]
    for index, block in enumerate(blocks):
        yield f"{BLOCKS}.{index}", block
    for child_name, child in model.named_children():
        if child_name not in (BLOCKS, "pos_embed"):
            yield child_name, child


def _named_tensors(module: nn.Module, prefix: str) -> Iterator[tuple[str, torch.Tensor]]:
    for tensor_name, tensor in module.named_parameters():
        yield f"{prefix}.{tensor_name}", tensor
    for tensor_name, tensor in module.named_buffers(remove_duplicate=False):
        if tensor_name.endswith("time_proj.freqs"):
            continue
        yield f"{prefix}.{tensor_name}", tensor


def stream(model: Any, device: str) -> None:
    """Everything but the block stack on the card, the blocks streamed from host RAM one by one."""
    from ..offload import stream_blocks

    for child_name, child in model.named_children():
        if child_name != BLOCKS:
            child.to(device)
    model.pos_embed.freqs = [f.to(device) for f in model.pos_embed.freqs]
    stream_blocks(getattr(model, BLOCKS), device)


def load_transformer(
    file: str,
    dtype: torch.dtype,
    quant: Quantization = Quantization.NONE,
    device: str | None = None,
    loras: tuple[LoraRef, ...] = (),
    stream_to: str | None = None,
) -> QwenImage21Transformer2DModel:
    """Cached; ``stream_to`` parks the blocks on the host and streams them onto that device."""
    shrink = quant is not Quantization.NONE and not is_int8_file(file)
    key = (
        ARCH, "diffusion", file, str(dtype), "convrot-int8" if shrink else "none",
        device or "cpu", f"stream:{stream_to}", *loaders.lora_cache_key(loras),
    )

    def build() -> QwenImage21Transformer2DModel:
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
    plan: Any = None,
    loras: tuple[LoraRef, ...] = (),
    cancel_check: Callable[[], None] | None = None,
) -> Any:
    """A ``QwenImage21Pipeline`` from three local files, each placed as the memory plan says."""
    from ..ideogram46.memory import STREAM, MemoryPlan
    from .pipeline import QwenImage21Pipeline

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
    text_encoder, processor = load_text_encoder(
        text_encoder_file, dtype, quant, device=where("text_encoder"),
        stream_to=streamed(plan.text_encoder),
    )
    release()
    return QwenImage21Pipeline(
        transformer=transformer,
        text_encoder=text_encoder,
        processor=processor,
        vae=vae,
        dtype=dtype,
        vae_dtype=vae_dtype,
        device=exec_device,
        plan=plan,
    )
