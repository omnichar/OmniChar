"""Qwen-Image 2.1 training: a two-pass precache, the single-stream forward, int8 or bf16 base."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import blockswap
from .images import open_upright

#: The Trainer's paired-dataset mode: each target trains against its before image.
EDIT_MODE = "control"
#: Encoder slots cover 2x2 latent tokens of 16 px, so every side lands on 32 px.
_GRID = 32


def snap_resolution(resolution: int) -> int:
    return max(256, int(resolution) // _GRID * _GRID)


def shift_at(resolution: int) -> float:
    """``exp(mu)`` at a square size: the static shift the scheduler's exponential shift equals."""
    from ..models.qwenimage21 import pipeline as qp

    config = {"base_image_seq_len": 256, "max_image_seq_len": 8192, "max_shift": 0.9}
    tokens = (resolution // 16) ** 2
    return math.exp(qp.calculate_shift(tokens, config))


def precache(
    dataset_dir: str,
    models_dir: str,
    device: str,
    dtype: Any,
    resolution: int,
    flip: bool,
    want_unconditional: bool,
    mode: str = "",
    on_status: Callable[[str], None] | None = None,
    bucketed: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, float]:
    """Every target as latent tokens, its before image as reference tokens, its caption encoded."""
    from . import arch as archs
    from . import dataset as ds

    say = on_status or _silent
    ds.check_usable(dataset_dir, archs.QWEN21)
    triples = ds.image_triples(Path(dataset_dir))
    if not triples:
        raise RuntimeError("The exported dataset has no images.")
    edit = mode == EDIT_MODE
    if edit:
        unpaired = [t.target.name for t in triples if t.reference is None]
        if unpaired:
            raise RuntimeError(
                f"{len(unpaired)} image(s) have no before image, e.g. {unpaired[0]}. An edit LoRA "
                "trains on before/after pairs; add one beside each, or train in caption mode."
            )
    size = snap_resolution(resolution)
    say(f"encoding {len(triples)} image(s) at {size}px")
    root = Path(models_dir)
    items = _encode_pixels(root, triples, device, size, flip, edit, bucketed)
    say("encoding captions")
    unconditional = _encode_captions(root, items, device, dtype, want_unconditional)
    return items, unconditional, shift_at(size)


def _encode_pixels(
    root: Path,
    triples: list[Any],
    device: str,
    size: int,
    flip: bool,
    edit: bool,
    bucketed: bool,
) -> list[dict[str, Any]]:
    import torch
    from PIL import Image

    from ..models.qwenimage21 import encoders, sizes
    from ..models.qwenimage21 import pipeline as qp
    from ..models.qwenimage21 import requirements as reqs
    from . import buckets
    from . import dataset as ds

    def shape(image: Any, bucket: tuple[int, int], mirrored: bool) -> Any:
        if bucketed:
            return buckets.fit(image, bucket, mirrored)
        return ds._square(image, size, mirrored)  # pyright: ignore[reportPrivateUsage]

    vae_file = reqs.resolve_vae(root=root)
    if vae_file is None:
        raise RuntimeError(f"No Qwen-Image 2.1 VAE found. Add {reqs.VAE_FILE} to the vae folder.")
    vae = encoders.build_vae(str(vae_file), torch.bfloat16, device)
    items: list[dict[str, Any]] = []
    with torch.no_grad():
        for triple in triples:
            opened = open_upright(triple.target)
            # The target picks the bucket and its before image shares it, so the pair aligns.
            bucket = buckets.bucket_for(opened.width, opened.height, size)
            for mirrored in (False, True) if flip else (False,):
                target = shape(opened, bucket, mirrored)
                w, h = target.size
                z = qp.encode_latents(vae, qp.pixels(target, w, h, device, torch.bfloat16))
                item: dict[str, Any] = {"latent": z[0, :, 0].cpu(), "caption": triple.caption}
                if edit and triple.reference is not None:
                    before = shape(open_upright(triple.reference), bucket, mirrored)
                    # Inference feeds every reference at 1 MP whatever the output size, so train so.
                    rw, rh = sizes.at_area(before.size)
                    before = before.resize((rw, rh), Image.Resampling.LANCZOS)
                    rz = qp.encode_latents(vae, qp.pixels(before, rw, rh, device, torch.bfloat16))
                    item["ref"] = qp.pack(rz)[0].cpu()
                    item["ref_shape"] = torch.tensor([rh // 16, rw // 16], dtype=torch.long)
                    item["before"] = before
                items.append(item)
    del vae
    blockswap.reclaim()
    return items


def _encode_captions(
    root: Path, items: list[dict[str, Any]], device: str, dtype: Any, want_unconditional: bool
) -> dict[str, Any] | None:
    import torch

    from ..models.qwenimage21 import encoders as enc
    from ..models.qwenimage21 import pipeline as qp
    from ..models.qwenimage21 import requirements as reqs

    encoder_file = reqs.resolve_text_encoder(root=root)
    if encoder_file is None:
        raise RuntimeError(f"No Qwen3-VL 8B encoder found. Add {reqs.TEXT_ENCODER_FILE}.")
    small = blockswap.card_below(Path(encoder_file).stat().st_size + 3 * 1024**3, device)
    model, processor = enc.build_text_encoder(str(encoder_file), dtype, "cpu" if small else device)
    held = [model]
    if small:
        from ..models.offload import stream_blocks

        # A card that cannot hold the encoder borrows it a layer at a time, like generation.
        model.visual.to(device)
        for child_name, child in model.language_model.named_children():
            if child_name != "layers":
                child.to(device)
        stream_blocks(model.language_model.layers, device)

    def features(caption: str, images: list[Any]) -> dict[str, Any]:
        cond = qp.encode(held[0], processor, caption, images, device)
        return {"embed": cond.embeds.to(torch.bfloat16), "slots": cond.image_slots}

    with torch.no_grad():
        for item in items:
            before = item.pop("before", None)
            item.update(features(str(item.pop("caption")), [before] if before is not None else []))
        # Dropout drops the reference too, as Ideogram's recipe does, so one null fits all.
        unconditional = (
            {
                **features("", []),
                "ref": torch.zeros(0, 64),
                "ref_shape": torch.zeros(0, dtype=torch.long),
            }
            if want_unconditional else None
        )
    held.clear()
    del model
    blockswap.reclaim()
    return unconditional


def forward(transformer: Any, noisy: Any, timestep: Any, item: dict[str, Any]) -> Any:
    """One velocity prediction over ``[text with reference slots][reference][target]``."""
    import torch

    from ..models.qwenimage21 import pipeline as qp

    channels, height, width = noisy.shape
    target = noisy.reshape(1, channels, height * width).transpose(1, 2)
    shapes: list[tuple[int, int, int]] = []
    hidden = target
    ref = item.get("ref")
    if ref is not None and int(ref.shape[0]):
        rh, rw = (int(v) for v in item["ref_shape"].tolist())
        shapes.append((1, rh, rw))
        hidden = torch.cat([ref.unsqueeze(0).to(target.dtype), target], dim=1)
    shapes.append((1, height, width))
    out = transformer(
        hidden_states=hidden,
        encoder_hidden_states=item["embed"].unsqueeze(0),
        timestep=timestep.reshape(1).to(target.dtype),
        img_shapes=[shapes],
        img_mask=qp.target_slots(item["slots"], height * width).to(noisy.device),
        return_dict=False,
    )[0]
    return out[0, -height * width:].transpose(0, 1).reshape(channels, height, width)


def load_base(
    file: str,
    device: str,
    dtype: Any,
    quant: Any,
    resolution: int = 1024,
    adapter: str | None = None,
) -> Any:
    """The frozen base, its int8 layers trainable through, block swap planned for small cards."""
    from ..device.policy import Quantization
    from ..graph.loader_runners import LoraRef
    from ..models.qwenimage21.load import BLOCKS, build_transformer
    from . import arch as archs

    int8 = quant is Quantization.INT8
    swapping = blockswap.swap_wanted(archs.QWEN21, file, device, int8, resolution)
    transformer: Any = build_transformer(
        file,
        dtype,
        Quantization.NONE if int8 else quant,
        device="cpu" if swapping else device,
        loras=(LoraRef(file=adapter, strength=1.0),) if adapter else (),
        convrot_int8=int8,
    )
    if swapping:
        for name, child in transformer.named_children():
            if name != BLOCKS:
                child.to(device)
        transformer.pos_embed.freqs = [f.to(device) for f in transformer.pos_embed.freqs]
    transformer.block_swap = None
    native = transformer.enable_gradient_checkpointing

    def checkpointing() -> None:
        if swapping:
            transformer.block_swap = blockswap.install_swap(
                transformer, BLOCKS, archs.QWEN21, device, resolution
            )
        native()

    transformer.enable_gradient_checkpointing = checkpointing
    return transformer



def _silent(_text: str) -> None:
    return None
