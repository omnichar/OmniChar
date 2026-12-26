"""Ideogram 4.6 training: a two-pass precache, the packed forward, and the base on int8 or bf16."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import blockswap
from .images import open_upright

#: The reference recipe's logit-normal mean before the 0.5 * log(pixels / 512^2) resolution shift.
BASE_LOGIT_MEAN = 1.0
#: References and targets share one crop, so the reference grid (32 px) bounds the resolution.
_GRID = 32
#: The Trainer's paired-dataset mode: each target trains against its before image.
EDIT_MODE = "control"


IDEOGRAM46_KEY = "ideogram-4.6"


def logit_mean(resolution: int) -> float:
    """The noise distribution's mean at a square training size, as diffusers' trainer shifts it."""
    return BASE_LOGIT_MEAN + 0.5 * math.log((resolution * resolution) / (512.0 * 512.0))


def snap_resolution(resolution: int) -> int:
    return max(256, int(resolution) // _GRID * _GRID)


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
    """Every target as image tokens, its reference as reference tokens, its caption as features."""
    from . import arch as archs
    from . import dataset as ds

    say = on_status or _silent
    ds.check_usable(dataset_dir, archs.IDEOGRAM46)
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
    items = _encode_pixels(root, triples, device, dtype, size, flip, edit, bucketed)
    say("encoding captions")
    unconditional = _encode_captions(root, items, device, dtype, want_unconditional)
    return items, unconditional, logit_mean(size)


def _encode_pixels(
    root: Path,
    triples: list[Any], device: str, dtype: Any, size: int, flip: bool, edit: bool,
    bucketed: bool = False,
) -> list[dict[str, Any]]:
    import torch

    from ..models.ideogram46 import encoders
    from ..models.ideogram46 import packing as pk
    from ..models.ideogram46 import requirements as reqs
    from . import buckets
    from . import dataset as ds

    def shape(image: Any, bucket: tuple[int, int], mirrored: bool) -> Any:
        if bucketed:
            return buckets.fit(image, bucket, mirrored)
        return ds._square(image, size, mirrored)  # pyright: ignore[reportPrivateUsage]

    vae_file = reqs.resolve_vae(root=root)
    if vae_file is None:
        raise RuntimeError(f"No FLUX.2 VAE found. Add {reqs.VAE_FILE} to the vae folder.")
    vae = encoders.build_vae(str(vae_file), torch.bfloat16, device)
    codec = pk.LatentCodec(device)
    items: list[dict[str, Any]] = []
    with torch.no_grad():
        for triple in triples:
            opened = open_upright(triple.target)
            # The target picks the bucket and its before image shares it, so the pair aligns.
            bucket = buckets.bucket_for(opened.width, opened.height, size)
            for mirrored in (False, True) if flip else (False,):
                target = shape(opened, bucket, mirrored)
                z = pk.encode_pixels(vae, pk.to_pixels(target, device), torch.bfloat16)
                tokens, grid = codec.image_tokens(z)
                item: dict[str, Any] = {
                    "latent": tokens[0].cpu(),
                    "grid": torch.tensor(grid, dtype=torch.long),
                    "caption": triple.caption,
                }
                if edit and triple.reference is not None:
                    before = shape(open_upright(triple.reference), bucket, mirrored)
                    rz = pk.encode_pixels(vae, pk.to_pixels(before, device), torch.bfloat16)
                    ref, ref_grid = codec.reference_tokens(rz)
                    item["ref"] = ref.cpu()
                    item["ref_grids"] = torch.tensor([ref_grid], dtype=torch.long)
                items.append(item)
    del vae
    blockswap.reclaim()
    return items


def _encode_captions(
    root: Path, items: list[dict[str, Any]], device: str, dtype: Any, want_unconditional: bool
) -> dict[str, Any] | None:
    import torch

    from ..models.ideogram46 import encoders as enc
    from ..models.ideogram46 import packing as pk
    from ..models.ideogram46 import requirements as reqs

    encoder_file = reqs.resolve_text_encoder(root=root)
    if encoder_file is None:
        raise RuntimeError(f"No Qwen3-VL 8B encoder found. Add {reqs.TEXT_ENCODER_FILE}.")
    small = blockswap.card_below(Path(encoder_file).stat().st_size + 2 * 1024**3, device)
    encoders = list(enc.build_text_encoder(str(encoder_file), dtype, "cpu" if small else device))
    if small:
        from ..models.ideogram46.memory import stream

        # A card that cannot hold the 9.4GB encoder borrows it a layer at a time, like generation.
        stream(getattr(encoders[0], "language_model", encoders[0]), device)

    def features(caption: str, edit: bool) -> Any:
        ids = pk.tokenize(encoders[1], caption or "", add_generation_prompt=not edit)
        packed = pk.pack([ids], [(None, ())], 0, 0, pk.REF_CHANNELS, device)
        return pk.text_features(encoders[0], packed)[0].to(torch.bfloat16).cpu()

    with torch.no_grad():
        for item in items:
            item["embed"] = features(str(item.pop("caption")), "ref" in item)
        # Dropout drops the reference too, as the reference recipe does, so one null fits all.
        unconditional = (
            {
                "embed": features("", False),
                "ref": torch.zeros(0, pk.REF_CHANNELS),
                "ref_grids": torch.zeros(0, 2, dtype=torch.long),
            }
            if want_unconditional else None
        )
    encoders.clear()
    blockswap.reclaim()
    return unconditional


def forward(transformer: Any, noisy: Any, timestep: Any, item: dict[str, Any]) -> Any:
    """One velocity prediction over ``[text][reference][image]``, as the sampler packs it."""
    import torch

    from ..models.ideogram46 import forward as fw
    from ..models.ideogram46 import packing as pk

    embed = item["embed"]
    text_len = int(embed.shape[0])
    grid_h, grid_w = (int(v) for v in item["grid"].tolist())
    ref = item.get("ref")
    grids: list[pk.Grid] = []
    if ref is not None and int(ref.shape[0]):
        grids = [(int(h), int(w)) for h, w in item["ref_grids"].tolist()]
    device = noisy.device
    packed = pk.pack(
        [torch.zeros(text_len, dtype=torch.long)],
        [(ref if grids else None, grids)],
        grid_h,
        grid_w,
        int(transformer.config.ref_in_channels),
        device,
    )
    cond = fw.prepare(
        transformer,
        features=[embed],
        ref_latents=packed.ref_latents,
        position_ids=packed.position_ids,
        segment_ids=packed.segment_ids,
        indicator=packed.indicator,
        image_start=packed.cond_len,
    )
    return fw.velocity(transformer, cond, noisy.unsqueeze(0), timestep.reshape(1).float())[0]


def load_base(
    file: str,
    device: str,
    dtype: Any,
    quant: Any,
    resolution: int = 1024,
    adapter: str | None = None,
) -> Any:
    """The frozen base, its int8 layers trainable through, with checkpointing installed for it."""
    from ..device.policy import Quantization
    from ..graph.loader_runners import LoraRef
    from ..models.ideogram46.load import build_transformer
    from .moss import enable_checkpointing

    int8 = quant is Quantization.INT8
    swapping = blockswap.swap_wanted(IDEOGRAM46_KEY, file, device, int8, resolution)
    transformer: Any = build_transformer(
        file,
        dtype,
        Quantization.NONE if int8 else quant,
        device="cpu" if swapping else device,
        # Fused before any int8 storage, so the training adapter is exact on both precisions.
        loras=(LoraRef(file=adapter, strength=1.0),) if adapter else (),
        convrot_int8=int8,
    )
    if swapping:
        # The blocks wait on the host; the plan is settled once the adapter is in and frozen.
        for name, child in transformer.named_children():
            if name != "layers":
                child.to(device)
    transformer.block_swap = None

    def checkpointing() -> None:
        if swapping:
            transformer.block_swap = blockswap.install_swap(
                transformer, "layers", IDEOGRAM46_KEY, device, resolution
            )
        enable_checkpointing(transformer)

    # The trainer asks for diffusers' spelling, which this model would refuse as unsupported.
    transformer.enable_gradient_checkpointing = checkpointing
    return transformer



def _silent(_text: str) -> None:
    return None
