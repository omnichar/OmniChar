"""Ideogram 4.6 training: a two-pass precache, the packed forward, and the base on int8 or bf16."""

from __future__ import annotations

import gc
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
    _reclaim()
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
    small = _card_below(Path(encoder_file).stat().st_size + 2 * 1024**3, device)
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
    _reclaim()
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
    swapping = _swap_wanted(file, device, int8, resolution)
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
            transformer.block_swap = _install_swap(transformer, device, resolution)
        enable_checkpointing(transformer)

    # The trainer asks for diffusers' spelling, which this model would refuse as unsupported.
    transformer.enable_gradient_checkpointing = checkpointing
    return transformer


def _block_bytes(block: Any) -> int:
    from .blockswap import frozen_tensors

    return sum(t.numel() * t.element_size() for t in frozen_tensors(block))


def _activation_bytes(resolution: int) -> int:
    from . import models

    return models._activation_bytes(IDEOGRAM46_KEY, resolution)  # pyright: ignore[reportPrivateUsage]


def _card_below(need: int, device: str) -> bool:
    import torch

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties(torch.device(device)).total_memory < need


def _resident_bytes(on_disk: int, int8: bool) -> int:
    """Storing a bf16 file int8 at load halves it; an int8 file is already its resident size."""
    return on_disk // 2 if int8 and on_disk >= 12 * 1024**3 else on_disk


def _swap_wanted(file: str, device: str, int8: bool, resolution: int) -> bool:
    """Whether the whole base plus activations would overflow this card."""
    import torch

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return False
    resident = _resident_bytes(Path(file).stat().st_size, int8)
    card = torch.cuda.get_device_properties(torch.device(device)).total_memory
    from .blockswap import MARGIN_BYTES

    return resident + _activation_bytes(resolution) + MARGIN_BYTES > card


def _install_swap(transformer: Any, device: str, resolution: int) -> Any:
    """Size the swap from the card, move the adapter on, and lend swapped blocks per forward."""
    import torch

    from .blockswap import BlockSwap, blocks_to_swap

    blocks = list(transformer.layers)
    sizes = [_block_bytes(b) for b in blocks]
    swapped = blocks_to_swap(
        torch.cuda.get_device_properties(torch.device(device)).total_memory,
        sum(_block_bytes(c) for n, c in transformer.named_children() if n != "layers"),
        sizes,
        _activation_bytes(resolution),
    )
    for i, block in enumerate(blocks):
        if i >= swapped:
            block.to(device)
    for p in transformer.parameters():
        if p.requires_grad and p.device.type != torch.device(device).type:
            p.data = p.data.to(device)
    rest = torch.nn.ModuleList(c for n, c in transformer.named_children() if n != "layers")
    swap = BlockSwap(blocks, swapped, device, rest)
    swap.install()
    print(f"Block swap: {swapped} of {len(blocks)} blocks from host RAM", flush=True)
    return swap


def _silent(_text: str) -> None:
    return None


def _reclaim() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
