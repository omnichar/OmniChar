"""Build the training cache: every latent and every conditioning tensor, before the base loads.

One seam so ``trainer.py`` stays a single loop. Most architectures load their VAE and text encoder
together, encode in one sweep and drop both; MiniMax H3 cannot hold those two at once and stages
them (see ``h3.py``). Either way the transformer loads into a card with nothing else on it.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import arch as archs
from . import dataset as ds
from . import models
from . import precache_store as store

#: Each video arch's sigma shift. H3's scheduler applies the same expression Z-Image's does, so the
#: arch samples through it unchanged; LTX's distilled schedule is shifted the same way. An arch
#: absent here reads its shift off the scheduler its encoders carry, as the image archs do.
_VIDEO_SHIFTS = {archs.MINIMAX_H3: 12.0, archs.LTX25: 12.0}


def build(
    dataset_dir: str,
    models_dir: str,
    arch: str,
    device: str,
    dtype: Any,
    resolution: int,
    *,
    base_mode: str = "raw",
    flip: bool = False,
    dropout: float = 0.0,
    clip_frames: int = 1,
    clip_window: str = "start",
    training_mode: str = archs.MODE_CLIP,
    bucketed: bool = False,
    cache_dir: str | None = None,
    on_status: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, float]:
    """Return ``(items, unconditional, shift)``, all as CPU tensors, with the encoders freed.

    ``on_status`` reports phase progress to the caller, which forwards it over the JSON protocol.
    Precaching a large dataset takes minutes, and a logger call would be dropped here: the trainer
    subprocess configures no logging handler, so anything below WARNING goes nowhere.

    ``cache_dir`` keeps the encode on disk between runs. Without it a resume re-encodes everything,
    which on a card that cannot hold the text conditioner means hours of CPU work to reach the step
    it left off at.
    """
    settings = {
        "resolution": resolution, "flip": flip, "dropout": dropout > 0,
        "clip_frames": clip_frames, "clip_window": clip_window,
        # A motion run caches a different shape of item, so it must not read a clip run's latents.
        "training_mode": training_mode,
    }
    # Only when on, so a cache written before buckets existed still matches a square run.
    if bucketed:
        settings["buckets"] = True
    # Only for a family whose members encode differently: klein 4B and 9B caption through
    # different-width encoders, so one's cache is the wrong shape for the other. Added rather than
    # always present because every key here changes the fingerprint, and an arch whose base cannot
    # vary would re-encode a valid cache for nothing - 19 minutes of it, on H3.
    base = models.loader_arch(arch, models_dir, base_mode)
    if base != arch:
        settings["base"] = base
    if arch == archs.QWEN21:
        from ..models.qwenimage21 import requirements as qwen_reqs

        encoder = qwen_reqs.resolve_text_encoder(root=Path(models_dir))
        settings["encoder"] = encoder.name if encoder else ""
    if arch == archs.IDEOGRAM46:
        from ..models.ideogram46 import requirements as ideogram_reqs

        # int8 and bf16 encoders give slightly different features, so the build keys the cache.
        encoder = ideogram_reqs.resolve_text_encoder(root=Path(models_dir))
        settings["encoder"] = encoder.name if encoder else ""
    say = on_status or (lambda _text: None)
    key = None
    if cache_dir:
        say("checking for a cached dataset")
        key = store.fingerprint(dataset_dir, arch, settings)
        hit = store.load(Path(cache_dir), key)
        if hit is not None:
            items, unconditional, shift = hit
            say(f"reusing {len(items)} cached items, nothing to encode")
            return items, unconditional, shift

    items, unconditional, shift = _encode(
        dataset_dir, models_dir, arch, device, dtype, resolution,
        base_mode=base_mode, flip=flip, dropout=dropout, clip_frames=clip_frames,
        clip_window=clip_window, training_mode=training_mode, bucketed=bucketed,
        on_status=on_status,
    )
    if cache_dir and key is not None:
        store.save(Path(cache_dir), key, items, unconditional, shift)
    return items, unconditional, shift


def _encode(
    dataset_dir: str,
    models_dir: str,
    arch: str,
    device: str,
    dtype: Any,
    resolution: int,
    *,
    base_mode: str = "raw",
    flip: bool = False,
    dropout: float = 0.0,
    clip_frames: int = 1,
    clip_window: str = "start",
    training_mode: str = archs.MODE_CLIP,
    bucketed: bool = False,
    on_status: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, float]:
    unreadable = ds.unreadable_images(Path(dataset_dir))
    if unreadable and on_status is not None:
        names = ", ".join(unreadable)
        on_status(f"skipped {len(unreadable)} file(s) that could not be opened: {names}")
    if arch == archs.MINIMAX_H3:
        from . import h3

        items, unconditional = h3.precache(
            dataset_dir, models_dir, device, dtype, resolution, flip, dropout > 0, clip_frames,
            clip_window=clip_window, on_status=on_status,
        )
        return items, unconditional, _VIDEO_SHIFTS[archs.MINIMAX_H3]

    if arch == archs.LTX25:
        from . import ltx25

        items, unconditional = ltx25.precache(
            dataset_dir, models_dir, device, dtype, resolution, flip, dropout > 0, clip_frames,
            clip_window=clip_window, mode=training_mode, on_status=on_status,
        )
        return items, unconditional, _VIDEO_SHIFTS[archs.LTX25]

    if arch == archs.QWEN21:
        from . import qwenimage21

        return qwenimage21.precache(
            dataset_dir, models_dir, device, dtype, resolution, flip, dropout > 0,
            mode=training_mode, on_status=on_status, bucketed=bucketed,
        )

    if arch == archs.IDEOGRAM46:
        from . import ideogram46

        return ideogram46.precache(
            dataset_dir, models_dir, device, dtype, resolution, flip, dropout > 0,
            mode=training_mode, on_status=on_status, bucketed=bucketed,
        )

    # Before the encoders, not after: this is the cheap check and they are the expensive load.
    ds.check_usable(dataset_dir, arch)
    encoders = models.load_encoders(models_dir, arch, device, dtype, base_mode)
    items = ds.precache(
        dataset_dir, encoders, arch, device, dtype, resolution, flip=flip, bucketed=bucketed
    )
    unconditional = ds.precache_empty(encoders, arch, device) if dropout > 0 else None
    shift = float(encoders.scheduler.config.get("shift", 1.0) or 1.0)
    models.free_encoders(encoders)
    return items, unconditional, shift
