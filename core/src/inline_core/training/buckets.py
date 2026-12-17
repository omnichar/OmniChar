"""Aspect-ratio buckets: train each image near its own shape instead of a center-cropped square."""

from __future__ import annotations

import math
from typing import Any

#: 64 px clears every image arch's grid: 16 for 2x2-packed latents, 32 for Ideogram's references.
MULTIPLE = 64
#: Past 2:1 a bucket at the same area gets too narrow for the model to read a subject in it.
MAX_RATIO = 2.0


def bucket_for(width: int, height: int, resolution: int) -> tuple[int, int]:
    """The ``(width, height)`` to train at: nearest the image's aspect, within ``resolution``**2."""
    target = math.log(width / max(1, height))
    area = resolution * resolution
    best: tuple[float, int, int, int] | None = None
    for bucket_w in range(MULTIPLE, int(math.sqrt(area * MAX_RATIO)) + MULTIPLE, MULTIPLE):
        # The tallest height at this width that still holds no more tokens than the square.
        bucket_h = area // bucket_w // MULTIPLE * MULTIPLE
        if bucket_h < MULTIPLE or max(bucket_w, bucket_h) > MAX_RATIO * min(bucket_w, bucket_h):
            continue
        # Closest aspect first, then the larger area, so a square image keeps its full square.
        error = abs(math.log(bucket_w / bucket_h) - target)
        rank = (error, -bucket_w * bucket_h, bucket_w, bucket_h)
        if best is None or rank < best:
            best = rank
    if best is None:
        side = max(MULTIPLE, resolution // MULTIPLE * MULTIPLE)
        return side, side
    return best[2], best[3]


def fit(image: Any, size: tuple[int, int], flip: bool = False) -> Any:
    """Scale to cover ``size``, then center-crop, so only the longer side's overflow is lost."""
    from PIL import Image

    img = image.convert("RGB")
    target_w, target_h = size
    scale = max(target_w / img.width, target_h / img.height)
    resized = img.resize(
        (max(target_w, round(img.width * scale)), max(target_h, round(img.height * scale))),
        Image.Resampling.LANCZOS,
    )
    left = (resized.width - target_w) // 2
    top = (resized.height - target_h) // 2
    out = resized.crop((left, top, left + target_w, top + target_h))
    return out.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else out
