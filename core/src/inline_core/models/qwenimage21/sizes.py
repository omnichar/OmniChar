"""Qwen-Image 2.1's size rules from the release pipeline, torch-free so the UI can show them."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ...errors import ComponentError

VAE_SCALE = 16
#: Each encoder image slot covers 2x2 latent tokens, so every side lands on 32 px.
GRID = 32
#: The pipeline's ``output_resolution``: references, and an edit's output, are sized to this area.
REFERENCE_SIDE = 1024
MAX_REFERENCES = 10
MIN_SIDE = 256
MAX_SIDE = 4096
#: The card lists 2752x1536 as its widest preset; 3:1 leaves room past it.
MAX_ASPECT = 3.0
#: Above about 1.5 MP the VAE decoder's activations, not its weights, run out of room.
WHOLE_DECODE_TOKENS = 96 * 96


def check_size(name: str, width: int, height: int) -> None:
    if (
        min(width, height) < MIN_SIDE
        or max(width, height) > MAX_SIDE
        or max(width, height) > MAX_ASPECT * min(width, height)
    ):
        raise ComponentError(
            f"{name} is {width}x{height}, outside what Qwen-Image 2.1 supports: each side "
            f"{MIN_SIDE} to {MAX_SIDE} px and an aspect ratio of at most {MAX_ASPECT:g}:1."
        )


def snap_output(width: int, height: int) -> tuple[int, int]:
    """A requested size onto the 32 px grid, rounded down and never below the smallest side."""
    return (
        max(MIN_SIDE, int(width) // GRID * GRID),
        max(MIN_SIDE, int(height) // GRID * GRID),
    )


def at_area(size: tuple[int, int], side: int | None = None) -> tuple[int, int]:
    """``calculate_dimensions``: the image's aspect at ``side`` squared pixels, on the grid."""
    width, height = size
    side = side or REFERENCE_SIDE
    ratio = width / height
    new_width = math.sqrt(side * side * ratio)
    return (
        max(GRID, round(new_width / GRID) * GRID),
        max(GRID, round(new_width / ratio / GRID) * GRID),
    )


def reference_sizes(images: Sequence[Any]) -> list[tuple[int, int]]:
    """Every reference at the pipeline's 1 MP, after refusing more than the model takes."""
    if len(images) > MAX_REFERENCES:
        raise ComponentError(
            f"{len(images)} reference images are wired; Qwen-Image 2.1 takes at most "
            f"{MAX_REFERENCES}."
        )
    return [at_area(image.size) for image in images]


@dataclass(frozen=True)
class Plan:
    width: int
    height: int


def plan_size(params: dict[str, Any], references: Sequence[Any]) -> Plan:
    """An edit follows the last reference's aspect at 1 MP, as the release pipeline does."""
    if references and bool(params.get("match_reference", True)):
        width, height = at_area(references[-1].size)
        return Plan(*snap_output(width, height))
    return Plan(*snap_output(int(params["width"]), int(params["height"])))
