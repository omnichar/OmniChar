"""Ideogram 4.6's size rules from the reference pipeline, torch-free so the UI can show them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ...errors import ComponentError


@dataclass(frozen=True)
class Limits:
    patch_size: int = 2
    reference_patch_size: int = 4
    ae_scale_factor: int = 8
    max_text_tokens: int = 2048
    max_reference_tokens: int = 20480
    max_reference_pixels: int = 4096 * 4096
    min_side: int = 256
    max_side: int = 8192
    max_pixels: int = 4096 * 4096
    max_aspect: float = 6.0

    @property
    def output_grid(self) -> int:
        return self.patch_size * self.ae_scale_factor

    @property
    def reference_grid(self) -> int:
        return self.reference_patch_size * self.ae_scale_factor


LIMITS = Limits()


def check_size(name: str, width: int, height: int, limits: Limits = LIMITS) -> None:
    if (
        min(width, height) < limits.min_side
        or max(width, height) > limits.max_side
        or width * height > limits.max_pixels
        or max(width, height) > limits.max_aspect * min(width, height)
    ):
        raise ComponentError(
            f"{name} is {width}x{height}, outside what Ideogram 4.6 supports: each side "
            f"{limits.min_side} to {limits.max_side} px, at most {limits.max_pixels:,} pixels and "
            f"an aspect ratio of at most {limits.max_aspect:g}:1."
        )


def snap_output(width: int, height: int, limits: Limits = LIMITS) -> tuple[int, int]:
    """A requested size onto the 16 px grid, rounded down and never below the smallest side."""
    grid = limits.output_grid
    return (
        max(limits.min_side, int(width) // grid * grid),
        max(limits.min_side, int(height) // grid * grid),
    )


def snap_reference(size: tuple[int, int], limits: Limits = LIMITS) -> tuple[int, int]:
    """A reference's size on the 32 px token grid, downscaled first if it is over the pixel cap."""
    grid = limits.reference_grid
    width, height = size
    scale = min(1.0, (limits.max_reference_pixels / float(width * height)) ** 0.5)
    return (
        max(grid, int(width * scale) // grid * grid),
        max(grid, int(height * scale) // grid * grid),
    )


def reference_tokens(sizes: Sequence[tuple[int, int]], limits: Limits = LIMITS) -> int:
    grid = limits.reference_grid
    return sum((w // grid) * (h // grid) for w, h in sizes)


def check_references(
    sizes: Sequence[tuple[int, int]], limits: Limits = LIMITS
) -> list[tuple[int, int]]:
    """Every reference's snapped size, after refusing one the model cannot take."""
    snapped = [snap_reference(size, limits) for size in sizes]
    for index, ((w, h), original) in enumerate(zip(snapped, sizes, strict=True), start=1):
        check_size(f"Reference image {index} ({original[0]}x{original[1]})", w, h, limits)
    tokens = reference_tokens(snapped, limits)
    if tokens > limits.max_reference_tokens:
        raise ComponentError(
            f"{len(sizes)} reference images need {tokens:,} tokens; Ideogram 4.6 takes at most "
            f"{limits.max_reference_tokens:,}. Use fewer or smaller references."
        )
    return snapped


@dataclass(frozen=True)
class Plan:
    """The size an image samples at, and what an edit is resized and restored to."""

    width: int
    height: int
    output_size: tuple[int, int] | None
    snapback_to: Any


def plan_size(params: dict[str, Any], wired_images: list[Any]) -> Plan:
    if wired_images and bool(params.get("match_reference", True)):
        first = wired_images[0]
        width, height = snap_reference(first.size)
        keep = first if bool(params.get("snapback", True)) else None
        return Plan(width, height, first.size, keep)
    width, height = snap_output(int(params["width"]), int(params["height"]))
    return Plan(width, height, None, None)
