"""The FLUX.2 VAE decode in overlapping tiles, as diffusers blends them, for large outputs."""

from __future__ import annotations

from typing import Any

import torch

#: Largest latent decoded whole (1536 px square); above it decoder activations, not weights, OOM.
WHOLE_LIMIT = 192 * 192
TILE = 96
OVERLAP = 16


def decode(decoder: Any, latents: torch.Tensor) -> torch.Tensor:
    """``decoder(latents)``, in tiles once the latent is larger than ``WHOLE_LIMIT``."""
    height, width = int(latents.shape[-2]), int(latents.shape[-1])
    if height * width <= WHOLE_LIMIT:
        return decoder(latents)
    stride = TILE - OVERLAP
    rows: list[list[torch.Tensor]] = [
        [decoder(latents[..., i : i + TILE, j : j + TILE]) for j in range(0, width, stride)]
        for i in range(0, height, stride)
    ]
    scale = int(rows[0][0].shape[-1]) // min(TILE, width)
    blend, keep = OVERLAP * scale, stride * scale
    out: list[torch.Tensor] = []
    for i, row in enumerate(rows):
        kept: list[torch.Tensor] = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = _blend_vertical(rows[i - 1][j], tile, blend)
            if j > 0:
                tile = _blend_horizontal(row[j - 1], tile, blend)
            kept.append(tile[..., :keep, :keep])
        out.append(torch.cat(kept, dim=-1))
    return torch.cat(out, dim=-2)[..., : height * scale, : width * scale]


def _blend_vertical(above: torch.Tensor, tile: torch.Tensor, extent: int) -> torch.Tensor:
    extent = min(int(above.shape[-2]), int(tile.shape[-2]), extent)
    for y in range(extent):
        weight = y / extent
        tile[..., y, :] = above[..., -extent + y, :] * (1 - weight) + tile[..., y, :] * weight
    return tile


def _blend_horizontal(left: torch.Tensor, tile: torch.Tensor, extent: int) -> torch.Tensor:
    extent = min(int(left.shape[-1]), int(tile.shape[-1]), extent)
    for x in range(extent):
        weight = x / extent
        tile[..., x] = left[..., -extent + x] * (1 - weight) + tile[..., x] * weight
    return tile
