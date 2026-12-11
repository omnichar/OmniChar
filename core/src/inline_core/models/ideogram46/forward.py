"""The DiT forward with its step-invariant conditioning projected once, on its own rows only."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .vendor.constants import (
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
)


@dataclass
class Conditioning:
    """Everything the vendored forward rebuilds every step, built once per image."""

    base: torch.Tensor
    image_start: int
    image_flags: torch.Tensor
    reference_flags: torch.Tensor
    segment_ids: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    dtype: torch.dtype


def compute_dtype(model: Any) -> torch.dtype:
    """The dtype the vendored forward casts every input to on entry."""
    projection = model.input_proj
    return getattr(projection, "compute_dtype", None) or projection.weight.dtype


def prepare(
    model: Any,
    *,
    features: Sequence[torch.Tensor],
    ref_latents: torch.Tensor,
    position_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    indicator: torch.Tensor,
    image_start: int,
) -> Conditioning:
    """Text and reference rows projected into ``(B, L, emb)``; other rows zero, as when masked."""
    dtype = compute_dtype(model)
    indicator = indicator.to(torch.long)
    batch, length = indicator.shape
    text = indicator == LLM_TOKEN_INDICATOR
    reference = indicator == INPUT_IMAGE_LATENT_INDICATOR
    base = torch.zeros(batch, length, model.config.emb_dim, dtype=dtype, device=indicator.device)
    rows = torch.cat([f.to(indicator.device, dtype) for f in features], dim=0)
    if int(rows.shape[0]) != int(text.sum()):
        raise ValueError(f"{rows.shape[0]} text feature rows for {int(text.sum())} text positions.")
    # RMSNorm is per row and the forward masks the rest to zero, so the text rows alone suffice.
    base[text] = model.llm_cond_proj(model.llm_cond_norm(rows))
    if bool(reference.any()):
        base[reference] = model.ref_latent_proj(ref_latents[reference].to(dtype))
    cos, sin = model.rotary_emb(position_ids)
    return Conditioning(
        base=base,
        image_start=image_start,
        image_flags=(indicator == OUTPUT_IMAGE_INDICATOR).to(torch.long),
        reference_flags=reference.to(torch.long),
        segment_ids=segment_ids,
        cos=cos.to(dtype),
        sin=sin.to(dtype),
        dtype=dtype,
    )


def velocity(model: Any, cond: Conditioning, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """``(B, image tokens, in_channels)`` in fp32, the vendored forward's image rows exactly."""
    h = cond.base.clone()
    h[:, cond.image_start :] = model.input_proj(z.to(cond.dtype))
    # The same two additions, in the same order, as the vendored forward.
    h = h + model.embed_image_indicator(cond.image_flags)
    h = h + model.reference_latent_indicator(cond.reference_flags)
    t = t.to(cond.dtype)
    t_cond = model.t_embedding(t)
    if t.dim() == 1:
        t_cond = t_cond.unsqueeze(1)
    adaln = F.silu(model.adaln_proj(t_cond))
    for layer in model.layers:
        h = layer(h, segment_ids=cond.segment_ids, cos=cond.cos, sin=cond.sin, adaln_input=adaln)
    # The final layer is per row, so only the image rows are worth computing.
    out: torch.Tensor = model.final_layer(h[:, cond.image_start :], c=adaln)
    return out.to(torch.float32)
