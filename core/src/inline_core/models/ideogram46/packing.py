"""Ideogram 4.6's packed sequence, ported from the reference pipeline for inference and training."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ...errors import ComponentError
from .sizes import LIMITS, Limits
from .vendor.constants import (
    IMAGE_POSITION_OFFSET,
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    QWEN3_VL_ACTIVATION_LAYERS,
    SEQUENCE_PADDING_INDICATOR,
)
from .vendor.latent_norm import get_latent_norm

AE_CHANNELS = 32
#: Width of one reference token: a 4x4 patch of the 32-channel latent.
REF_CHANNELS = AE_CHANNELS * LIMITS.reference_patch_size**2
Grid = tuple[int, int]


def tokenize(
    tokenizer: Any, prompt: str, *, add_generation_prompt: bool, limits: Limits = LIMITS
) -> torch.Tensor:
    """The chat-formatted ids the model was trained on; an edit has no assistant turn opened."""
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    if add_generation_prompt:
        text += "<|im_start|>assistant\n"
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    ids: torch.Tensor = encoded["input_ids"][0]
    if int(ids.shape[0]) > limits.max_text_tokens:
        raise ComponentError(
            f"The prompt is {int(ids.shape[0])} tokens; Ideogram 4.6 reads at most "
            f"{limits.max_text_tokens}. Shorten it."
        )
    return ids


def _grid_positions(grid_h: int, grid_w: int) -> torch.Tensor:
    h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
    w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
    return torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1)


def reference_positions(grids: Sequence[Grid], start: int) -> torch.Tensor:
    """(t, h, w) for reference tokens: Qwen-VL mRoPE over ``[vision_start, image]`` each."""
    blocks: list[torch.Tensor] = []
    next_start = 0
    for grid_h, grid_w in grids:
        offset = next_start + 1
        blocks.append(_grid_positions(grid_h, grid_w) + offset)
        next_start = offset + max(grid_h, grid_w)
    positions = torch.cat(blocks, dim=0)
    return positions - int(positions.min()) + start


@dataclass
class Packed:
    token_ids: torch.Tensor
    text_position_ids: torch.Tensor
    position_ids: torch.Tensor
    segment_ids: torch.Tensor
    indicator: torch.Tensor
    ref_latents: torch.Tensor
    cond_len: int
    grid_h: int
    grid_w: int

    @property
    def num_image_tokens(self) -> int:
        return self.grid_h * self.grid_w

    def model_inputs(self) -> dict[str, torch.Tensor]:
        return {
            "ref_latents": self.ref_latents,
            "position_ids": self.position_ids,
            "segment_ids": self.segment_ids,
            "indicator": self.indicator,
        }


def pack(
    token_ids: Sequence[torch.Tensor],
    references: Sequence[tuple[torch.Tensor | None, Sequence[Grid]]],
    grid_h: int,
    grid_w: int,
    ref_dim: int,
    device: Any,
) -> Packed:
    """``[pad][text][reference latents][image tokens]`` per sample, left-padded to one length."""
    batch = len(token_ids)
    ref_counts = [0 if z is None else int(z.shape[0]) for z, _ in references]
    cond_len = max(int(ids.shape[0]) + n for ids, n in zip(token_ids, ref_counts, strict=True))
    total = cond_len + grid_h * grid_w
    image_pos = _grid_positions(grid_h, grid_w) + IMAGE_POSITION_OFFSET

    ids_out = torch.zeros(batch, total, dtype=torch.long)
    text_pos = torch.zeros(batch, total, 3, dtype=torch.long)
    positions = torch.zeros(batch, total, 3, dtype=torch.long)
    segments = torch.full((batch, total), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)
    indicator = torch.full((batch, total), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)
    ref_latents = torch.zeros(batch, total, ref_dim, dtype=torch.float32, device=device)

    for b, (ids, (ref_z, grids)) in enumerate(zip(token_ids, references, strict=True)):
        num_text = int(ids.shape[0])
        text_start = cond_len - num_text - ref_counts[b]
        ref_start = text_start + num_text
        ids_out[b, text_start:ref_start] = ids
        arange = torch.arange(num_text)
        text_pos[b, text_start:ref_start] = torch.stack([arange, arange, arange], dim=1)
        positions[b, text_start:ref_start] = text_pos[b, text_start:ref_start]
        positions[b, cond_len:] = image_pos
        indicator[b, text_start:ref_start] = LLM_TOKEN_INDICATOR
        indicator[b, cond_len:] = OUTPUT_IMAGE_INDICATOR
        if ref_z is not None and ref_counts[b]:
            positions[b, ref_start:cond_len] = reference_positions(grids, start=num_text)
            indicator[b, ref_start:cond_len] = INPUT_IMAGE_LATENT_INDICATOR
            ref_latents[b, ref_start:cond_len] = ref_z.to(device, torch.float32)
        segments[b, text_start:] = 1

    return Packed(
        token_ids=ids_out.to(device),
        text_position_ids=text_pos.to(device),
        position_ids=positions.to(device),
        segment_ids=segments.to(device),
        indicator=indicator.to(device),
        ref_latents=ref_latents,
        cond_len=cond_len,
        grid_h=grid_h,
        grid_w=grid_w,
    )


def text_features(text_encoder: Any, packed: Packed) -> torch.Tensor:
    """Qwen3-VL's tapped hidden states, concatenated, zero outside text: (B, L, 4096 * 13) fp32."""
    from transformers import masking_utils

    create_causal_mask: Any = masking_utils.create_causal_mask  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    language_model: Any = getattr(text_encoder, "language_model", text_encoder)
    attention_mask = (packed.indicator == LLM_TOKEN_INDICATOR).to(torch.long)
    pos_2d = packed.text_position_ids[..., 0].contiguous()
    embeds: torch.Tensor = language_model.embed_tokens(packed.token_ids)
    position_ids_4d = pos_2d[None, ...].expand(4, pos_2d.shape[0], -1)
    causal_mask: Any = create_causal_mask(
        config=language_model.config,
        inputs_embeds=embeds,
        attention_mask=attention_mask,
        past_key_values=None,
        position_ids=position_ids_4d[0],
    )
    rotary = language_model.rotary_emb(embeds, position_ids_4d[1:])
    taps = set(QWEN3_VL_ACTIVATION_LAYERS)
    captured: dict[int, torch.Tensor] = {}
    hidden = embeds
    last = max(taps)
    for index, layer in enumerate(language_model.layers):
        if index > last:
            break  # Deeper layers feed nothing the transformer reads.
        hidden = layer(
            hidden,
            attention_mask=causal_mask,
            position_ids=position_ids_4d[0],
            past_key_values=None,
            position_embeddings=rotary,
        )
        if index in taps:
            captured[index] = hidden
    stacked = torch.stack([captured[i] for i in QWEN3_VL_ACTIVATION_LAYERS], dim=0)
    batch, seq_len = packed.token_ids.shape
    stacked = stacked.permute(1, 2, 3, 0).reshape(batch, seq_len, -1)
    return (stacked * attention_mask.to(stacked.dtype).unsqueeze(-1)).to(torch.float32)


class LatentCodec:
    """The latent normalisation and the two patchings: 2x2 for image tokens, 4x4 for references."""

    def __init__(self, device: Any, limits: Limits = LIMITS) -> None:
        shift, scale = get_latent_norm()
        self.shift = shift.to(device)
        self.scale = scale.to(device)
        self.limits = limits

    def _tiled(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.limits.patch_size
        tiles = (1, z.shape[-2] // p, z.shape[-1] // p)
        shift = self.shift.view(p, p, AE_CHANNELS).permute(2, 0, 1).repeat(tiles)
        scale = self.scale.view(p, p, AE_CHANNELS).permute(2, 0, 1).repeat(tiles)
        return shift, scale

    def normalise(self, z: torch.Tensor) -> torch.Tensor:
        shift, scale = self._tiled(z)
        return (z.float() - shift) / scale

    def _patch(self, z: torch.Tensor, size: int) -> tuple[torch.Tensor, Grid]:
        batch, channels, height, width = z.shape
        gh, gw = height // size, width // size
        out = z.view(batch, channels, gh, size, gw, size).permute(0, 2, 4, 3, 5, 1)
        return out.reshape(batch, gh * gw, size * size * channels), (gh, gw)

    def image_tokens(self, z: torch.Tensor) -> tuple[torch.Tensor, Grid]:
        """Raw VAE latents (B, 32, H, W) to normalised output tokens (B, N, 128)."""
        return self._patch(self.normalise(z), self.limits.patch_size)

    def reference_tokens(self, z: torch.Tensor) -> tuple[torch.Tensor, Grid]:
        """One reference's raw latent (1, 32, H, W) to its tokens (N, 512) and grid."""
        tokens, grid = self._patch(self.normalise(z), self.limits.reference_patch_size)
        return tokens[0], grid

    def unpatch(self, tokens: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        """Output tokens back to raw VAE latents, the inverse of ``image_tokens``."""
        p = self.limits.patch_size
        batch = tokens.shape[0]
        z = tokens * self.scale + self.shift
        z = z.view(batch, grid_h, grid_w, p, p, AE_CHANNELS).permute(0, 5, 1, 3, 2, 4)
        return z.reshape(batch, AE_CHANNELS, grid_h * p, grid_w * p)


def encode_pixels(vae: Any, pixels: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """[-1, 1] pixels (B, 3, H, W) to the encoder's mean latent (B, 32, H/8, W/8) in fp32."""
    moments: torch.Tensor = vae.encoder(pixels.to(dtype))
    return moments[:, :AE_CHANNELS].to(torch.float32)


def to_pixels(image: Any, device: Any) -> torch.Tensor:
    """A PIL image as a (1, 3, H, W) tensor in [-1, 1]."""
    data = torch.frombuffer(bytearray(image.convert("RGB").tobytes()), dtype=torch.uint8)
    pixels = data.view(image.size[1], image.size[0], 3).permute(2, 0, 1)[None]
    return pixels.to(device=device, dtype=torch.float32) / 127.5 - 1.0
