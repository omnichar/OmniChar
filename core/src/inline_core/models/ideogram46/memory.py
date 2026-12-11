"""Which Ideogram 4.6 components share the card, decided from its budget before anything loads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Kept on the card for the whole run.
RESIDENT = "resident"
#: Parked in host RAM and moved onto the card whole while it runs.
VISIT = "visit"
#: Parked in host RAM; its blocks move onto the card one at a time.
STREAM = "stream"

#: Room for the CUDA context and fragmentation, matching the device policy's reserve.
HEADROOM_BYTES = int(2.5 * 1024**3)
#: Provisional until measured: one block's activations per token under the compact forward.
ACTIVATION_BYTES_PER_TOKEN = 160 * 1024
#: The plan is sized at 1 MP so it, and the pipeline cache key it feeds, is stable across sizes.
PLAN_TOKENS = 64 * 64 + 512
#: The encoder's own activations over a long prompt, small beside its weights.
ENCODER_ACTIVATION_BYTES = 1024**3


@dataclass(frozen=True)
class MemoryPlan:
    transformer: str = RESIDENT
    text_encoder: str = RESIDENT
    vae: str = RESIDENT

    @property
    def name(self) -> str:
        if self.transformer == STREAM:
            return "streamed"
        return "resident" if self.text_encoder == RESIDENT else "staged"

    @property
    def device_for_load(self) -> dict[str, bool]:
        """Whether each component is built straight onto the card."""
        return {
            "transformer": self.transformer == RESIDENT,
            "text_encoder": self.text_encoder == RESIDENT,
            "vae": self.vae == RESIDENT,
        }


def plan_memory(
    budget_bytes: int | None,
    *,
    diffusion_bytes: int,
    text_encoder_bytes: int,
    vae_bytes: int,
    offload: bool = False,
) -> MemoryPlan:
    """The lightest-moving plan that fits; ``offload`` is the policy asking for nothing resident."""
    if not budget_bytes:
        return MemoryPlan()
    room = budget_bytes - HEADROOM_BYTES
    activations = PLAN_TOKENS * ACTIVATION_BYTES_PER_TOKEN
    whole = diffusion_bytes + text_encoder_bytes + vae_bytes + activations
    if not offload and whole <= room:
        return MemoryPlan()
    denoise = diffusion_bytes + vae_bytes + activations
    transformer = RESIDENT if not offload and denoise <= room else STREAM
    vae = RESIDENT if transformer == RESIDENT else VISIT
    # A visiting encoder shares the card with whatever stays resident; measured 16.75 GiB at 16 GB.
    parked = (diffusion_bytes if transformer == RESIDENT else 0) + (
        vae_bytes if vae == RESIDENT else 0
    )
    fits = parked + text_encoder_bytes + ENCODER_ACTIVATION_BYTES <= room
    encoder = VISIT if fits else STREAM
    if offload and transformer == STREAM and diffusion_bytes + activations <= room:
        transformer = VISIT
    return MemoryPlan(transformer=transformer, text_encoder=encoder, vae=vae)


def stream(model: Any, device: str) -> None:
    """Everything but the block stack on the card, the blocks streamed from host RAM one by one."""
    from ..offload import stream_blocks

    for name, child in model.named_children():
        if name != "layers":
            child.to(device)
    stream_blocks(model.layers, device)
