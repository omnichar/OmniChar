"""Ideogram 4.6 sampling, ported from the reference pipeline onto Core-loaded components."""

from __future__ import annotations

import contextlib
import logging
from collections import OrderedDict
from collections.abc import Callable, Generator, Sequence
from typing import Any

import torch
from PIL import Image

from ...errors import ComponentError
from . import decode, forward, packing, sizes
from .memory import VISIT, MemoryPlan
from .snapback import diff_snapback
from .vendor.caption_verifier import CaptionVerifier
from .vendor.scheduler import get_schedule_for_resolution, make_step_intervals

logger = logging.getLogger("inline_core.ideogram46")

#: The released sampler, ``PRESETS_4_6["V4_6_TURBO_12"]``.
DEFAULT_STEPS = 12
DEFAULT_MU = 1.25
DEFAULT_STD = 2.25
DEFAULT_ALPHA = 0.25
#: Prompts whose features are kept, so a re-render never wakes a parked encoder.
PROMPT_CACHE = 8


def check_caption(prompt: str, *, strict: bool) -> None:
    """A JSON caption through the reference verifier; prose is accepted and never checked."""
    if not prompt.lstrip().startswith("{"):
        return
    issues: list[str] = list(CaptionVerifier().verify_raw(prompt))
    if not issues:
        return
    message = "The JSON caption does not match Ideogram's schema:\n" + "\n".join(issues[:8])
    if strict:
        raise ComponentError(message)
    logger.warning(message)


class Ideogram46Pipeline:
    def __init__(
        self,
        *,
        transformer: Any,
        text_encoder: Any,
        tokenizer: Any,
        vae: Any,
        dtype: torch.dtype,
        vae_dtype: torch.dtype,
        device: str = "cuda",
        plan: MemoryPlan | None = None,
    ) -> None:
        self.transformer = transformer
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.vae = vae
        self.dtype = dtype
        self.vae_dtype = vae_dtype
        self.device = device
        self.plan = plan or MemoryPlan()
        self.codec = packing.LatentCodec(device)
        self._prompts: OrderedDict[tuple[str, bool], torch.Tensor] = OrderedDict()

    @contextlib.contextmanager
    def _visiting(self, module: Any, mode: str) -> Generator[None, None, None]:
        """A parked component on the card while it runs; resident and streamed ones stay put."""
        if mode != VISIT or self.device == "cpu":
            yield
            return
        module.to(self.device)
        try:
            yield
        finally:
            module.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @property
    def _ref_dim(self) -> int:
        return int(self.transformer.config.ref_in_channels)

    @torch.no_grad()
    def encode_prompt(self, prompt: str, *, edit: bool) -> torch.Tensor:
        """The prompt's text features (text_len, 4096 * 13), kept on the host in compute dtype."""
        key = (prompt, edit)
        cached = self._prompts.get(key)
        if cached is not None:
            self._prompts.move_to_end(key)
            return cached
        ids = packing.tokenize(self.tokenizer, prompt, add_generation_prompt=not edit)
        packed = packing.pack([ids], [(None, ())], 0, 0, self._ref_dim, self.device)
        with self._visiting(self.text_encoder, self.plan.text_encoder):
            features = packing.text_features(self.text_encoder, packed)[0]
        # The forward casts to its compute dtype on entry, so storing in it loses nothing.
        stored = features.to("cpu", forward.compute_dtype(self.transformer))
        self._prompts[key] = stored
        while len(self._prompts) > PROMPT_CACHE:
            self._prompts.popitem(last=False)
        return stored

    @torch.no_grad()
    def encode_references(
        self, images: Sequence[Image.Image]
    ) -> tuple[torch.Tensor | None, list[packing.Grid]]:
        if not images:
            return None, []
        snapped = sizes.check_references([image.size for image in images])
        tokens: list[torch.Tensor] = []
        grids: list[packing.Grid] = []
        with self._visiting(self.vae, self.plan.vae):
            for image, size in zip(images, snapped, strict=True):
                if image.size != size:
                    image = image.resize(size, Image.Resampling.BICUBIC)
                pixels = packing.to_pixels(image, self.device)
                z = packing.encode_pixels(self.vae, pixels, self.vae_dtype)
                token, grid = self.codec.reference_tokens(z)
                tokens.append(token)
                grids.append(grid)
        return torch.cat(tokens, dim=0), grids

    @torch.no_grad()
    def __call__(
        self,
        *,
        features: torch.Tensor,
        references: Sequence[Image.Image] = (),
        width: int,
        height: int,
        steps: int = DEFAULT_STEPS,
        mu: float = DEFAULT_MU,
        std: float = DEFAULT_STD,
        alpha: float = DEFAULT_ALPHA,
        seed: int = 0,
        output_size: tuple[int, int] | None = None,
        snapback_to: Image.Image | None = None,
        step_callback: Callable[[int, int], None] | None = None,
    ) -> Image.Image:
        """One image; ``output_size`` resizes an edit back onto its reference before snapback."""
        sizes.check_size("The output image", width, height)
        grid = sizes.LIMITS.output_grid
        if width % grid or height % grid:
            raise ComponentError(f"Width and height must be multiples of {grid}.")
        ref_tokens, ref_grids = self.encode_references(references)
        text_len = int(features.shape[0])
        packed = packing.pack(
            [torch.zeros(text_len, dtype=torch.long)],
            [(ref_tokens, ref_grids)],
            height // grid,
            width // grid,
            self._ref_dim,
            self.device,
        )
        latent_dim = int(self.transformer.config.in_channels)
        schedule = get_schedule_for_resolution((height, width), known_mean=mu, std=std, alpha=alpha)
        intervals = make_step_intervals(steps).to(self.device)
        # Drawn on the CPU, so a seed renders the same image on any card.
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        z = torch.randn(1, packed.num_image_tokens, latent_dim, generator=generator)
        z = z.to(self.device)
        with self._visiting(self.transformer, self.plan.transformer):
            cond = forward.prepare(
                self.transformer,
                features=[features],
                ref_latents=packed.ref_latents,
                position_ids=packed.position_ids,
                segment_ids=packed.segment_ids,
                indicator=packed.indicator,
                image_start=packed.cond_len,
            )
            for i in range(steps - 1, -1, -1):
                t_val = float(schedule(intervals[i + 1].unsqueeze(0)).item())
                s_val = float(schedule(intervals[i].unsqueeze(0)).item())
                t = torch.full((1,), t_val, dtype=torch.float32, device=self.device)
                z = z + forward.velocity(self.transformer, cond, z, t) * (s_val - t_val)
                if step_callback is not None:
                    step_callback(steps - i, steps)
            del cond

        image = self._decode(z, packed.grid_h, packed.grid_w)
        if output_size is not None and output_size != image.size:
            image = image.resize(output_size, Image.Resampling.BICUBIC)
        if snapback_to is not None and image.size == snapback_to.size:
            image = diff_snapback(image, snapback_to)
        return image

    def _decode(self, z: torch.Tensor, grid_h: int, grid_w: int) -> Image.Image:
        latents = self.codec.unpatch(z, grid_h, grid_w).to(self.vae_dtype)
        with self._visiting(self.vae, self.plan.vae):
            decoded = decode.decode(self.vae.decoder, latents)
        pixels = ((decoded.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        return Image.fromarray(pixels[0].permute(1, 2, 0).cpu().numpy())
