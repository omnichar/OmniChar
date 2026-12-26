"""Qwen-Image 2.1 sampling, ported from diffusers' ``QwenImage21Pipeline`` onto Core parts."""

from __future__ import annotations

import contextlib
import hashlib
import math
from collections import OrderedDict
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image

from ...errors import ComponentError
from .. import loaders
from . import sizes
from .encoders import ARCH

#: The release's default: 40 Euler steps without guidance; the turbo build is sampled at 8.
DEFAULT_STEPS = 40
#: Qwen-Image-2.1-Turbo's saved schedule: its scheduler takes it unshifted, whatever the steps.
TURBO_SIGMAS = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568)
TURBO_STEPS = len(TURBO_SIGMAS)
_TURBO_SCHEDULER = {"use_dynamic_shifting": False, "shift_terminal": None}
SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
_IMAGE_SLOT = "<|vision_start|><|image_pad|><|vision_end|>"
#: Each vision-encoder image slot stands for 2x2 latent tokens of the transformer's sequence.
TOKENS_PER_SLOT = 4
PROMPT_CACHE = 8


@dataclass(frozen=True)
class Conditioning:
    """One prompt's encoder rows, and which of them are image slots, on the host."""

    embeds: torch.Tensor
    image_slots: torch.Tensor


def template(prompt: str, images: int) -> str:
    """The raw template the checkpoint expects; ``apply_chat_template`` tokenizes differently."""
    slots = " ".join(f"<image{i}>{_IMAGE_SLOT}" for i in range(1, images + 1))
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{slots}{prompt or ' '}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def drop_index(processor: Any) -> int:
    """How many leading system tokens the hidden states lose, from the tokenized system turn."""
    message = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
    tokens = processor.apply_chat_template(message, tokenize=True, return_dict=False)
    return len(tokens[0])


def on_white(image: Image.Image) -> Image.Image:
    """The vision tower saw transparency composited over white in training; the VAE keeps alpha."""
    if image.mode != "RGBA":
        return image.convert("RGB")
    white = Image.new("RGB", image.size, (255, 255, 255))
    white.paste(image, mask=image.getchannel("A"))
    return white


@torch.no_grad()
def encode(
    text_encoder: Any,
    processor: Any,
    prompt: str,
    images: Sequence[Image.Image],
    device: str,
) -> Conditioning:
    """The last decoder layer's rows before the final RMSNorm, as the transformer was trained on."""
    inputs: dict[str, Any] = {"text": [template(prompt, len(images))], "return_tensors": "pt"}
    if images:
        inputs["images"] = [on_white(image) for image in images]
    model_inputs = processor(**inputs).to(device)
    kwargs: dict[str, Any] = {
        "input_ids": model_inputs.input_ids,
        "attention_mask": model_inputs.attention_mask,
        "output_hidden_states": True,
    }
    if images:
        kwargs.update(
            pixel_values=model_inputs.pixel_values, image_grid_thw=model_inputs.image_grid_thw
        )
    if "mm_token_type_ids" in model_inputs:
        kwargs["mm_token_type_ids"] = model_inputs.mm_token_type_ids
    language = getattr(text_encoder, "language_model", text_encoder)
    # transformers 5 ties hidden_states[-1] to the normed output; returning the input undoes it.
    handle = language.norm.register_forward_hook(_pre_norm)
    try:
        hidden = text_encoder(**kwargs).hidden_states[-1]
    finally:
        handle.remove()
    start = drop_index(processor)
    pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    ids = model_inputs.input_ids[0]
    return Conditioning(
        embeds=hidden[0, start:].to("cpu"),
        image_slots=(ids[start:] == pad_id).to("cpu"),
    )


def _pre_norm(_module: Any, args: tuple[Any, ...], _output: Any) -> Any:
    return args[0]


def pixels(image: Image.Image, width: int, height: int, device: str, dtype: Any) -> torch.Tensor:
    """An RGBA image as the VAE reads it: (1, 4, 1, H, W) in [-1, 1]."""
    resized = image.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
    array = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
    tensor = torch.tensor(array).permute(2, 0, 1)[None, :, None]
    return tensor.to(device=device, dtype=dtype)


def latent_stats(vae: Any, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    channels = int(vae.config.z_dim)
    mean = torch.tensor(vae.config.latents_mean).view(1, channels, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, channels, 1, 1, 1)
    return mean.to(like.device, like.dtype), std.to(like.device, like.dtype)


@torch.no_grad()
def encode_latents(vae: Any, image: torch.Tensor) -> torch.Tensor:
    """The normalized argmax latent (1, 64, 1, h, w) of pixels from ``pixels``."""
    latent = vae.encode(image).latent_dist.mode()
    mean, std = latent_stats(vae, latent)
    return (latent - mean) / std


def pack(latent: torch.Tensor) -> torch.Tensor:
    """(1, C, 1, h, w) -> (1, h*w, C): 2.1 consumes latents unpatched."""
    batch, channels, _, height, width = latent.shape
    return latent.reshape(batch, channels, height * width).transpose(1, 2)


def calculate_shift(seq_len: int, config: Any) -> float:
    """The schedule mean from ``QwenImage21Pipeline``: linear in the target's token count."""
    base_len = float(config.get("base_image_seq_len", 256))
    max_len = float(config.get("max_image_seq_len", 4096))
    base_shift = float(config.get("base_shift", 0.5))
    max_shift = float(config.get("max_shift", 1.15))
    slope = (max_shift - base_shift) / (max_len - base_len)
    return seq_len * slope + base_shift - slope * base_len


def load_scheduler() -> Any:
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler,
    )

    root = loaders.ensure_assets(ARCH)
    cls: Any = FlowMatchEulerDiscreteScheduler
    return cls.from_config(cls.load_config(str(root), subfolder="scheduler"))


class QwenImage21Pipeline:
    def __init__(
        self,
        *,
        transformer: Any,
        text_encoder: Any,
        processor: Any,
        vae: Any,
        dtype: torch.dtype,
        vae_dtype: torch.dtype,
        device: str = "cuda",
        plan: Any = None,
        scheduler: Any = None,
    ) -> None:
        from ..ideogram46.memory import MemoryPlan

        self.transformer = transformer
        self.text_encoder = text_encoder
        self.processor = processor
        self.vae = vae
        self.dtype = dtype
        self.vae_dtype = vae_dtype
        self.device = device
        self.plan = plan or MemoryPlan()
        self.scheduler = scheduler or load_scheduler()
        self._prompts: OrderedDict[tuple[str, tuple[bytes, ...]], Conditioning] = OrderedDict()

    @contextlib.contextmanager
    def _visiting(self, module: Any, mode: str) -> Generator[None, None, None]:
        """A parked component on the card while it runs; resident and streamed ones stay put."""
        from ..ideogram46.memory import VISIT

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

    def encode_prompt(self, prompt: str, references: Sequence[Image.Image] = ()) -> Conditioning:
        """Prompt and references through Qwen3-VL, cached so a re-render never wakes the encoder."""
        snapped = [
            image.resize(size, Image.Resampling.LANCZOS) if image.size != size else image
            for image, size in zip(references, sizes.reference_sizes(references), strict=True)
        ]
        key = (prompt, tuple(hashlib.sha1(image.tobytes()).digest() for image in snapped))
        cached = self._prompts.get(key)
        if cached is not None:
            self._prompts.move_to_end(key)
            return cached
        with self._visiting(self.text_encoder, self.plan.text_encoder):
            result = encode(self.text_encoder, self.processor, prompt, snapped, self.device)
        self._prompts[key] = result
        while len(self._prompts) > PROMPT_CACHE:
            self._prompts.popitem(last=False)
        return result

    @torch.no_grad()
    def __call__(
        self,
        *,
        conditioning: Conditioning,
        negative: Conditioning | None = None,
        references: Sequence[Image.Image] = (),
        width: int,
        height: int,
        steps: int = DEFAULT_STEPS,
        cfg: float = 1.0,
        seed: int = 0,
        step_callback: Callable[[int, int], None] | None = None,
        turbo: bool = False,
    ) -> Image.Image:
        from .vendor.transformer_qwenimage21 import QwenImage21KVCache

        grid = sizes.GRID
        if width % grid or height % grid:
            raise ComponentError(f"Width and height must be multiples of {grid}.")
        scale = sizes.VAE_SCALE
        lat_h, lat_w = height // scale, width // scale
        ref_tokens, ref_shapes = self._reference_latents(references)
        channels = int(self.transformer.config.in_channels)
        # Drawn on the CPU, so a seed renders the same image on any card.
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(1, 1, channels, lat_h, lat_w, generator=generator)
        latents = pack(noise.transpose(1, 2)).to(self.device, self.dtype)
        img_shapes = [[*ref_shapes, (1, lat_h, lat_w)]]
        scheduler: Any = self.scheduler
        if turbo:
            cls: Any = scheduler.__class__
            scheduler = cls.from_config(scheduler.config, **_TURBO_SCHEDULER)
            sigmas, mu = np.array(TURBO_SIGMAS), None
        else:
            sigmas = np.linspace(1.0, 1.0 / steps, steps)
            mu = calculate_shift(lat_h * lat_w, scheduler.config)
        steps = len(sigmas)
        scheduler.set_timesteps(steps, device=self.device, sigmas=sigmas, mu=mu)
        scheduler.set_begin_index(0)
        timesteps = scheduler.timesteps
        guided = cfg > 1.0 and negative is not None
        blocks = len(self.transformer.transformer_blocks)
        causal = bool(self.transformer.config.causal_condition)
        branches = [(conditioning, QwenImage21KVCache(blocks) if causal else None)]
        if guided and negative is not None:
            branches.append((negative, QwenImage21KVCache(blocks) if causal else None))
        with self._visiting(self.transformer, self.plan.transformer):
            for i, t in enumerate(timesteps):
                model_input = latents if ref_tokens is None else torch.cat([ref_tokens, latents], 1)
                timestep = t.expand(1).to(self.dtype) / 1000
                preds: list[torch.Tensor] = []
                for cond, cache in branches:
                    mode = None if cache is None else ("extract" if i == 0 else "cached")
                    out = self.transformer(
                        hidden_states=model_input,
                        timestep=timestep,
                        encoder_hidden_states=cond.embeds[None].to(self.device, self.dtype),
                        img_shapes=img_shapes,
                        img_mask=target_slots(cond.image_slots, lat_h * lat_w).to(self.device),
                        kv_cache=cache,
                        kv_cache_mode=mode,
                        return_dict=False,
                    )[0]
                    preds.append(out[:, -latents.shape[1]:])
                pred = preds[0] if len(preds) == 1 else preds[1] + cfg * (preds[0] - preds[1])
                latents = scheduler.step(pred, t, latents, return_dict=False)[0]
                if step_callback is not None:
                    step_callback(i + 1, steps)
        return self._decode(latents, lat_h, lat_w)

    def _reference_latents(
        self, references: Sequence[Image.Image]
    ) -> tuple[torch.Tensor | None, list[tuple[int, int, int]]]:
        if not references:
            return None, []
        tokens: list[torch.Tensor] = []
        shapes: list[tuple[int, int, int]] = []
        with self._visiting(self.vae, self.plan.vae):
            for image, (w, h) in zip(references, sizes.reference_sizes(references), strict=True):
                z = encode_latents(self.vae, pixels(image, w, h, self.device, self.vae_dtype))
                tokens.append(pack(z).to(self.dtype))
                shapes.append((1, h // sizes.VAE_SCALE, w // sizes.VAE_SCALE))
        return torch.cat(tokens, dim=1), shapes

    def _decode(self, latents: torch.Tensor, lat_h: int, lat_w: int) -> Image.Image:
        z = latents.transpose(1, 2).reshape(1, -1, 1, lat_h, lat_w).to(self.vae_dtype)
        mean, std = latent_stats(self.vae, z)
        with self._visiting(self.vae, self.plan.vae):
            if lat_h * lat_w > sizes.WHOLE_DECODE_TOKENS and hasattr(self.vae, "enable_tiling"):
                self.vae.enable_tiling()
            decoded = self.vae.decode(z * std + mean, return_dict=False)[0][:, :, 0]
        rgba = ((decoded.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        image = Image.fromarray(rgba[0].permute(1, 2, 0).cpu().numpy(), mode="RGBA")
        alpha = image.getchannel("A")
        return image.convert("RGB") if alpha.getextrema()[0] == 255 else image


def target_slots(image_slots: torch.Tensor, target_tokens: int) -> torch.Tensor:
    """The encoder's slot mask with the target image's slots appended, batch of one."""
    extra = torch.ones(
        math.ceil(target_tokens / TOKENS_PER_SLOT), dtype=torch.bool, device=image_slots.device
    )
    return torch.cat([image_slots.bool(), extra])[None]
