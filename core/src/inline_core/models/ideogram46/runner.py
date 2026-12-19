"""Ideogram 4.6 runner: prompt, optional references and characters -> one rendered take."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import torch

from ...device.policy import DevicePolicy, ModelFootprint, Profile, Quantization
from ...errors import CancelledError, ComponentError
from ...graph.descriptor import NodeDescriptor, ParamField, Port, Widget
from ...graph.loader_runners import LoraRef
from ...graph.runners import NodeResult, NodeRunner
from ...graph.schema import Node, PortKind
from ...media import MediaKind
from ...runtime.context import ExecutionContext
from ...runtime.progress import Phase
from ...runtime.store import TakeStore
from .. import loaders, lora_live
from .. import pipeline_runtime as rt
from ..comfy_int8 import is_int8_file, quantization_for
from . import load, lora_keys, memory, sizes
from . import pipeline as ip
from . import requirements as reqs
from .character import apply_character

logger = logging.getLogger("inline_core.ideogram46")

NODE_TYPE = "ideogram/ideogram-4.6"
_LABEL = "Ideogram 4.6"

IDEOGRAM46 = NodeDescriptor(
    type=NODE_TYPE,
    title=_LABEL,
    category="Generate",
    icon="wand",
    output_kind=MediaKind.IMAGE,
    inputs=(
        Port("prompt", "Prompt", PortKind.TEXT, required=True),
        Port("image", "Reference image(s)", PortKind.IMAGE_LIST, required=False),
        Port("model", "Diffusion model", PortKind.MODEL, required=False),
        Port("vae", "VAE", PortKind.VAE, required=False),
        Port("text_encoder", "Text encoder", PortKind.TEXT_ENCODER, required=False),
        Port("lora", "LoRA", PortKind.LORA, required=False),
        Port("character", "Characters", PortKind.CHARACTER_LIST, required=False),
    ),
    outputs=(Port("image", "Image", PortKind.IMAGE),),
    params=(
        ParamField("width", "Width", Widget.NUMBER, 1024, min=256, max=4096, step=16),
        ParamField("height", "Height", Widget.NUMBER, 1024, min=256, max=4096, step=16),
        ParamField("match_reference", "Edit at the first reference's size", Widget.BOOLEAN, True),
        ParamField("snapback", "Keep unedited pixels", Widget.BOOLEAN, True),
        ParamField("seed", "Seed (-1 = random)", Widget.SEED, -1),
        ParamField(
            "steps", "Steps", Widget.NUMBER, ip.DEFAULT_STEPS, min=4, max=50, step=1,
            advanced=True,
        ),
        ParamField(
            "mu", "Schedule mean", Widget.NUMBER, ip.DEFAULT_MU, min=-2.0, max=4.0, step=0.05,
            advanced=True,
        ),
        ParamField(
            "std", "Schedule spread", Widget.NUMBER, ip.DEFAULT_STD, min=0.5, max=4.0, step=0.05,
            advanced=True,
        ),
        ParamField(
            "alpha", "Resolution shift", Widget.NUMBER, ip.DEFAULT_ALPHA, min=0.0, max=1.0,
            step=0.05, advanced=True,
        ),
        ParamField(
            "strict_caption", "Refuse a malformed JSON caption", Widget.BOOLEAN, False,
            advanced=True,
        ),
        ParamField(
            "model", "Diffusion model", Widget.SELECT, "",
            options_from="diffusion_models", advanced=True,
        ),
        ParamField(
            "text_encoder", "Text encoder", Widget.SELECT, "",
            options_from="text_encoders", advanced=True,
        ),
        ParamField("vae", "VAE", Widget.SELECT, "", options_from="vae", advanced=True),
    ),
)


def register_ideogram46(registry: Any, store: TakeStore, policy: DevicePolicy) -> None:
    """Register the Ideogram 4.6 node. Called best-effort by server.bootstrap."""
    registry.register(IDEOGRAM46, Ideogram46Runner(store, policy))


class Ideogram46Runner(NodeRunner):
    produces_takes = True

    def __init__(self, store: TakeStore, policy: DevicePolicy) -> None:
        self._store = store
        self._policy = policy

    def run(self, node: Node, inputs: dict[str, list[Any]], ctx: ExecutionContext) -> NodeResult:
        prompt = rt.first_str(inputs.get("prompt"))
        if not prompt:
            raise ComponentError(f"{_LABEL} needs a prompt.")
        params = {**IDEOGRAM46.defaults(), **node.params}
        ip.check_caption(prompt, strict=bool(params.get("strict_caption")))
        wired = [rt.load_image(r, _LABEL) for r in (inputs.get("image") or []) if r is not None]
        loras = rt.lora_stack(inputs, _LABEL)
        character = apply_character(inputs, len(wired))
        references = list(wired)
        if character is not None:
            references += [rt.load_image(r, _LABEL) for r in character.refs]
            loras = (*loras, *character.loras)
            # A JSON caption is parsed by the model as a structure, so prose cannot be prepended.
            if character.prefix and not prompt.lstrip().startswith("{"):
                prompt = character.prefix + prompt
        plan = sizes.plan_size(params, wired)
        sizes.check_size("The output image", plan.width, plan.height)
        sizes.check_references([image.size for image in references])
        steps = max(1, int(params["steps"]))
        seed = rt.resolve_seed(params.get("seed"))

        model_ref = rt.component_ref(inputs, "model", "diffusion", _LABEL)
        vae_ref = rt.component_ref(inputs, "vae", "vae", _LABEL)
        te_ref = rt.component_ref(inputs, "text_encoder", "text_encoder", _LABEL)
        wired_kinds = {ref.kind for ref in (model_ref, vae_ref, te_ref) if ref is not None}
        missing = [
            c.label for c in reqs.ideogram_requirements(params)
            if not c.present and not c.optional and c.id not in wired_kinds
        ]
        if missing:
            raise ComponentError(
                f"{_LABEL} models missing: " + ", ".join(missing)
                + ". Download them from the node's model popup (the hint on the node)."
            )
        source = model_ref.file if model_ref else _require(reqs.resolve_diffusion(params))
        vae_file = vae_ref.file if vae_ref else _require(reqs.resolve_vae(params))
        te_file = te_ref.file if te_ref else _require(reqs.resolve_text_encoder(params))
        refusal = reqs.foreign_model_message(source)
        if refusal:
            raise ComponentError(refusal)

        self._policy.set_footprint(
            ModelFootprint(
                **reqs.footprint_bytes(source, vae_file, te_file),
                prequantized=reqs.is_prequantized(source, te_file),
                fp16_overflows=True,
            )
        )
        rt.refuse_unless_forced(self._policy.fit_estimate())
        logger.info(
            "%s run: %dx%d, %d steps, %d reference(s) | %s",
            _LABEL, plan.width, plan.height, steps, len(references),
            rt.device_report(self._policy),
        )
        rt.reset_peak_vram()
        rt.raise_if_cancelled(ctx)
        ctx.emitter.emit(rt.progress_event(ctx, node, Phase.LOADING, 0.0, status="Loading model…"))

        def on_step(done: int, total: int) -> None:
            if ctx.cancel.cancelled:
                raise CancelledError("Run cancelled.")
            ctx.emitter.emit(
                rt.progress_event(
                    ctx, node, Phase.SAMPLE, done / max(1, total),
                    step=done, step_count=total, status=f"Step {done}/{total}",
                )
            )

        started = time.perf_counter()
        try:
            pipe = self._pipeline(
                source, vae_file, te_file, loras, lambda: rt.raise_if_cancelled(ctx)
            )
            features = pipe.encode_prompt(prompt, edit=bool(references))
            rt.raise_if_cancelled(ctx)
            image = pipe(
                features=features,
                references=references,
                width=plan.width,
                height=plan.height,
                steps=steps,
                mu=float(params["mu"]),
                std=float(params["std"]),
                alpha=float(params["alpha"]),
                seed=seed,
                output_size=plan.output_size,
                snapback_to=plan.snapback_to,
                step_callback=on_step,
            )
        except CancelledError:
            rt.free_vram()
            raise
        except torch.cuda.OutOfMemoryError as error:
            rt.free_vram()
            raise ComponentError(rt.oom_message(plan.width, plan.height)) from error
        except MemoryError as error:
            rt.free_vram()
            raise ComponentError(rt.oom_message(plan.width, plan.height, host=True)) from error
        logger.info(
            "%s rendered %dx%d in %.1fs, peak VRAM %.1fGB",
            _LABEL, image.size[0], image.size[1], time.perf_counter() - started, rt.peak_vram_gb(),
        )
        rt.free_vram()
        ctx.emitter.emit(rt.progress_event(ctx, node, Phase.SAVE, 1.0, status="Saving…"))
        take = self._store.save(
            ctx.run_id,
            node.id,
            image,
            {
                "model": source,
                "prompt": prompt,
                "width": image.size[0],
                "height": image.size[1],
                "steps": steps,
                "mu": float(params["mu"]),
                "std": float(params["std"]),
                "alpha": float(params["alpha"]),
                "seed": seed,
                "references": len(references),
                **({"characters": list(character.names)} if character is not None else {}),
                **(
                    {"loras": [{"file": lo.file, "strength": lo.strength} for lo in loras]}
                    if loras else {}
                ),
            },
        )
        return NodeResult(outputs={"image": take}, takes=[take])

    def _pipeline(
        self,
        source: str,
        vae_file: str,
        te_file: str,
        loras: tuple[LoraRef, ...],
        cancel_check: Callable[[], None],
    ) -> ip.Ideogram46Pipeline:
        def build(fused: tuple[LoraRef, ...]) -> ip.Ideogram46Pipeline:
            return self._base_pipeline(source, vae_file, te_file, fused, cancel_check)

        return lora_live.load_with_stack(
            build, lambda pipe: pipe.transformer, loras, label=_LABEL, translate=lora_keys.adapt
        )

    def _base_pipeline(
        self,
        source: str,
        vae_file: str,
        te_file: str,
        loras: tuple[LoraRef, ...],
        cancel_check: Callable[[], None],
    ) -> ip.Ideogram46Pipeline:
        quant: Quantization = quantization_for(source, self._policy.quantization())
        placement = self._policy.placement("denoiser")
        on_cpu = self._policy.profile is Profile.CPU
        budget_mb = None if on_cpu else self._policy.vram_budget_mb()
        plan = memory.plan_memory(
            budget_mb * 1024**2 if budget_mb else None,
            **_resident_bytes(source, vae_file, te_file, quant),
            offload=placement.offload,
        )
        key = rt.PipelineKey(
            arch=load.ARCH, diffusion=source, vae=vae_file, text_encoder=te_file,
            variant=f"t2i-{plan.name}-{plan.transformer}", quant=quant.value,
            loras=loaders.lora_cache_key(loras),
        )
        with rt.PIPELINES.lock:
            cached = rt.PIPELINES.get(key)
            if cached is not None:
                return cached
            cancel_check()
            rt.PIPELINES.evict_stale(key)
            logger.info("%s memory plan: %s (%s)", _LABEL, plan.name, plan)
            exec_device = "cpu" if on_cpu else rt.torch_device(placement)
            pipe = load.assemble(
                diffusion_file=source,
                vae_file=vae_file,
                text_encoder_file=te_file,
                dtype=rt.torch_dtype(placement),
                vae_dtype=rt.torch_dtype(self._policy.placement("vae")),
                quant=quant,
                exec_device=exec_device,
                plan=plan,
                loras=loras,
                cancel_check=cancel_check,
            )
            rt.PIPELINES.put(key, pipe)
            return pipe


def _resident_bytes(source: str, vae: str, te: str, quant: Quantization) -> dict[str, int]:
    """What each file occupies once loaded: a bf16 file shrunk to int8 holds about half."""
    sizes_ = reqs.footprint_bytes(source, vae, te)
    if quant is not Quantization.NONE:
        for key, file in (("diffusion_bytes", source), ("text_encoder_bytes", te)):
            if not is_int8_file(file):
                sizes_[key] //= 2
    return sizes_


def _require(path: Any) -> str:
    if path is None:  # the missing-check in run() already covers this
        raise ComponentError(f"{_LABEL} component not found. Use the node's model popup.")
    return str(path)
