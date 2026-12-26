"""Qwen-Image 2.1 runner: prompt and up to ten references -> one rendered take."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import torch

from ...device.policy import DevicePolicy, ModelFootprint, Profile, Quantization
from ...errors import CancelledError, ComponentError
from ...graph.descriptor import NodeDescriptor, Option, ParamField, Port, Widget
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
from . import load, lora_keys, sizes
from . import pipeline as qp
from . import requirements as reqs

logger = logging.getLogger("inline_core.qwenimage21")

NODE_TYPE = "qwen/qwen-image-2.1"
_LABEL = "Qwen-Image 2.1"

QWEN_IMAGE_21 = NodeDescriptor(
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
    ),
    outputs=(Port("image", "Image", PortKind.IMAGE),),
    params=(
        ParamField("width", "Width", Widget.NUMBER, 1024, min=256, max=4096, step=32),
        ParamField("height", "Height", Widget.NUMBER, 1024, min=256, max=4096, step=32),
        ParamField("match_reference", "Edit at the last reference's shape", Widget.BOOLEAN, True),
        ParamField("seed", "Seed (-1 = random)", Widget.SEED, -1),
        ParamField(
            "steps", "Steps (0 = 40; turbo always runs its 8)", Widget.NUMBER, 0, min=0, max=80,
            step=1, advanced=True,
        ),
        ParamField(
            "schedule", "Sampling schedule", Widget.SELECT, "auto",
            options=(
                Option("auto", "Auto (turbo if the file name says so)"),
                Option("base", "Base: 40 steps"),
                Option("turbo", "Turbo: its saved 8 steps"),
            ),
            advanced=True,
        ),
        ParamField(
            "cfg", "Guidance (1 = off, as released)", Widget.NUMBER, 1.0, min=1.0, max=10.0,
            step=0.5, advanced=True,
        ),
        ParamField("negative_prompt", "Negative prompt", Widget.TEXTAREA, "", advanced=True),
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


def register_qwen21(registry: Any, store: TakeStore, policy: DevicePolicy) -> None:
    """Register the Qwen-Image 2.1 node. Called best-effort by server.bootstrap."""
    registry.register(QWEN_IMAGE_21, QwenImage21Runner(store, policy))


def resolve_turbo(raw: Any, source: str) -> bool:
    """Turbo has the base's exact layout, so only the user or the file name can say which it is."""
    choice = str(raw or "auto")
    return reqs.is_turbo(source) if choice == "auto" else choice == "turbo"


def resolve_steps(raw: Any, turbo: bool) -> int:
    """Turbo samples its saved schedule whatever is asked, as the release pipeline does."""
    if turbo:
        return qp.TURBO_STEPS
    return int(raw or 0) or qp.DEFAULT_STEPS


class QwenImage21Runner(NodeRunner):
    produces_takes = True

    def __init__(self, store: TakeStore, policy: DevicePolicy) -> None:
        self._store = store
        self._policy = policy

    def run(self, node: Node, inputs: dict[str, list[Any]], ctx: ExecutionContext) -> NodeResult:
        prompt = rt.first_str(inputs.get("prompt"))
        if not prompt:
            raise ComponentError(f"{_LABEL} needs a prompt.")
        params = {**QWEN_IMAGE_21.defaults(), **node.params}
        wired = inputs.get("image") or []
        references = [rt.load_image(r, _LABEL) for r in wired if r is not None]
        sizes.reference_sizes(references)
        loras = rt.lora_stack(inputs, _LABEL)
        plan = sizes.plan_size(params, references)
        sizes.check_size("The output image", plan.width, plan.height)
        seed = rt.resolve_seed(params.get("seed"))
        cfg = float(params.get("cfg") or 1.0)
        negative_prompt = str(params.get("negative_prompt") or "")

        model_ref = rt.component_ref(inputs, "model", "diffusion", _LABEL)
        vae_ref = rt.component_ref(inputs, "vae", "vae", _LABEL)
        te_ref = rt.component_ref(inputs, "text_encoder", "text_encoder", _LABEL)
        wired_kinds = {ref.kind for ref in (model_ref, vae_ref, te_ref) if ref is not None}
        missing = [
            c.label for c in reqs.qwen21_requirements(params)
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
        turbo = resolve_turbo(params.get("schedule"), source)
        steps = resolve_steps(params.get("steps"), turbo)

        self._policy.set_footprint(
            ModelFootprint(
                **reqs.footprint_bytes(source, vae_file, te_file),
                prequantized=reqs.is_prequantized(source, te_file),
                fp16_overflows=True,
            )
        )
        rt.refuse_unless_forced(self._policy.fit_estimate())
        logger.info(
            "%s run: %dx%d, %d steps, cfg %.1f, %d reference(s) | %s",
            _LABEL, plan.width, plan.height, steps, cfg, len(references),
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
            conditioning = pipe.encode_prompt(prompt, references)
            negative = (
                pipe.encode_prompt(negative_prompt, references) if cfg > 1.0 else None
            )
            rt.raise_if_cancelled(ctx)
            image = pipe(
                conditioning=conditioning,
                negative=negative,
                references=references,
                width=plan.width,
                height=plan.height,
                steps=steps,
                cfg=cfg,
                seed=seed,
                step_callback=on_step,
                turbo=turbo,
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
                "schedule": "turbo" if turbo else "base",
                "cfg": cfg,
                "seed": seed,
                "references": len(references),
                **({"negative_prompt": negative_prompt} if cfg > 1.0 else {}),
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
    ) -> qp.QwenImage21Pipeline:
        def build(fused: tuple[LoraRef, ...]) -> qp.QwenImage21Pipeline:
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
    ) -> qp.QwenImage21Pipeline:
        from ..ideogram46 import memory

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
