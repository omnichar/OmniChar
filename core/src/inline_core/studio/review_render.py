"""One still per checkpoint review cell, through the same model runner a canvas node would use."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..training.arch import FLUX1, FLUX2, IDEOGRAM46, KREA2, MOSS_IMAGE, QWEN21, Z_IMAGE

#: Video architectures render clips, which a still grid cannot show; they are refused up front.
STILL_ARCHS = (Z_IMAGE, KREA2, FLUX1, FLUX2, MOSS_IMAGE, IDEOGRAM46, QWEN21)


class ReviewRefused(ValueError):
    """A review that cannot run, with the reason to show instead."""


@dataclass(frozen=True)
class RenderRequest:
    arch: str
    base_mode: str
    lora: Path
    prompt: str
    seed: int
    size: int
    out: Path


Render = Callable[[RenderRequest], Path]


def _descriptor_and_runner(
    arch: str, base_mode: str, store: Any, policy: Any
) -> tuple[Any, Any, dict[str, Any]]:
    """The generation node an arch is reviewed on, plus the params that pin its checkpoint."""
    if arch == Z_IMAGE:
        from ..models.zimage.runner import ZIMAGE, ZImageRunner

        return ZIMAGE, ZImageRunner(store, policy), {}
    if arch == KREA2:
        from ..models.krea2 import requirements as krea_reqs
        from ..models.krea2.runner import DESCRIPTORS, Krea2Runner

        # The LoRA trains on RAW and is meant for Turbo; RAW stands in only when Turbo is absent.
        variant = "turbo" if krea_reqs.resolve_diffusion("turbo") is not None else "raw"
        return DESCRIPTORS[variant], Krea2Runner(store, policy, variant), {}
    if arch == FLUX1:
        from ..models.flux1.runner import FLUX1 as FLUX1_NODE
        from ..models.flux1.runner import Flux1Runner

        return FLUX1_NODE, Flux1Runner(store, policy), {}
    if arch == FLUX2:
        from ..models.flux2.runner import FLUX2 as FLUX2_NODE
        from ..models.flux2.runner import Flux2Runner

        picked = flux2_review_checkpoint(base_mode)
        return FLUX2_NODE, Flux2Runner(store, policy), ({"model": picked} if picked else {})
    if arch == MOSS_IMAGE:
        from ..models.moss.runner import MOSS_IMAGE as MOSS_NODE
        from ..models.moss.runner import MossRunner

        return MOSS_NODE, MossRunner(store, policy), {}
    if arch == IDEOGRAM46:
        from ..models.ideogram46.runner import IDEOGRAM46 as IDEOGRAM46_NODE
        from ..models.ideogram46.runner import Ideogram46Runner

        return IDEOGRAM46_NODE, Ideogram46Runner(store, policy), {}
    if arch == QWEN21:
        from ..models.qwenimage21.runner import QWEN_IMAGE_21, QwenImage21Runner

        return QWEN_IMAGE_21, QwenImage21Runner(store, policy), {}
    raise ReviewRefused(
        "Checkpoint review renders stills, so video architectures are not covered yet."
    )


def flux2_review_checkpoint(base_mode: str) -> str | None:
    """The distilled klein file matching the trained size, else the base itself, by catalog name."""
    from ..config import models_dir
    from ..models.flux2 import requirements as flux_reqs
    from ..models.flux2 import variants

    size = "9b" if base_mode == "raw_9b" else "4b"
    distilled: str | None = None
    base: str | None = None
    root = models_dir() / "diffusion_models"
    for path in flux_reqs.flux2_checkpoints():
        variant = variants.detect(path)
        if variant is None or size not in variant.key:
            continue
        rel = str(path.relative_to(root)) if path.is_relative_to(root) else None
        if rel is None:
            continue
        if variant.distilled and distilled is None:
            distilled = rel
        elif not variant.distilled and base is None:
            base = rel
    return distilled or base


def review_renderer(store: Any, policy: Any) -> Render:
    """A renderer keeping one runner per node type, so its pipeline cache survives between cells."""
    runners: dict[tuple[str, str], tuple[Any, Any, dict[str, Any]]] = {}

    def render(request: RenderRequest) -> Path:
        from ..graph.loader_runners import LoraRef
        from ..graph.schema import Node
        from ..runtime.context import CancelToken, ExecutionContext
        from ..runtime.progress import NullEmitter

        key = (request.arch, request.base_mode)
        if key not in runners:
            runners[key] = _descriptor_and_runner(request.arch, request.base_mode, store, policy)
        descriptor, runner, pinned = runners[key]
        params = {field.key: field.default for field in descriptor.params}
        params |= pinned | {"seed": request.seed, "width": request.size, "height": request.size}
        node = Node(id="review", type=descriptor.type, params=params)
        ctx = ExecutionContext(
            run_id=f"review-{uuid.uuid4().hex[:8]}",
            policy=policy,
            emitter=NullEmitter(),
            cancel=CancelToken(),
        )
        stack = (LoraRef(file=str(request.lora), strength=1.0),)
        result = runner.run(node, {"prompt": [request.prompt], "lora": [stack]}, ctx)
        request.out.parent.mkdir(parents=True, exist_ok=True)
        request.out.write_bytes(Path(result.takes[0].uri).read_bytes())
        return request.out

    return render


def check_arch(arch: str) -> None:
    """Refuse before any render, so a video run never queues a grid it cannot fill."""
    if arch not in STILL_ARCHS:
        raise ReviewRefused(
            "Checkpoint review renders stills, so video architectures are not covered yet."
        )
