"""The fine-tune nodes: Fine-tune Model drives a full run, Extract LoRA distils one."""

from __future__ import annotations

from typing import Any

from ...config import models_dir
from ...errors import ComponentError
from ...graph.descriptor import NodeDescriptor, ParamField, Port, Widget
from ...graph.loader_runners import ComponentRef, LoraRef
from ...graph.runners import NodeResult, NodeRunner
from ...graph.schema import Node, PortKind
from ...runtime.context import ExecutionContext
from ...runtime.progress import Phase
from ...training.full_vram import FULL, TRAIN_EXTRACT, TRAIN_FULL
from ..pipeline_runtime import progress_event
from .runner import DONE, Dataset, TrainingBridge, TrainLoraRunner, first_input, logger

FULL_NODE = NodeDescriptor(
    type=TRAIN_FULL,
    title="Fine-tune Model",
    category="Training",
    icon="wand",
    output_kind=None,
    hidden=True,
    inputs=(Port("dataset", "Dataset", PortKind.DATASET, required=True),),
    outputs=(
        Port("model", "Diffusion model", PortKind.MODEL),
        Port("lora", "Extracted LoRA", PortKind.LORA),
        Port("metrics", "Graph", PortKind.METRICS),
    ),
    params=(),
)

EXTRACT_NODE = NodeDescriptor(
    type=TRAIN_EXTRACT,
    title="Extract LoRA",
    category="Training",
    icon="layers",
    output_kind=None,
    hidden=True,
    inputs=(Port("model", "Fine-tuned model", PortKind.MODEL, required=False),),
    outputs=(Port("lora", "LoRA", PortKind.LORA),),
    params=(
        ParamField("rank", "Rank", Widget.NUMBER, 64),
        ParamField("output_name", "Output name", Widget.TEXT, ""),
        # The canvas names the wired fine-tune's finished run instead of an edge (graph_build).
        ParamField("run_id", "Fine-tune run", Widget.TEXT, ""),
    ),
)


class TrainFullRunner(TrainLoraRunner):
    """Starts a full fine-tune and hands on the model it wrote and the LoRA cut from it."""

    def run(self, node: Node, inputs: dict[str, list[Any]], ctx: ExecutionContext) -> NodeResult:
        dataset = first_input(inputs.get("dataset"))
        if not isinstance(dataset, Dataset):
            raise ComponentError("Fine-tune Model needs a dataset.")
        hyperparams = {**dict(node.params.get("hyperparams") or {}), "trainingType": FULL}
        service = self._bridge.training
        run = self._bridge.call(service.start, dataset.id, hyperparams)
        run_id = str(run["id"])
        logger.info("Fine-tune run %s started for dataset %s", run_id, dataset.name)
        if self._bridge.on_bound is not None:
            self._bridge.call(self._bridge.on_bound, node.id, run_id)
        state = self._await_run(node, ctx, run_id)
        status = str(state.get("status") or "")
        if status != DONE:
            raise ComponentError(
                str(state.get("error") or "") or f"Fine-tune {status or 'did not finish'}."
            )
        saved = str(state.get("outputModelPath") or "")
        if not saved:
            raise ComponentError("The fine-tune finished without writing a model.")
        settings: dict[str, Any] = state.get("hyperparams") or {}
        arch = str(settings.get("arch") or "")
        model = ComponentRef(kind="diffusion", arch=arch, file=str(models_dir() / saved))
        lora_rel = str(state.get("outputLoraPath") or "")
        lora = (LoraRef(file=str(models_dir() / lora_rel), strength=1.0),) if lora_rel else ()
        return NodeResult(outputs={"model": model, "lora": lora, "metrics": run_id})


class ExtractLoraRunner(NodeRunner):
    """Cuts a LoRA of any rank from a finished fine-tune, against the base its file names."""

    def __init__(self, bridge: TrainingBridge) -> None:
        self._bridge = bridge

    def run(self, node: Node, inputs: dict[str, list[Any]], ctx: ExecutionContext) -> NodeResult:
        from . import extract_node

        model = first_input(inputs.get("model"))
        run_id = str(node.params.get("run_id") or "")
        if model is None and run_id:
            state = self._bridge.call(self._bridge.training.status, run_id)
            saved = str(state.get("outputModelPath") or "")
            if not saved:
                raise ComponentError("Run the Fine-tune Model node to the end first.")
            model = ComponentRef(kind="diffusion", arch="", file=str(models_dir() / saved))
        if not isinstance(model, ComponentRef) or model.kind != "diffusion":
            raise ComponentError("Extract LoRA needs a Fine-tune Model node wired in.")
        ctx.emitter.emit(progress_event(ctx, node, Phase.PREPARING, 0.0, status="Extracting…"))
        path = extract_node.extract_from(
            model.file,
            int(node.params.get("rank") or 64),
            str(node.params.get("output_name") or ""),
            str(ctx.policy.placement("denoiser").device),
        )
        return NodeResult(outputs={"lora": (LoraRef(file=path, strength=1.0),)})


def register_full_nodes(registry: Any, bridge: TrainingBridge) -> None:
    registry.register(FULL_NODE, TrainFullRunner(bridge))
    registry.register(EXTRACT_NODE, ExtractLoraRunner(bridge))
