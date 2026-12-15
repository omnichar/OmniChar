"""The full fine-tune half of the training service: its output paths, its finish, Extract LoRA."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config import finetuned_models_dir, finetuned_output_path, lora_output_path, models_dir
from ..training import full_vram
from . import training_store as ts

logger = logging.getLogger("inline_core.training")


def unique_output(folder: Path, stem: str, record: Callable[[str], str]) -> str:
    """`<stem>.safetensors` as `record` writes it down, suffixed -2, -3… past an existing file."""
    if not (folder / f"{stem}.safetensors").exists():
        return record(f"{stem}.safetensors")
    for n in range(2, 1000):
        if not (folder / f"{stem}-{n}.safetensors").exists():
            return record(f"{stem}-{n}.safetensors")
    return record(f"{stem}-{uuid.uuid4().hex[:6]}.safetensors")


def file_bytes(recorded: Any) -> int | None:
    if not recorded:
        return None
    try:
        return (models_dir() / str(recorded)).stat().st_size
    except OSError:
        return None


def check_request(hp: dict[str, Any]) -> None:
    full_vram.check_request(
        str(hp.get("arch") or ""), str(hp.get("baseMode") or ""), hp.get("gpuIds") or [],
        str(hp.get("fullScope") or "blocks"),
    )


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


class FullRuns:
    """Full-run bookkeeping for one ``Training`` service, which it reaches through ``owner``."""

    def __init__(self, owner: Any) -> None:
        self._owner = owner
        #: Each full run's extracted LoRA, as recorded, decided when its manifest is written.
        self._extract_rel: dict[str, str | None] = {}
        #: Fine-tunes being distilled into a LoRA right now.
        self._extracting: set[str] = set()

    def is_full(self, run_id: str) -> bool:
        return run_id in self._extract_rel

    def outputs(
        self, run_id: str, hp: dict[str, Any], stem: str, loras: Path
    ) -> tuple[str, str | None]:
        """The model and extracted-LoRA paths a full run writes, as each is recorded."""
        finetuned = finetuned_models_dir()
        finetuned.mkdir(parents=True, exist_ok=True)
        model_rel = unique_output(finetuned, stem, finetuned_output_path)
        rank = int(hp.get("extractRank") or 0)
        lora_rel = None
        if rank > 0:
            lora_rel = unique_output(
                loras, f"{Path(model_rel).stem}-extracted-r{rank}", lora_output_path
            )
        self._extract_rel[run_id] = lora_rel
        return model_rel, lora_rel

    def finish(self, run_id: str, model_rel: str) -> None:
        """Record the model, and the LoRA cut from it if that was written."""
        owner = self._owner
        lora_rel = self._extract_rel.pop(run_id, None)
        if lora_rel and not (models_dir() / lora_rel).is_file():
            lora_rel = None
        owner._persist(
            run_id,
            {"status": "done", "progressFraction": 1.0, "outputModelPath": model_rel,
             "outputLoraPath": lora_rel},
        )
        if owner._on_output is not None:
            owner._on_output()  # rescan so the model reaches the Diffusion model picker
        owner._events.broadcast(
            "events:trainingDone",
            {"runId": run_id, "outputModelPath": model_rel, "outputLoraPath": lora_rel},
        )
        if lora_rel is None:
            return
        for listener in owner._done_listeners:
            try:
                listener(run_id, lora_rel)
            except Exception:
                logger.exception("Training done listener failed for %s", run_id)

    def extract_lora(self, run_id: str, rank: int) -> dict[str, Any]:
        """Cut a LoRA from a finished fine-tune in the background; the row's LoRA path follows."""
        owner = self._owner
        run = ts.get_run(owner._conn(), run_id)
        model_rel = run.get("outputModelPath")
        if run["status"] != "done" or not model_rel:
            raise RuntimeError("Only a finished fine-tune can be distilled into a LoRA.")
        if not 1 <= int(rank) <= 1024:
            raise ValueError("Pick a rank between 1 and 1024.")
        if owner._active or run_id in self._extracting:
            raise RuntimeError("The GPU is busy. Extract once the current job finishes.")
        self._extracting.add(run_id)
        owner._persist(run_id, {"progressStatus": f"extracting a rank-{int(rank)} LoRA"})
        asyncio.create_task(self._extract(run_id, str(model_rel), int(rank)))
        return owner.status(run_id)

    async def _extract(self, run_id: str, model_rel: str, rank: int) -> None:
        from ..models.training import extract_node

        owner = self._owner
        name = f"{Path(model_rel).stem}-extracted-r{rank}"
        device = "cuda" if _cuda_available() else "cpu"
        try:
            path = await asyncio.to_thread(
                extract_node.extract_from, str(models_dir() / model_rel), rank, name, device
            )
        except Exception as error:  # noqa: BLE001 - reported on the run, never raised into the loop
            owner._persist(run_id, {"progressStatus": "extraction failed"})
            owner._events.broadcast("events:trainingError", {"runId": run_id, "error": str(error)})
            return
        finally:
            self._extracting.discard(run_id)
        lora_rel = lora_output_path(Path(path).name)
        owner._persist(run_id, {"outputLoraPath": lora_rel, "progressStatus": "done"})
        if owner._on_output is not None:
            owner._on_output()
        owner._events.broadcast(
            "events:trainingDone",
            {"runId": run_id, "outputModelPath": model_rel, "outputLoraPath": lora_rel},
        )
