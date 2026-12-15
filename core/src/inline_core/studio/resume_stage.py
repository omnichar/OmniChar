"""The checkpoint files a continued run starts from, staged on a fresh pod by fixed name only."""

from __future__ import annotations

import re
import shutil
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

#: The exact checkpoint the trainer writes (`_save_checkpoint`), plus a snapshot for a warm start.
RESUME_FILES = ("adapter.safetensors", "optimizer.pt", "rng.pt", "step.json")
#: A full fine-tune's checkpoint swaps the adapter for the whole transformer (`training/full.py`).
FULL_RESUME_FILES = ("model.safetensors", "optimizer.pt", "rng.pt", "step.json")
_ALL_RESUME_FILES = frozenset(RESUME_FILES + FULL_RESUME_FILES)
INIT_FILE = "init.safetensors"

# Ceilings well above the largest real file (an H3 optimizer state is about 2 GB).
_LIMITS = {
    "adapter.safetensors": 4 << 30,
    # Krea 2 in bf16 is 26GB; its 8-bit optimizer state is about the same again.
    "model.safetensors": 40 << 30,
    "optimizer.pt": 40 << 30,
    "rng.pt": 1 << 20,
    "step.json": 1 << 10,
    INIT_FILE: 4 << 30,
}
_STAGE_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")


class ResumeStageError(ValueError):
    """A stage id, name or body this module refuses."""


def stage_root(project_folder: Path) -> Path:
    return project_folder / "resume_staging"


def stage_dir(project_folder: Path, stage_id: str) -> Path:
    if not _STAGE_ID.match(stage_id or ""):
        raise ResumeStageError("Not a resume stage id.")
    return stage_root(project_folder) / stage_id


def checkpoint_file(checkpoint_dir: Path, name: str) -> Path:
    """One file of a run's latest checkpoint, by its fixed name only."""
    if name not in _ALL_RESUME_FILES:
        raise ResumeStageError("Not a resume file.")
    return checkpoint_dir / name


async def write_staged(
    project_folder: Path, stage_id: str, name: str, chunks: AsyncIterator[bytes]
) -> int:
    """Stream one upload to disk under its fixed name, refusing it past its size ceiling."""
    if name not in _LIMITS:
        raise ResumeStageError("Not a resume file.")
    folder = stage_dir(project_folder, stage_id)
    folder.mkdir(parents=True, exist_ok=True)
    limit, written = _LIMITS[name], 0
    partial = folder / f".{name}.part"
    try:
        with partial.open("wb") as out:
            async for chunk in chunks:
                written += len(chunk)
                if written > limit:
                    raise ResumeStageError(f"{name} is larger than a checkpoint can be.")
                out.write(chunk)
        partial.replace(folder / name)
    finally:
        partial.unlink(missing_ok=True)
    return written


def apply_stage(
    project_folder: Path, hyperparams: dict[str, Any], checkpoint_dir: Path
) -> dict[str, Any]:
    """The manifest keys a staged run starts from: an exact resume, a warm start, or neither."""
    stage_id = str(hyperparams.get("resumeStage") or "").strip()
    if not stage_id:
        return {}
    folder = stage_dir(project_folder, stage_id)
    for files in (RESUME_FILES, FULL_RESUME_FILES):
        if not all((folder / name).is_file() for name in (files[0], "optimizer.pt")):
            continue
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # Into the run's own folder, so the trainer's existing resume path reads them unchanged.
        for name in files:
            if (folder / name).is_file():
                shutil.copyfile(folder / name, checkpoint_dir / name)
        return {"resumeFrom": str(checkpoint_dir)}
    if (folder / INIT_FILE).is_file():
        start = int(hyperparams.get("startStep") or 0)
        if start <= 0:
            raise ResumeStageError("A warm start needs the step it starts from.")
        return {"initLora": str(folder / INIT_FILE), "startStep": start}
    raise ResumeStageError("Nothing was staged to continue from.")
