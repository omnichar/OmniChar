"""Staging a checkpoint on a fresh pod: fixed names only, within their size."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from inline_core.studio.resume_stage import (
    ResumeStageError,
    apply_stage,
    checkpoint_file,
    stage_dir,
    write_staged,
)
from inline_core.studio.training_live import LOSS_POINTS, LiveRun

STAGE = "stage-0001"


async def _chunks(*parts: bytes) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


def _write(tmp_path: Path, name: str, *parts: bytes, stage: str = STAGE) -> int:
    return asyncio.run(write_staged(tmp_path, stage, name, _chunks(*parts)))


def test_writes_a_named_file_into_its_stage(tmp_path: Path) -> None:
    assert _write(tmp_path, "step.json", b'{"step": ', b"1500}") == 14
    assert (stage_dir(tmp_path, STAGE) / "step.json").read_text() == '{"step": 1500}'


@pytest.mark.parametrize("name", ["../optimizer.pt", "evil.py", "optimizer.pt/x", ""])
def test_refuses_any_other_name(tmp_path: Path, name: str) -> None:
    with pytest.raises(ResumeStageError):
        _write(tmp_path, name, b"x")


@pytest.mark.parametrize("stage", ["../../etc", "a/b", "short", "x" * 65])
def test_refuses_a_stage_id_that_could_be_a_path(tmp_path: Path, stage: str) -> None:
    with pytest.raises(ResumeStageError):
        _write(tmp_path, "step.json", b"{}", stage=stage)


def test_refuses_a_file_past_its_ceiling_and_leaves_nothing(tmp_path: Path) -> None:
    with pytest.raises(ResumeStageError):
        _write(tmp_path, "step.json", b"x" * 600, b"x" * 600)
    assert list(stage_dir(tmp_path, STAGE).iterdir()) == []


def test_a_checkpoint_file_is_read_by_fixed_name_only(tmp_path: Path) -> None:
    assert checkpoint_file(tmp_path, "rng.pt") == tmp_path / "rng.pt"
    with pytest.raises(ResumeStageError):
        checkpoint_file(tmp_path, "../manifest.json")


def test_an_exact_stage_becomes_the_runs_own_checkpoint(tmp_path: Path) -> None:
    for name in ("adapter.safetensors", "optimizer.pt", "rng.pt", "step.json"):
        _write(tmp_path, name, name.encode())
    ckpt = tmp_path / "run" / "checkpoints"
    keys = apply_stage(tmp_path, {"resumeStage": STAGE}, ckpt)
    assert keys == {"resumeFrom": str(ckpt)}
    assert (ckpt / "optimizer.pt").read_bytes() == b"optimizer.pt"


def test_a_full_fine_tune_stage_resumes_from_the_whole_model(tmp_path: Path) -> None:
    for name in ("model.safetensors", "optimizer.pt", "rng.pt", "step.json"):
        _write(tmp_path, name, name.encode())
    ckpt = tmp_path / "run" / "checkpoints"
    assert apply_stage(tmp_path, {"resumeStage": STAGE}, ckpt) == {"resumeFrom": str(ckpt)}
    assert (ckpt / "model.safetensors").read_bytes() == b"model.safetensors"
    assert not (ckpt / "adapter.safetensors").exists()
    assert checkpoint_file(ckpt, "model.safetensors") == ckpt / "model.safetensors"


def test_a_snapshot_stage_is_a_warm_start_from_its_step(tmp_path: Path) -> None:
    _write(tmp_path, "init.safetensors", b"weights")
    keys = apply_stage(tmp_path, {"resumeStage": STAGE, "startStep": 1250}, tmp_path / "c")
    assert keys == {"initLora": str(stage_dir(tmp_path, STAGE) / "init.safetensors"),
                    "startStep": 1250}


def test_a_warm_start_without_a_step_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "init.safetensors", b"weights")
    with pytest.raises(ResumeStageError):
        apply_stage(tmp_path, {"resumeStage": STAGE}, tmp_path / "c")


def test_no_stage_starts_from_scratch(tmp_path: Path) -> None:
    assert apply_stage(tmp_path, {}, tmp_path / "c") == {}


def test_a_named_stage_with_nothing_in_it_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ResumeStageError):
        apply_stage(tmp_path, {"resumeStage": STAGE}, tmp_path / "c")


def test_the_loss_curve_halves_rather_than_growing_without_bound() -> None:
    live = LiveRun()
    for step in range(1, 5001):
        live.on_progress(step, 0.5, 11.0)
    view = live.view()
    assert len(view["loss"]) <= LOSS_POINTS
    assert view["loss"][-1][0] > 4900
    assert view["peakVramGb"] == 11.0


def test_the_log_keeps_only_its_tail() -> None:
    live = LiveRun()
    for i in range(500):
        live.on_log(f"line {i}" + "x" * 1000)
    view = live.view()
    assert len(view["log"]) == 200
    assert view["log"][-1].startswith("line 499")
    assert len(view["log"][-1]) == 500
