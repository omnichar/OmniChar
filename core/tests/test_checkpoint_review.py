"""Checkpoint review: what it renders, what it refuses, and when it names a best checkpoint."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from inline_core.studio import checkpoint_review as cr
from inline_core.studio.review_render import RenderRequest, ReviewRefused, check_arch


def test_plan_appends_final_lora_unless_a_snapshot_shares_its_step() -> None:
    a, b, final = Path("a"), Path("b"), Path("final")
    assert cr.plan_columns([(500, b), (250, a)], (1000, final)) == [
        (250, a, False), (500, b, False), (1000, final, True)
    ]
    assert cr.plan_columns([(250, a), (500, b)], (500, final)) == [
        (250, a, False), (500, b, True)
    ]
    assert cr.plan_columns([], None) == []


def test_recommended_only_when_every_column_was_measured() -> None:
    assert cr.recommended([(250, 41.0), (500, 78.5), (750, 78.5)]) == 500
    assert cr.recommended([(250, 41.0), (500, None)]) is None
    assert cr.recommended([]) is None


def test_column_mean_ignores_unmeasured_cells_and_never_reports_zero() -> None:
    assert cr.column_mean([80.0, None, 70.0]) == 75.0
    assert cr.column_mean([None, None]) is None


def test_prompts_are_capped_and_default_to_the_trigger() -> None:
    assert cr.clean_prompts(None, "mira")[0].startswith("mira, ")
    assert cr.clean_prompts(["", "  "], "")[0] == cr.DEFAULT_SHOTS[0]
    with pytest.raises(ReviewRefused):
        cr.clean_prompts(["a", "b", "c", "d"], "")
    with pytest.raises(ReviewRefused):
        cr.clean_prompts(["x" * (cr.MAX_PROMPT_CHARS + 1)], "")
    with pytest.raises(ReviewRefused):
        cr.clean_prompts("one prompt", "")


def test_review_size_is_clamped_onto_the_grid() -> None:
    assert cr.review_size(1024) == 1024
    assert cr.review_size(2048) == 1024
    assert cr.review_size(256) == 512
    assert cr.review_size(700) == 640


def test_video_architectures_are_refused_before_any_render() -> None:
    check_arch("krea2")
    for arch in ("minimax-h3", "ltx-2-5"):
        with pytest.raises(ReviewRefused):
            check_arch(arch)


class _Events:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def broadcast(self, channel: str, payload: dict[str, Any]) -> None:
        assert channel == cr.EVENT
        self.sent.append(payload)


class _Training:
    def __init__(self, root: Path, arch: str = "krea2", status: str = "done") -> None:
        self.root = root
        self.arch = arch
        self.state = status
        self.gpu = False
        (root / "snapshots").mkdir(parents=True, exist_ok=True)
        for step in (250, 500):
            (root / "snapshots" / f"step-{step:06d}.safetensors").write_bytes(b"x")
        (root / "final.safetensors").write_bytes(b"x")

    def busy(self) -> bool:
        return self.gpu

    def status(self, run_id: str) -> dict[str, Any]:
        if run_id != "run1":
            raise ValueError(f"No training run {run_id}")
        return {"status": self.state, "hyperparams": {"arch": self.arch, "resolution": 1024}}

    def dataset_of(self, run_id: str) -> dict[str, Any]:
        return {"id": "ds", "triggerWord": "mira"}

    def dataset_images(self, dataset_id: str) -> list[Path]:
        return []

    def character_exists(self, name: str) -> bool:
        return name == "mira.char"

    def snapshot_files(self, run_id: str) -> list[tuple[int, Path]]:
        return [(s, self.root / "snapshots" / f"step-{s:06d}.safetensors") for s in (250, 500)]

    def final_lora(self, run_id: str) -> tuple[int, Path] | None:
        return (750, self.root / "final.safetensors")

    def run_dir(self, run_id: str) -> Path:
        return self.root

    def relativize(self, path: str) -> str:
        return str(Path(path).relative_to(self.root.parent))


def _render(calls: list[RenderRequest]) -> Any:
    def render(request: RenderRequest) -> Path:
        calls.append(request)
        request.out.parent.mkdir(parents=True, exist_ok=True)
        request.out.write_bytes(b"png")
        return request.out

    return render


def _review(
    tmp_path: Path, calls: list[RenderRequest], **kw: Any
) -> tuple[cr.CheckpointReview, _Training, _Events]:
    training = _Training(tmp_path / "run", **kw)
    events = _Events()
    scores = iter([40.0, 50.0, 80.0, 82.0, 70.0, None])
    review = cr.CheckpointReview(
        events, training, _render(calls),
        score_character=lambda path, name: next(scores),
        face_scorer=lambda images: None,
    )
    return review, training, events


async def _wait(review: cr.CheckpointReview, run_id: str) -> dict[str, Any]:
    for _ in range(200):
        result = review.result(run_id) or {}
        if result.get("status") in ("done", "error", "cancelled"):
            return result
        await asyncio.sleep(0.01)
    raise AssertionError("review never finished")


def test_a_review_renders_column_by_column_and_persists(tmp_path: Path) -> None:
    calls: list[RenderRequest] = []
    review, training, events = _review(tmp_path, calls)

    async def go() -> dict[str, Any]:
        review.start("run1", {"prompts": ["mira, a", "mira, b"], "character": "mira.char"})
        return await _wait(review, "run1")

    result = asyncio.run(go())
    assert [c.lora.name for c in calls] == [
        "step-000250.safetensors", "step-000250.safetensors",
        "step-000500.safetensors", "step-000500.safetensors",
        "final.safetensors", "final.safetensors",
    ]
    assert {c.seed for c in calls} == {cr.DEFAULT_SEED}
    assert [c["mean"] for c in result["checkpoints"]] == [45.0, 81.0, 70.0]
    assert result["recommended"] == 500
    assert result["scoredAgainst"] == "character"
    assert result["checkpoints"][2]["final"] is True
    stored = json.loads((training.root / "review" / "review.json").read_text())
    assert stored["recommended"] == 500
    paths = [img["path"] for c in stored["checkpoints"] for img in c["images"]]
    assert all(not path.startswith("/") for path in paths)
    assert events.sent[-1]["status"] == "done"


def test_an_unscored_review_names_no_checkpoint(tmp_path: Path) -> None:
    calls: list[RenderRequest] = []
    review, _, _ = _review(tmp_path, calls)

    async def go() -> dict[str, Any]:
        review.start("run1", {"prompts": ["a"]})
        return await _wait(review, "run1")

    result = asyncio.run(go())
    assert result["scoredAgainst"] is None
    assert all(c["mean"] is None for c in result["checkpoints"])
    assert result["recommended"] is None


@pytest.mark.parametrize(
    ("kw", "inp", "message"),
    [
        ({"status": "training"}, {}, "finished"),
        ({"arch": "ltx-2-5"}, {}, "video"),
        ({}, {"character": "nobody.char"}, "library"),
    ],
)
def test_refusals(tmp_path: Path, kw: dict[str, Any], inp: dict[str, Any], message: str) -> None:
    review, _, _ = _review(tmp_path, [], **kw)

    async def go() -> None:
        review.start("run1", inp)

    with pytest.raises(ReviewRefused, match=message):
        asyncio.run(go())


def test_refuses_while_training_holds_the_gpu(tmp_path: Path) -> None:
    review, training, _ = _review(tmp_path, [])
    training.gpu = True

    async def go() -> None:
        review.start("run1", {})

    with pytest.raises(ReviewRefused, match="GPU"):
        asyncio.run(go())


def test_a_large_review_asks_for_confirmation(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(cr, "CONFIRM_ABOVE_RENDERS", 4)
    review, _, _ = _review(tmp_path, [])

    async def go() -> None:
        review.start("run1", {"prompts": ["a", "b"]})

    with pytest.raises(ReviewRefused, match="Confirm"):
        asyncio.run(go())


def test_dataset_scorer_declines_a_set_without_faces(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    from PIL import Image

    blank = tmp_path / "blank.png"
    Image.new("RGB", (64, 64), "white").save(blank)
    try:
        scorer = cr.dataset_face_scorer([blank, blank, blank, blank])
    except Exception as error:  # noqa: BLE001 - no face model on this box is not this test's concern
        pytest.skip(f"face detector unavailable: {error}")
    assert scorer is None


def test_an_unknown_run_id_never_reaches_the_filesystem(tmp_path: Path) -> None:
    review, training, _ = _review(tmp_path, [])
    escape = tmp_path / "elsewhere" / "review"
    escape.mkdir(parents=True)
    (escape / "review.json").write_text('{"secret": true}')
    runs = tmp_path / "runs"
    runs.mkdir()
    training.run_dir = lambda run_id: runs / run_id  # type: ignore[method-assign]
    assert (runs / "../elsewhere" / "review" / "review.json").is_file()
    assert review.result("../elsewhere") is None


def test_a_finished_run_records_its_summary(tmp_path: Path) -> None:
    from inline_core.studio.training import Training

    training = Training.__new__(Training)
    training._losses = {"r": [0.5, 0.3]}  # pyright: ignore[reportPrivateUsage]
    training._started = {}  # pyright: ignore[reportPrivateUsage]
    training._refs = {}  # pyright: ignore[reportPrivateUsage]
    training.run_dir = lambda run_id: tmp_path / run_id  # type: ignore[method-assign]
    training._run_dir = training.run_dir  # type: ignore[method-assign]
    training._write_summary("r")  # pyright: ignore[reportPrivateUsage]
    run = training._with_summary({"id": "r"})  # pyright: ignore[reportPrivateUsage]
    assert run["finalLoss"] == 0.4
    assert run["trainedMs"] is None
    assert training._with_summary({"id": "other"})["finalLoss"] is None  # pyright: ignore[reportPrivateUsage]


def test_a_non_finite_loss_never_reaches_the_summary() -> None:
    from types import SimpleNamespace

    from inline_core.studio.training import Training

    training = Training.__new__(Training)
    sent: list[dict[str, Any]] = []
    training._losses = {}  # pyright: ignore[reportPrivateUsage]
    training._live = {}  # pyright: ignore[reportPrivateUsage]
    training._events = SimpleNamespace(broadcast=lambda _c, p: sent.append(p))  # type: ignore[assignment]  # pyright: ignore[reportPrivateUsage]
    training._persist = lambda _r, _p: None  # type: ignore[method-assign]  # pyright: ignore[reportPrivateUsage]
    for step, loss in enumerate((0.5, float("nan"), float("inf"), 0.3), start=1):
        training._on_progress("r", {"step": step, "loss": loss})  # pyright: ignore[reportPrivateUsage]
    assert training._losses["r"] == [0.5, 0.3]  # pyright: ignore[reportPrivateUsage]
    assert [e.get("loss") for e in sent] == [0.5, None, None, 0.3]
