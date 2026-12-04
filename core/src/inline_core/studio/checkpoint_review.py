"""Checkpoint review: render each saved LoRA on fixed prompts and seed, then score each still."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .review_render import Render, RenderRequest, ReviewRefused, check_arch

logger = logging.getLogger("inline_core.studio.checkpoint_review")

EVENT = "events:trainingReview"
MAX_PROMPTS = 3
MAX_PROMPT_CHARS = 500
#: Every cell is a full render plus, per column, a base reload with that LoRA fused in.
CONFIRM_ABOVE_RENDERS = 24
DEFAULT_SEED = 42
DEFAULT_SHOTS = ("close-up portrait, soft window light", "full body, studio backdrop",
                 "walking down a rainy street at night")
#: Reviewing at 1024 on a small card costs minutes per cell for no extra signal about the LoRA.
SIZE_RANGE = (512, 1024)

ScoreFn = Callable[[Path], "float | None"]


@dataclass
class Column:
    step: int
    lora: Path
    final: bool
    images: list[dict[str, Any]] = field(default_factory=lambda: list[dict[str, Any]]())


@dataclass
class Review:
    run_id: str
    prompts: list[str]
    seed: int
    character: str | None
    columns: list[Column]
    status: str = "running"
    error: str | None = None
    scored_against: str | None = None
    started_at: int = 0

    @property
    def total(self) -> int:
        return len(self.columns) * len(self.prompts)

    @property
    def done(self) -> int:
        return sum(len(c.images) for c in self.columns)


def default_prompts(trigger: str) -> list[str]:
    lead = f"{trigger.strip()}, " if trigger.strip() else ""
    return [f"{lead}{shot}" for shot in DEFAULT_SHOTS]


def clean_prompts(prompts: Any, trigger: str) -> list[str]:
    """The prompts to render, validated; an empty list falls back to the trigger defaults."""
    if prompts is None:
        return default_prompts(trigger)
    if not isinstance(prompts, list):
        raise ReviewRefused("Prompts must be a list.")
    items: list[Any] = list(prompts)  # pyright: ignore[reportUnknownArgumentType]
    out = [str(p).strip() for p in items if str(p).strip()]
    if len(out) > MAX_PROMPTS:
        raise ReviewRefused(f"At most {MAX_PROMPTS} prompts.")
    if any(len(p) > MAX_PROMPT_CHARS for p in out):
        raise ReviewRefused(f"Keep each prompt under {MAX_PROMPT_CHARS} characters.")
    return out or default_prompts(trigger)


def plan_columns(
    snapshots: list[tuple[int, Path]], final: tuple[int, Path] | None
) -> list[tuple[int, Path, bool]]:
    """Snapshots oldest first, then the finished LoRA unless a snapshot already sits at its step."""
    columns = [(step, path, False) for step, path in sorted(snapshots)]
    if final is not None and all(step != final[0] for step, _, _ in columns):
        columns.append((final[0], final[1], True))
    elif final is not None:
        columns = [(s, p, f or s == final[0]) for s, p, f in columns]
    return columns


def column_mean(scores: list[float | None]) -> float | None:
    measured = [s for s in scores if s is not None]
    return round(sum(measured) / len(measured), 1) if measured else None


def recommended(means: list[tuple[int, float | None]]) -> int | None:
    """The best-scoring step, only when every column was measured; ties go to the earlier step."""
    if not means or any(m is None for _, m in means):
        return None
    best = max(means, key=lambda sm: (sm[1], -sm[0]))
    return best[0]


def review_size(resolution: Any) -> int:
    low, high = SIZE_RANGE
    value = int(resolution or high)
    return max(low, min(high, value - value % 64))


class CheckpointReview:
    """Runs one review at a time on a worker of its own, never through the graph's run manager."""

    def __init__(
        self,
        events: Any,
        training: Any,
        render: Render,
        score_character: Callable[[Path, str], float | None],
        face_scorer: Callable[[list[Path]], ScoreFn | None],
    ) -> None:
        self._events = events
        self._training = training
        self._render = render
        self._score_character = score_character
        self._face_scorer = face_scorer
        self._reviews: dict[str, Review] = {}
        self._cancelled: set[str] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="review")

    def busy(self) -> bool:
        return any(r.status == "running" for r in self._reviews.values())

    def start(self, run_id: str, inp: dict[str, Any] | None = None) -> dict[str, Any]:
        inp = inp or {}
        if self.busy():
            raise ReviewRefused("A checkpoint review is already rendering.")
        if self._training.busy():
            raise ReviewRefused("Training is using the GPU. Review once it finishes.")
        run = self._training.status(run_id)
        if run["status"] != "done":
            raise ReviewRefused("Only a finished run can be reviewed.")
        hp = run["hyperparams"]
        check_arch(str(hp.get("arch") or "z-image"))
        dataset = self._training.dataset_of(run_id)
        prompts = clean_prompts(inp.get("prompts"), str(dataset.get("triggerWord") or ""))
        character = inp.get("character") or None
        if character is not None and not self._training.character_exists(str(character)):
            raise ReviewRefused("That character is not in your library.")
        columns = plan_columns(
            self._training.snapshot_files(run_id), self._training.final_lora(run_id)
        )
        if not columns:
            raise ReviewRefused("This run kept no LoRA to review.")
        review = Review(
            run_id=run_id,
            prompts=prompts,
            seed=int(inp.get("seed") or DEFAULT_SEED),
            character=str(character) if character else None,
            columns=[Column(step=s, lora=p, final=f) for s, p, f in columns],
            started_at=int(time.time() * 1000),
        )
        if review.total > CONFIRM_ABOVE_RENDERS and not inp.get("confirm"):
            raise ReviewRefused(
                f"That is {review.total} renders ({len(columns)} checkpoints x {len(prompts)} "
                "prompts). Confirm to run it, or use fewer prompts."
            )
        self._reviews[run_id] = review
        self._cancelled.discard(run_id)
        self._loop = asyncio.get_running_loop()
        self._loop.run_in_executor(self._pool, self._run, review, run, dataset)
        return self.result(run_id) or {}

    def cancel(self, run_id: str) -> None:
        self._cancelled.add(run_id)

    def result(self, run_id: str) -> dict[str, Any] | None:
        review = self._reviews.get(run_id)
        if review is not None:
            return self._json(review)
        # The id becomes a path, so only one the run table knows may reach the filesystem.
        try:
            self._training.status(run_id)
        except ValueError:
            return None
        stored = self._training.run_dir(run_id) / "review" / "review.json"
        if not stored.is_file():
            return None
        try:
            return json.loads(stored.read_text())
        except (OSError, json.JSONDecodeError):
            return None

    def _run(self, review: Review, run: dict[str, Any], dataset: dict[str, Any]) -> None:
        hp = run["hyperparams"]
        out_dir = self._training.run_dir(review.run_id) / "review"
        try:
            score = self._scorer(review, dataset)
            size = review_size(hp.get("resolution"))
            # Column outer: each column fuses a different LoRA, which reloads the base once.
            for column in review.columns:
                for index, prompt in enumerate(review.prompts):
                    if review.run_id in self._cancelled:
                        self._finish(review, "cancelled", out_dir)
                        return
                    target = out_dir / f"step-{column.step:06d}" / f"p{index}.png"
                    self._render(RenderRequest(
                        arch=str(hp.get("arch") or "z-image"),
                        base_mode=str(hp.get("baseMode") or ""),
                        lora=column.lora, prompt=prompt, seed=review.seed, size=size, out=target,
                    ))
                    column.images.append({
                        "prompt": prompt,
                        "path": self._training.relativize(str(target)),
                        "score": score(target) if score else None,
                    })
                    self._emit(review)
            self._finish(review, "done", out_dir)
        except Exception as error:  # noqa: BLE001 - a review reports its failure, never crashes out
            logger.exception("Checkpoint review of %s failed", review.run_id)
            review.error = str(error)
            self._finish(review, "error", out_dir)

    def _scorer(self, review: Review, dataset: dict[str, Any]) -> ScoreFn | None:
        if review.character:
            review.scored_against = "character"
            chosen = review.character
            return lambda path: self._score_character(path, chosen)
        scorer = self._face_scorer(self._training.dataset_images(dataset["id"]))
        review.scored_against = "dataset" if scorer is not None else None
        return scorer

    def _finish(self, review: Review, status: str, out_dir: Path) -> None:
        review.status = status
        self._cancelled.discard(review.run_id)
        if review.done:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "review.json").write_text(json.dumps(self._json(review), indent=2))
        self._emit(review)

    def _json(self, review: Review) -> dict[str, Any]:
        means = [(c.step, column_mean([i["score"] for i in c.images])) for c in review.columns]
        finished = review.status == "done"
        return {
            "runId": review.run_id,
            "status": review.status,
            "error": review.error,
            "done": review.done,
            "total": review.total,
            "prompts": review.prompts,
            "seed": review.seed,
            "character": review.character,
            "scoredAgainst": review.scored_against,
            "checkpoints": [
                {"step": c.step, "final": c.final, "images": c.images, "mean": mean}
                for c, (_, mean) in zip(review.columns, means, strict=True)
            ],
            "recommended": recommended(means) if finished else None,
        }

    def _emit(self, review: Review) -> None:
        payload = self._json(review)
        loop = self._loop
        if loop is None:
            self._events.broadcast(EVENT, payload)
            return
        loop.call_soon_threadsafe(self._events.broadcast, EVENT, payload)


def dataset_face_scorer(images: list[Path]) -> ScoreFn | None:
    """Face similarity to the dataset's own photos, or None for a set without enough faces."""
    from PIL import Image

    from ..characters import scoring

    gallery: list[list[float]] = []
    for path in images:
        try:
            with Image.open(path) as handle:
                vector = scoring.embed_face(handle.convert("RGB"))
        except Exception:  # noqa: BLE001 - an unreadable item just adds no face
            continue
        if vector:
            gallery.append(vector)
    if len(gallery) < scoring.MIN_REFS_TO_FLAG:
        return None

    def score(path: Path) -> float | None:
        with Image.open(path) as handle:
            vector = scoring.embed_face(handle.convert("RGB"))
        return scoring.agreement_against(vector, gallery) if vector else None

    return score
