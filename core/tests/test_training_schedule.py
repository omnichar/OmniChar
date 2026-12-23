"""Learning-rate schedules and aspect buckets: trainer options whose arithmetic is pinned."""

from __future__ import annotations

from pathlib import Path

import pytest

from inline_core.training import buckets, schedule


def test_constant_ignores_cycles() -> None:
    for step in (0, 500, 999):
        assert schedule.lr_at(1e-4, step, 1000, cycles=4) == pytest.approx(1e-4)


def test_an_unknown_schedule_reads_as_constant() -> None:
    assert schedule.lr_at(1e-4, 700, 1000, schedule="linear") == pytest.approx(1e-4)


def test_cosine_starts_at_the_rate_and_ends_near_zero() -> None:
    assert schedule.lr_at(1e-4, 0, 1000, schedule="cosine") == pytest.approx(1e-4)
    assert schedule.lr_at(1e-4, 500, 1000, schedule="cosine") == pytest.approx(5e-5)
    assert schedule.lr_at(1e-4, 1000, 1000, schedule="cosine") == pytest.approx(0.0, abs=1e-12)


def test_restarts_return_to_the_full_rate_at_each_cycle() -> None:
    lr = [schedule.lr_at(1.0, s, 900, schedule="cosine_restarts", cycles=3) for s in range(900)]
    assert lr[0] == pytest.approx(1.0)
    assert lr[300] == pytest.approx(1.0)
    assert lr[600] == pytest.approx(1.0)
    assert lr[150] == pytest.approx(0.5)
    assert lr[299] < 0.01
    # The run ends low, not on the jump back up to a fourth cycle.
    assert schedule.lr_at(1.0, 900, 900, schedule="cosine_restarts", cycles=3) < 1e-9


def test_one_restart_cycle_is_plain_cosine() -> None:
    for step in (0, 250, 600, 999):
        plain = schedule.lr_at(1e-4, step, 1000, schedule="cosine")
        restarts = schedule.lr_at(1e-4, step, 1000, schedule="cosine_restarts", cycles=1)
        assert restarts == pytest.approx(plain)


def test_warmup_ramps_before_the_schedule_starts() -> None:
    assert schedule.lr_at(1e-5, 0, 1000, schedule="cosine", warmup=100) == pytest.approx(1e-7)
    assert schedule.lr_at(1e-5, 100, 1000, schedule="cosine", warmup=100) == pytest.approx(1e-5)


def test_a_full_fine_tune_follows_its_schedule() -> None:
    torch = pytest.importorskip("torch")
    from inline_core.training import full_step

    weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    seen: list[float] = []

    class Spy(torch.optim.SGD):
        def step(self, closure=None):  # type: ignore[override]
            seen.append(self.param_groups[0]["lr"])
            return None

    stepper = full_step.FusedStepper(
        [("w", weight)],
        1.0,
        warmup=0,
        optimizer=lambda p, lr: Spy([p], lr=lr),
        steps=4,
        lr_schedule="cosine_restarts",
        cycles=2,
    )
    for _ in range(4):
        (weight.float() * 1.0).sum().backward()
        stepper.advance()
    stepper.close()
    assert seen == pytest.approx([1.0, 0.5, 1.0, 0.5], abs=1e-9)


def test_a_square_image_keeps_the_square_it_trained_at_before() -> None:
    assert buckets.bucket_for(2000, 2000, 1024) == (1024, 1024)


def test_a_tall_card_trains_tall_without_more_tokens_than_the_square() -> None:
    width, height = buckets.bucket_for(700, 1200, 1024)
    assert (width, height) == (768, 1344)
    assert width * height <= 1024 * 1024


@pytest.mark.parametrize("size", [(4000, 1000), (1000, 4000), (1920, 1080), (333, 777)])
def test_every_bucket_is_on_the_grid_capped_and_at_most_two_to_one(size: tuple[int, int]) -> None:
    for resolution in (512, 768, 1024, 1536):
        width, height = buckets.bucket_for(*size, resolution)
        assert width % buckets.MULTIPLE == 0 and height % buckets.MULTIPLE == 0
        assert width * height <= resolution * resolution
        assert max(width, height) / min(width, height) <= 2.0 + 1e-9


def test_fit_crops_only_the_overflow_of_the_longer_side() -> None:
    image_mod = pytest.importorskip("PIL.Image")
    # Left half red, right half blue: a centered crop of a wide image keeps both halves.
    img = image_mod.new("RGB", (1600, 800), (255, 0, 0))
    img.paste((0, 0, 255), (800, 0, 1600, 800))
    out = buckets.fit(img, (1024, 512))
    assert out.size == (1024, 512)
    assert out.getpixel((10, 256))[0] > 200
    assert out.getpixel((1013, 256))[2] > 200
    flipped = buckets.fit(img, (1024, 512), flip=True)
    assert flipped.getpixel((10, 256))[2] > 200


def test_precache_trains_each_image_at_its_own_bucket(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    image_mod = pytest.importorskip("PIL.Image")
    from inline_core.training import dataset as ds

    image_mod.new("RGB", (600, 1000), (10, 20, 30)).save(tmp_path / "0000.png")
    (tmp_path / "0000.txt").write_text("a tall card", encoding="utf-8")
    image_mod.new("RGB", (1000, 1000), (10, 20, 30)).save(tmp_path / "0001.png")
    tall = ds._to_tensor(image_mod.open(tmp_path / "0000.png"), 512, bucketed=True)  # pyright: ignore[reportPrivateUsage]
    square = ds._to_tensor(image_mod.open(tmp_path / "0001.png"), 512, bucketed=True)  # pyright: ignore[reportPrivateUsage]
    cropped = ds._to_tensor(image_mod.open(tmp_path / "0000.png"), 512)  # pyright: ignore[reportPrivateUsage]
    assert tuple(tall.shape) == (3, 640, 384)
    assert tuple(square.shape) == (3, 512, 512)
    assert tuple(cropped.shape) == (3, 512, 512)


def test_buckets_key_the_cache_only_when_on(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from inline_core.training import precache_store as store

    image_mod = pytest.importorskip("PIL.Image")
    image_mod.new("RGB", (64, 64)).save(tmp_path / "0000.png")
    square = {"resolution": 1024, "flip": False}
    assert store.fingerprint(str(tmp_path), "krea2", square) != store.fingerprint(
        str(tmp_path), "krea2", {**square, "buckets": True}
    )


def test_lora_defaults_keep_the_square_crop_and_a_constant_rate() -> None:
    from inline_core.studio import training_store as ts

    merged = ts.merged_hyperparams({})
    assert merged["aspectBuckets"] is False
    assert merged["lrSchedule"] == "constant"


def test_motion_loras_default_to_512px_and_a_3s_clip():
    from inline_core.studio import training_store as ts

    for arch in ("minimax-h3", "ltx-2-5"):
        merged = ts.merged_hyperparams({"arch": arch})
        assert (merged["resolution"], merged["clipSeconds"]) == (512, 3)
    assert ts.merged_hyperparams({"arch": "minimax-h3", "resolution": 768, "clipSeconds": 6})[
        "resolution"
    ] == 768
    assert ts.merged_hyperparams({"arch": "krea2"})["resolution"] == 1024
