"""The likeness settings: low-noise share, the named training adapter and the adapter EMA."""

from __future__ import annotations

from pathlib import Path

import pytest

from inline_core.studio.training_store import merged_hyperparams
from inline_core.training import arch as archs
from inline_core.training import likeness_defaults, models, noise_share


def test_a_share_maps_onto_the_logit_normal_mean_and_back() -> None:
    for share in (0.045, 0.16, 0.4):
        assert noise_share.share_of(noise_share.logit_mean(share)) == pytest.approx(share)
    # Ideogram's own mean at 1024 is the 4.5% the likeness review measured.
    assert noise_share.share_of(1.0 + 0.5 * 1.3862943611198906) == pytest.approx(0.045, abs=1e-3)


def test_no_share_keeps_the_model_default() -> None:
    assert noise_share.settings(archs.IDEOGRAM46, {}) is None
    assert noise_share.mean_at(archs.IDEOGRAM46, 1.69, 10, 100, None) == 0.0


def test_the_share_starts_partway_through_the_run() -> None:
    wanted = noise_share.settings(archs.IDEOGRAM46, {"lowNoiseShare": 0.4, "lowNoiseFrom": 0.3})
    assert wanted == (0.4, 0.3)
    assert noise_share.mean_at(archs.IDEOGRAM46, 1.69, 29, 100, wanted) == 0.0
    assert 1.69 + noise_share.mean_at(archs.IDEOGRAM46, 1.69, 30, 100, wanted) == pytest.approx(
        noise_share.logit_mean(0.4)
    )


def test_each_sampler_reports_its_own_share() -> None:
    # H3 and LTX at the video shift of 12 almost never train near a clean image.
    assert noise_share.default_share(archs.MINIMAX_H3, 12.0) == pytest.approx(0.0065, abs=5e-4)
    assert noise_share.default_share(archs.Z_IMAGE, 3.0) == pytest.approx(0.136, abs=1e-3)
    assert noise_share.default_share(archs.KREA2, 3.0) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("key", "shift"),
    [
        (archs.IDEOGRAM46, 1.69),
        (archs.MINIMAX_H3, 12.0),
        (archs.Z_IMAGE, 3.0),
        (archs.KREA2, 3.0),
        (archs.MOSS_IMAGE, 5.0),
    ],
)
def test_the_offset_gives_the_asked_share_through_the_real_sampler(key: str, shift: float) -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    mean = noise_share.extra_mean(key, shift, 0.16)
    sampler = archs.get(key).sigma
    low = sum(float(sampler("cpu", shift, mean)) < 0.5 for _ in range(20000)) / 20000
    assert low == pytest.approx(0.16, abs=0.01)


@pytest.mark.parametrize("share", [0.01, 0.9])
def test_a_share_outside_the_range_is_refused(share: float) -> None:
    with pytest.raises(RuntimeError, match="between"):
        noise_share.settings(archs.IDEOGRAM46, {"lowNoiseShare": share})


def test_a_share_on_an_arch_it_cannot_shape_is_refused() -> None:
    with pytest.raises(RuntimeError, match="not supported"):
        noise_share.settings("not-an-arch", {"lowNoiseShare": 0.3})


def test_the_adapter_resolves_inside_loras(tmp_path: Path) -> None:
    (tmp_path / "loras").mkdir()
    (tmp_path / "loras" / "assist.safetensors").write_bytes(b"x")
    found = models.training_adapter(str(tmp_path), archs.IDEOGRAM46, "assist.safetensors")
    assert found == str(tmp_path / "loras" / "assist.safetensors")
    assert models.training_adapter(str(tmp_path), archs.IDEOGRAM46, "  ") is None


@pytest.mark.parametrize(
    "name", ["../secret.safetensors", "/etc/passwd", "sub/a.safetensors", ".a.safetensors", "a.pt"]
)
def test_an_adapter_name_that_could_escape_loras_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(RuntimeError, match="filename in models/loras"):
        models.training_adapter(str(tmp_path), archs.IDEOGRAM46, name)


def test_a_missing_or_unsupported_adapter_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="is not in models/loras"):
        models.training_adapter(str(tmp_path), archs.IDEOGRAM46, "gone.safetensors")
    with pytest.raises(RuntimeError, match="not supported"):
        models.training_adapter(str(tmp_path), archs.Z_IMAGE, "a.safetensors")


def test_the_ema_averages_saves_the_average_and_restores_the_live_weights(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from inline_core.training.ema import LoraEma

    param = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    ema = LoraEma([param], 0.5)
    with ema.applied():
        assert param.tolist() == [0.0, 0.0]
    with torch.no_grad():
        param.fill_(2.0)
    ema.update()
    with torch.no_grad():
        param.fill_(4.0)
    ema.update()
    # Steps weighted 0.25 and 0.5, renormalised: (0.25 * 2 + 0.5 * 4) / 0.75.
    with ema.applied():
        assert param.float().tolist() == pytest.approx([10 / 3, 10 / 3], rel=1e-2)
    assert param.tolist() == [4.0, 4.0]

    ema.save(tmp_path)
    fresh = LoraEma([param], 0.5)
    assert fresh.load(tmp_path)
    assert fresh.steps == 2
    assert fresh.shadow[0].tolist() == ema.shadow[0].tolist()
    assert not LoraEma([param], 0.5).load(tmp_path / "none")


def test_an_early_ema_snapshot_is_not_diluted_by_the_untrained_start() -> None:
    torch = pytest.importorskip("torch")
    from inline_core.training.ema import LoraEma

    param = torch.nn.Parameter(torch.zeros(3))
    ema = LoraEma([param], 0.98)
    with torch.no_grad():
        param.fill_(1.0)
    for _ in range(50):
        ema.update()
    with ema.applied():
        assert param.tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_an_ideogram_lora_gets_the_measured_likeness_defaults() -> None:
    hp = likeness_defaults.apply(archs.IDEOGRAM46, {"rank": 16})
    assert hp["lowNoiseShare"] == 0.16
    assert hp["emaDecay"] == 0.98
    assert noise_share.settings(archs.IDEOGRAM46, hp) == (0.16, 0.0)


def test_an_explicit_zero_or_value_beats_the_default() -> None:
    hp = likeness_defaults.apply(archs.IDEOGRAM46, {"lowNoiseShare": 0, "emaDecay": 0.9})
    assert hp["lowNoiseShare"] == 0
    assert hp["emaDecay"] == 0.9
    assert noise_share.settings(archs.IDEOGRAM46, hp) is None


def test_other_archs_and_full_fine_tunes_are_untouched() -> None:
    assert likeness_defaults.apply(archs.Z_IMAGE, {"rank": 16}) == {"rank": 16}
    full = {"trainingType": "full"}
    assert likeness_defaults.apply(archs.IDEOGRAM46, full) == full


def test_the_stored_run_records_what_it_will_train_with() -> None:
    assert merged_hyperparams({"arch": "ideogram-4.6"})["lowNoiseShare"] == 0.16
    assert "lowNoiseShare" not in merged_hyperparams({"arch": "krea2"})
    assert "emaDecay" not in merged_hyperparams({"arch": "ideogram-4.6", "trainingType": "full"})


def test_ideogram_lora_trains_slower_with_aspect_buckets_by_default() -> None:
    from inline_core.studio import training_store

    hp = training_store.merged_hyperparams({"arch": "ideogram-4.6"})
    assert (hp["steps"], hp["learningRate"], hp["aspectBuckets"]) == (1200, 5e-5, True)
    typed = training_store.merged_hyperparams(
        {"arch": "ideogram-4.6", "steps": 900, "aspectBuckets": False}
    )
    assert (typed["steps"], typed["aspectBuckets"]) == (900, False)
    other = training_store.merged_hyperparams({"arch": "flux2"})
    assert (other["steps"], other["learningRate"], other["aspectBuckets"]) == (1500, 1e-4, False)


def test_lora_defaults_follow_the_base_mode():
    # Mirrors src/shared/loraDefaults.ts; the Studio's Adjust panel shows these numbers.
    turbo = merged_hyperparams({"arch": "krea2", "baseMode": "turbo_adapter"})
    assert (turbo["steps"], turbo["aspectBuckets"]) == (1000, True)
    assert merged_hyperparams({"arch": "krea2", "baseMode": "raw"})["steps"] == 1500
    assert merged_hyperparams({"arch": "z-image", "baseMode": "deturbo"})["steps"] == 1000
    assert merged_hyperparams({"arch": "z-image", "baseMode": "turbo_adapter"})["steps"] == 1500
    assert merged_hyperparams({"arch": "flux1", "baseMode": "raw"})["aspectBuckets"] is True
    assert merged_hyperparams({"arch": "flux1", "aspectBuckets": False})["aspectBuckets"] is False
