"""Ideogram 4.6 LoRA training: the noise convention, the packed forward, and edit-pair discovery."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
Image = pytest.importorskip("PIL.Image")

from ideogram46_fixtures import TINY, tiny_model  # noqa: E402

from inline_core.training import arch as archs  # noqa: E402
from inline_core.training import dataset as ds  # noqa: E402
from inline_core.training import ideogram46  # noqa: E402


def test_the_convention_is_diffusers_trainer_for_ideogram() -> None:
    arch = archs.get(archs.IDEOGRAM46)
    clean, noise = torch.ones(3), torch.zeros(3)
    sigma = torch.tensor(0.25)
    # x_t = (1 - s) clean + s noise; the model runs at t = 1 - s and predicts clean - noise.
    assert float(arch.timestep(sigma)) == pytest.approx(0.75)
    assert torch.equal(arch.target(clean, noise), clean - noise)
    assert set(arch.target_modules) == {
        "attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3",
    }
    assert archs.target_modules(arch, "attention") == ["attention.qkv", "attention.o"]


def test_the_sampled_time_is_the_euler_samplers_direction() -> None:
    from inline_core.models.ideogram46.vendor.scheduler import LogitNormalSchedule

    # The sampler starts near t=0 and ends near t=1, so t=1 is data, as the target assumes.
    schedule = LogitNormalSchedule(mean=1.25, std=2.25)
    start = float(schedule(torch.tensor([1.0])))
    end = float(schedule(torch.tensor([0.0])))
    assert start < 0.01 and end > 0.99


def test_the_noise_mean_shifts_with_resolution_as_the_reference_trainer_does() -> None:
    assert ideogram46.logit_mean(512) == pytest.approx(1.0)
    assert ideogram46.logit_mean(1024) == pytest.approx(1.0 + 0.5 * math.log(4.0))
    assert ideogram46.snap_resolution(1000) == 992


@pytest.mark.parametrize("with_reference", [False, True])
def test_the_forward_returns_one_velocity_per_image_token(with_reference: bool) -> None:
    model = tiny_model()
    item = {
        "embed": torch.randn(5, TINY["llm_features_dim"]),
        "grid": torch.tensor([2, 3]),
    }
    if with_reference:
        item["ref"] = torch.randn(4, TINY["ref_in_channels"])
        item["ref_grids"] = torch.tensor([[2, 2]])
    noisy = torch.randn(6, TINY["in_channels"])
    out = ideogram46.forward(model, noisy, torch.tensor(0.3), item)
    assert out.shape == noisy.shape
    out.sum().backward()


def test_caption_dropout_drops_the_reference_too() -> None:
    model = tiny_model()
    empty = {
        "embed": torch.randn(3, TINY["llm_features_dim"]),
        "ref": torch.zeros(0, 512),
        "ref_grids": torch.zeros(0, 2, dtype=torch.long),
        "grid": torch.tensor([1, 2]),
    }
    out = ideogram46.forward(model, torch.randn(2, 128), torch.tensor(0.5), empty)
    assert out.shape == (2, 128)


def test_peft_attaches_to_every_targeted_block_linear() -> None:
    from peft import LoraConfig, inject_adapter_in_model

    model = tiny_model()
    targets = archs.get(archs.IDEOGRAM46).target_modules
    config = LoraConfig(r=4, lora_alpha=4, target_modules=targets)
    inject_adapter_in_model(config, model)
    adapted = {n.rsplit(".lora_A", 1)[0] for n, _ in model.named_parameters() if ".lora_A" in n}
    assert len(adapted) == TINY["num_layers"] * 5
    assert not any(n.startswith(("input_proj", "final_layer", "llm_cond")) for n in adapted)


def test_edit_pairs_are_found_beside_their_targets(tmp_path: Path) -> None:
    for name in ("0001.png", "0001.ref.png", "0002.jpg", "0003_reference.png", "0003.png"):
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    (tmp_path / "0001.txt").write_text("make it night")
    triples = {t.target.name: t for t in ds.image_triples(tmp_path)}
    assert set(triples) == {"0001.png", "0002.jpg", "0003.png"}
    assert triples["0001.png"].reference == tmp_path / "0001.ref.png"
    assert triples["0001.png"].caption == "make it night"
    assert triples["0002.jpg"].reference is None
    assert triples["0003.png"].reference == tmp_path / "0003_reference.png"


def test_edit_mode_refuses_a_target_without_its_before_image(tmp_path: Path) -> None:
    Image.new("RGB", (8, 8)).save(tmp_path / "0001.png")
    with pytest.raises(RuntimeError, match="before image"):
        ideogram46.precache(
            str(tmp_path), str(tmp_path), "cpu", torch.float32, 512, False, False,
            mode=ideogram46.EDIT_MODE,
        )


def test_an_ideogram_lora_carries_the_licence_notice() -> None:
    from inline_core.models.ideogram46.requirements import NOTICE
    from inline_core.training import trainer

    assert trainer._licence(archs.IDEOGRAM46) == {"modelspec.license": NOTICE}  # pyright: ignore[reportPrivateUsage]
    assert trainer._licence(archs.FLUX2) == {}  # pyright: ignore[reportPrivateUsage]


def test_an_out_of_memory_error_on_ideogram_points_at_resolution_and_the_int8_base() -> None:
    from inline_core.training.__main__ import _message_for  # pyright: ignore[reportPrivateUsage]

    class OutOfMemoryError(Exception):
        pass

    manifest = {"arch": archs.IDEOGRAM46, "hyperparams": {"resolution": 768}}
    message = _message_for(OutOfMemoryError(), manifest)
    assert "Try 512" in message
    assert "int8 base" in message


def test_the_swap_plan_sizes_a_base_by_what_it_becomes_on_the_card() -> None:
    from inline_core.training.blockswap import resident_bytes as _resident_bytes

    bf16, int8_file = 18_600_000_000, 9_600_000_000
    assert _resident_bytes(bf16, int8=False) == bf16
    assert _resident_bytes(bf16, int8=True) == bf16 // 2
    assert _resident_bytes(int8_file, int8=False) == int8_file
    assert _resident_bytes(int8_file, int8=True) == int8_file
