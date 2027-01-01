"""Qwen-Image 2.1 LoRA training: the flow convention, the shift, the forward and edit pairs."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("diffusers")
Image = pytest.importorskip("PIL.Image")

from inline_core.training import arch as archs  # noqa: E402
from inline_core.training import qwenimage21  # noqa: E402
from tests.qwen21_fixtures import TINY, tiny_model  # noqa: E402

ARCH = archs.get(archs.QWEN21)


def test_one_euler_step_on_the_target_lands_on_the_clean_latent() -> None:
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler,
    )

    clean, noise = torch.randn(4), torch.randn(4)
    sigma = torch.tensor(0.25)
    noisy = (1 - sigma) * clean + sigma * noise
    scheduler: object = FlowMatchEulerDiscreteScheduler()
    scheduler.set_timesteps(sigmas=[0.25], device="cpu")  # type: ignore[attr-defined]
    stepped = scheduler.step(  # type: ignore[attr-defined]
        ARCH.target(clean, noise), scheduler.timesteps[0], noisy, return_dict=False  # type: ignore[attr-defined]
    )[0]
    assert torch.allclose(stepped, clean, atol=1e-5)
    # The pipeline hands the transformer t / 1000, which is the noise fraction itself.
    assert float(ARCH.timestep(sigma)) == pytest.approx(0.25)


def test_the_static_shift_is_the_schedulers_exponential_shift() -> None:
    shift = qwenimage21.shift_at(1024)
    mu = math.log(shift)
    assert mu == pytest.approx(0.69355, abs=1e-4)
    u = torch.tensor(0.4)
    # diffusers' exponential time shift: e^mu / (e^mu + (1/u - 1)).
    expected = math.exp(mu) / (math.exp(mu) + (1 / 0.4 - 1))
    assert float(shift * u / (1 + (shift - 1) * u)) == pytest.approx(expected)
    assert qwenimage21.shift_at(512) < shift < qwenimage21.shift_at(2048)
    assert qwenimage21.snap_resolution(1000) == 992


def test_the_targets_are_the_seven_block_linears_and_export_as_diffusers_names() -> None:
    assert set(ARCH.target_modules) == {
        "to_q", "to_k", "to_v", "to_out.0", "img_mlp.proj", "img_mlp.gate_layer", "img_mlp.out",
    }
    assert archs.QWEN21 in archs.ARCHS


def _item(text: int, ref: bool) -> dict[str, object]:
    item: dict[str, object] = {
        "embed": torch.randn(text, TINY["context_in_dim"]),
        "slots": torch.zeros(text, dtype=torch.bool),
    }
    if ref:
        slots = torch.zeros(text + 1, dtype=torch.bool)
        slots[2] = True
        item |= {
            "embed": torch.randn(text + 1, TINY["context_in_dim"]),
            "slots": slots,
            "ref": torch.randn(4, TINY["in_channels"]),
            "ref_shape": torch.tensor([2, 2]),
        }
    return item


@pytest.mark.parametrize("with_reference", [False, True])
def test_the_forward_returns_one_velocity_per_target_token(with_reference: bool) -> None:
    model = tiny_model()
    noisy = torch.randn(TINY["in_channels"], 2, 4)
    out = qwenimage21.forward(model, noisy, torch.tensor(0.3), _item(5, with_reference))
    assert out.shape == noisy.shape
    out.sum().backward()


def test_caption_dropout_with_an_empty_reference_still_runs() -> None:
    item = _item(3, False) | {
        "ref": torch.zeros(0, TINY["in_channels"]), "ref_shape": torch.zeros(2, dtype=torch.long),
    }
    out = qwenimage21.forward(tiny_model(), torch.randn(64, 2, 2), torch.tensor(0.5), item)
    assert out.shape == (64, 2, 2)


def test_peft_attaches_to_every_targeted_block_linear() -> None:
    from peft import LoraConfig, inject_adapter_in_model

    model = tiny_model()
    adapted = inject_adapter_in_model(
        LoraConfig(r=4, lora_alpha=4, target_modules=ARCH.target_modules), model
    )
    names = {n.rsplit(".lora_A", 1)[0] for n, _ in adapted.named_parameters() if ".lora_A" in n}
    assert len(names) == TINY["num_layers"] * 7
    assert not any(n.startswith(("txt_in", "img_in", "proj_out")) for n in names)


def test_edit_mode_refuses_a_target_without_its_before_image(tmp_path: Path) -> None:
    Image.new("RGB", (8, 8)).save(tmp_path / "0001.png")
    with pytest.raises(RuntimeError, match="before image"):
        qwenimage21.precache(
            str(tmp_path), str(tmp_path), "cpu", torch.float32, 512, False, False,
            mode=qwenimage21.EDIT_MODE,
        )


def test_a_qwen_lora_carries_the_licence_notice() -> None:
    from inline_core.models.qwenimage21.requirements import NOTICE
    from inline_core.training import trainer

    assert trainer._licence(archs.QWEN21) == {"modelspec.license": NOTICE}  # pyright: ignore[reportPrivateUsage]


def test_an_out_of_memory_error_points_at_resolution_and_the_int8_base() -> None:
    from inline_core.training.__main__ import _message_for  # pyright: ignore[reportPrivateUsage]

    class OutOfMemoryError(Exception):
        pass

    manifest = {"arch": archs.QWEN21, "hyperparams": {"resolution": 1024}}
    message = _message_for(OutOfMemoryError(), manifest)
    assert "Try 512" in message and "int8 base" in message
