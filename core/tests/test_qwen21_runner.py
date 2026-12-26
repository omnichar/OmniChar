"""The Qwen-Image 2.1 node: its descriptor, step defaults, prompt template and a tiny CPU render."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from PIL import Image  # noqa: E402

from inline_core.graph.schema import PortKind  # noqa: E402
from inline_core.models.qwenimage21 import pipeline as qp  # noqa: E402
from inline_core.models.qwenimage21 import sizes  # noqa: E402
from inline_core.models.qwenimage21.runner import (  # noqa: E402
    QWEN_IMAGE_21,
    resolve_steps,
    resolve_turbo,
)
from tests.qwen21_fixtures import TINY, tiny_model  # noqa: E402

#: The release scheduler config, so the test needs no fetched assets.
_SCHEDULER = {
    "base_image_seq_len": 256, "base_shift": 0.5, "max_image_seq_len": 8192, "max_shift": 0.9,
    "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": 0.02,
    "time_shift_type": "exponential", "use_dynamic_shifting": True,
}


def _scheduler() -> Any:
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler,
    )

    cls: Any = FlowMatchEulerDiscreteScheduler
    return cls.from_config(_SCHEDULER)


def _vae() -> Any:
    from inline_core.models.qwenimage21.vendor.autoencoder_kl_qwenimage21 import (
        AutoencoderKLQwenImage21,
    )

    torch.manual_seed(0)
    return AutoencoderKLQwenImage21(
        base_dim=16, decoder_base_dim=16, z_dim=64, dim_mult=[1, 2, 4, 8, 8], in_channels=4,
        out_channels=4, latents_mean=[0.0] * 64, latents_std=[1.0] * 64,
        temperal_downsample=[False, True, True, True],
    ).eval()


def _pipeline() -> qp.QwenImage21Pipeline:
    return qp.QwenImage21Pipeline(
        transformer=tiny_model(), text_encoder=None, processor=None, vae=_vae(),
        dtype=torch.float32, vae_dtype=torch.float32, device="cpu", scheduler=_scheduler(),
    )


def test_the_node_takes_an_ordered_reference_list_and_a_lora() -> None:
    ports = {p.id: p for p in QWEN_IMAGE_21.inputs}
    assert ports["image"].kind is PortKind.IMAGE_LIST and not ports["image"].required
    assert ports["lora"].kind is PortKind.LORA
    params = {p.key: p for p in QWEN_IMAGE_21.params}
    assert params["width"].step == sizes.GRID and params["cfg"].default == 1.0
    assert params["steps"].default == 0


def test_steps_default_to_the_builds_own_schedule() -> None:
    assert resolve_steps(0, turbo=False) == 40
    assert resolve_steps(12, turbo=False) == 12
    # The release pipeline ignores a step count on turbo; its saved schedule is the only one tested.
    assert resolve_steps(12, turbo=True) == 8


def test_an_explicit_schedule_beats_the_file_name() -> None:
    turbo_file, base_file = "qwen_image_2.1_turbo_bf16.safetensors", "my_finetune.safetensors"
    assert resolve_turbo("auto", turbo_file) and not resolve_turbo("auto", base_file)
    assert resolve_turbo("turbo", base_file)
    assert not resolve_turbo("base", turbo_file)


def test_the_template_numbers_one_slot_per_reference() -> None:
    text = qp.template("a red door", 2)
    assert text.count("<|image_pad|>") == 2
    assert text.index("<image1>") < text.index("<image2>") < text.index("a red door")
    assert qp.SYSTEM_PROMPT in text
    assert "<|image_pad|>" not in qp.template("a red door", 0)


def test_the_shift_is_linear_in_tokens_between_the_release_bounds() -> None:
    config = _scheduler().config
    assert qp.calculate_shift(256, config) == pytest.approx(0.5)
    assert qp.calculate_shift(8192, config) == pytest.approx(0.9)
    assert qp.calculate_shift(4096, config) == pytest.approx(0.69355, abs=1e-4)


def test_the_target_slots_follow_the_encoder_slots() -> None:
    slots = qp.target_slots(torch.tensor([False, True, False]), 16)
    assert slots.tolist() == [[False, True, False, True, True, True, True]]


def test_the_target_slots_stay_on_the_slots_device() -> None:
    # Training moves cached slots to the GPU; the appended rows must follow, not stay on the CPU.
    slots = qp.target_slots(torch.zeros(3, dtype=torch.bool, device="meta"), 16)
    assert slots.device.type == "meta"


def test_a_text_to_image_render_comes_out_at_the_asked_size() -> None:
    cond = qp.Conditioning(embeds=torch.randn(7, TINY["context_in_dim"]),
                           image_slots=torch.zeros(7, dtype=torch.bool))
    image = _pipeline()(conditioning=cond, negative=cond, cfg=2.0, width=320, height=256,
                        steps=2, seed=1)
    assert image.size == (320, 256)


def test_an_edit_puts_the_reference_in_front_of_the_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sizes, "REFERENCE_SIDE", 256)
    tokens = (256 // sizes.VAE_SCALE) ** 2 // qp.TOKENS_PER_SLOT
    slots = torch.zeros(5 + tokens + 3, dtype=torch.bool)
    slots[5:5 + tokens] = True
    embeds = torch.randn(len(slots), TINY["context_in_dim"])
    cond = qp.Conditioning(embeds=embeds, image_slots=slots)
    ref = Image.new("RGB", (256, 256), (200, 10, 10))
    image = _pipeline()(conditioning=cond, references=[ref], width=256, height=320, steps=2, seed=1)
    assert image.size == (256, 320)


def test_turbo_samples_its_saved_sigmas_unshifted() -> None:
    cond = qp.Conditioning(embeds=torch.randn(7, TINY["context_in_dim"]),
                           image_slots=torch.zeros(7, dtype=torch.bool))
    seen: list[int] = []
    pipe = _pipeline()
    pipe(conditioning=cond, width=256, height=256, steps=40, seed=1, turbo=True,
         step_callback=lambda done, total: seen.append(total))
    assert seen == [8] * 8
    # The base schedule is untouched by a turbo call: still dynamic shift with a 0.02 terminal.
    assert pipe.scheduler.config.use_dynamic_shifting
    turbo = type(pipe.scheduler).from_config(pipe.scheduler.config, use_dynamic_shifting=False,
                                             shift_terminal=None)
    turbo.set_timesteps(8, sigmas=list(qp.TURBO_SIGMAS))
    assert turbo.sigmas[:-1].tolist() == pytest.approx(list(qp.TURBO_SIGMAS), abs=1e-6)


def test_the_same_seed_renders_the_same_image() -> None:
    cond = qp.Conditioning(embeds=torch.randn(7, TINY["context_in_dim"]),
                           image_slots=torch.zeros(7, dtype=torch.bool))
    pipe = _pipeline()
    first = pipe(conditioning=cond, width=256, height=256, steps=2, seed=3)
    again = pipe(conditioning=cond, width=256, height=256, steps=2, seed=3)
    assert first.tobytes() == again.tobytes()
