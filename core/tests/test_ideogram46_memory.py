"""Ideogram 4.6's low-VRAM paths: the compact forward, the memory plan and the tiled decode."""

from __future__ import annotations

import pytest

from inline_core.models.ideogram46 import memory

GB = 1024**3
#: The int8 ConvRot transformer and encoder, and the FLUX.2 VAE, as the files weigh.
INT8 = {"diffusion_bytes": int(9.6 * GB), "text_encoder_bytes": int(9.4 * GB)}
VAE = int(0.34 * GB)


def plan(budget_gb: float | None, *, offload: bool = False) -> memory.MemoryPlan:
    budget = int(budget_gb * GB) if budget_gb else None
    return memory.plan_memory(budget, **INT8, vae_bytes=VAE, offload=offload)


def test_a_large_card_keeps_everything_resident() -> None:
    assert plan(48).name == "resident"
    assert plan(24).name == "resident"
    assert plan(None).name == "resident"


def test_a_16gb_card_streams_the_encoder_past_the_resident_transformer() -> None:
    chosen = plan(16)
    assert (chosen.transformer, chosen.text_encoder, chosen.vae) == (
        memory.RESIDENT, memory.STREAM, memory.RESIDENT,
    )
    assert chosen.name == "staged"


def test_a_visiting_encoder_always_fits_beside_what_stays_resident() -> None:
    for budget_gb in (8, 12, 16, 20, 24, 32, 48):
        chosen = plan(budget_gb)
        if chosen.text_encoder != memory.VISIT:
            continue
        parked = (INT8["diffusion_bytes"] if chosen.transformer == memory.RESIDENT else 0) + (
            VAE if chosen.vae == memory.RESIDENT else 0
        )
        need = parked + INT8["text_encoder_bytes"] + memory.ENCODER_ACTIVATION_BYTES
        assert need <= budget_gb * GB - memory.HEADROOM_BYTES


def test_a_small_card_streams_the_transformer_and_parks_the_rest() -> None:
    chosen = plan(12)
    assert chosen.transformer == memory.STREAM
    assert chosen.vae == memory.VISIT
    assert chosen.name == "streamed"
    assert plan(8).text_encoder == memory.STREAM


def test_the_policy_asking_for_offload_never_gets_a_resident_plan() -> None:
    chosen = plan(48, offload=True)
    assert chosen.name != "resident"
    assert chosen.transformer == memory.VISIT


torch = pytest.importorskip("torch")

from ideogram46_fixtures import inputs, tiny_model  # noqa: E402

from inline_core.models.ideogram46 import decode, forward  # noqa: E402
from inline_core.models.ideogram46.vendor.constants import LLM_TOKEN_INDICATOR  # noqa: E402


@pytest.mark.parametrize("refs", [0, 2])
def test_the_compact_forward_matches_the_vendored_one(refs: int) -> None:
    model = tiny_model()
    call = inputs(refs=refs)
    with torch.no_grad():
        expected = model(**call)
        text = call["indicator"][0] == LLM_TOKEN_INDICATOR
        start = int(call["indicator"].shape[1]) - 4
        cond = forward.prepare(
            model,
            features=[call["llm_features"][0][text]],
            ref_latents=call["ref_latents"],
            position_ids=call["position_ids"],
            segment_ids=call["segment_ids"],
            indicator=call["indicator"],
            image_start=start,
        )
        got = forward.velocity(model, cond, call["x"][:, start:], call["t"])
    torch.testing.assert_close(got, expected[:, start:], atol=1e-5, rtol=1e-5)


def test_feature_rows_that_miss_the_text_positions_are_refused() -> None:
    model = tiny_model()
    call = inputs()
    with pytest.raises(ValueError, match="text feature rows"):
        forward.prepare(
            model,
            features=[call["llm_features"][0][:1]],
            ref_latents=call["ref_latents"],
            position_ids=call["position_ids"],
            segment_ids=call["segment_ids"],
            indicator=call["indicator"],
            image_start=int(call["indicator"].shape[1]) - 4,
        )


def _pointwise_decoder(latents: torch.Tensor) -> torch.Tensor:
    """No spatial context, so a tiled decode must reproduce the whole one exactly."""
    rgb = latents[:, :3] * 0.5 + latents[:, 3:6] * 0.25
    return torch.nn.functional.interpolate(rgb, scale_factor=8, mode="nearest")


def test_a_tiled_decode_equals_the_whole_one_and_keeps_its_size() -> None:
    latents = torch.randn(1, 32, 200, 230)
    tiled = decode.decode(_pointwise_decoder, latents)
    assert tiled.shape == (1, 3, 1600, 1840)
    torch.testing.assert_close(tiled, _pointwise_decoder(latents))


def test_a_small_latent_decodes_in_one_pass() -> None:
    calls: list[tuple[int, ...]] = []

    def counting(latents: torch.Tensor) -> torch.Tensor:
        calls.append(tuple(latents.shape))
        return _pointwise_decoder(latents)

    decode.decode(counting, torch.randn(1, 32, 128, 128))
    assert calls == [(1, 32, 128, 128)]
