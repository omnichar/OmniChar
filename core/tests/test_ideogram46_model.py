"""Ideogram 4.6 loading, LoRA folding and packing on a tiny CPU model."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from ideogram46_fixtures import TINY, inputs, tiny_model, write_checkpoint  # noqa: E402

from inline_core.graph.loader_runners import LoraRef  # noqa: E402
from inline_core.models.ideogram46 import load, lora_keys, packing  # noqa: E402
from inline_core.models.ideogram46.vendor.constants import (  # noqa: E402
    IMAGE_POSITION_OFFSET,
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
)


@pytest.mark.parametrize("split", [False, True])
def test_either_layout_loads_to_the_same_model(tmp_path: Path, split: bool) -> None:
    reference = tiny_model()
    path = write_checkpoint(reference, tmp_path / "ideogram.safetensors", split=split)
    loaded = load.build_transformer(str(path), torch.float32)
    call = inputs()
    with torch.no_grad():
        assert torch.allclose(loaded(**call), reference(**call), atol=1e-5)


def test_the_rotary_table_stays_fp32_after_a_bf16_load(tmp_path: Path) -> None:
    path = write_checkpoint(tiny_model(), tmp_path / "ideogram.safetensors")
    loaded = load.build_transformer(str(path), torch.bfloat16)
    assert loaded.rotary_emb.inv_freq.dtype == torch.float32
    assert loaded.layers[0].attention.qkv.weight.dtype == torch.bfloat16


def test_a_diffusers_lora_folds_onto_the_fused_projection(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    reference = tiny_model()
    path = write_checkpoint(reference, tmp_path / "ideogram.safetensors")
    rank, width = 4, TINY["emb_dim"]
    torch.manual_seed(3)
    adapter: dict[str, torch.Tensor] = {}
    for part in ("to_q", "to_k", "to_v", "to_out.0"):
        stem = f"transformer.layers.0.attention.{part}"
        adapter[f"{stem}.lora_A.weight"] = torch.randn(rank, width) * 0.1
        adapter[f"{stem}.lora_B.weight"] = torch.randn(width, rank) * 0.1
        adapter[f"{stem}.alpha"] = torch.tensor(2.0)
    lora = tmp_path / "lora.safetensors"
    save_file(adapter, str(lora))
    fused = load.build_transformer(
        str(path), torch.float32, loras=(LoraRef(file=str(lora), strength=1.0),)
    )
    scale = 2.0 / rank
    deltas = [
        adapter[f"transformer.layers.0.attention.{p}.lora_B.weight"]
        @ adapter[f"transformer.layers.0.attention.{p}.lora_A.weight"] * scale
        for p in ("to_q", "to_k", "to_v")
    ]
    expected = reference.layers[0].attention.qkv.weight + torch.cat(deltas, dim=0)
    assert torch.allclose(fused.layers[0].attention.qkv.weight, expected, atol=1e-5)
    out_delta = (
        adapter["transformer.layers.0.attention.to_out.0.lora_B.weight"]
        @ adapter["transformer.layers.0.attention.to_out.0.lora_A.weight"] * scale
    )
    assert torch.allclose(
        fused.layers[0].attention.o.weight, reference.layers[0].attention.o.weight + out_delta,
        atol=1e-5,
    )


def test_a_fused_adapter_passes_through_untouched() -> None:
    state = {"layers.0.attention.qkv.lora_A.weight": torch.zeros(2, 8)}
    assert lora_keys.adapt(state) is state


def test_the_packed_layout_matches_the_reference_pipeline() -> None:
    ids = torch.arange(5)
    ref = torch.randn(4 + 6, 512)
    packed = packing.pack([ids], [(ref, [(2, 2), (2, 3)])], 2, 3, 512, "cpu")
    assert packed.cond_len == 5 + 10
    indicator = packed.indicator[0].tolist()
    assert indicator[:5] == [LLM_TOKEN_INDICATOR] * 5
    assert indicator[5:15] == [INPUT_IMAGE_LATENT_INDICATOR] * 10
    assert indicator[15:] == [OUTPUT_IMAGE_INDICATOR] * 6
    # References continue right after the text; each block skips one vision_start position.
    assert packed.position_ids[0, 5].tolist() == [5, 5, 5]
    assert packed.position_ids[0, 9].tolist() == [8, 8, 8]
    assert packed.position_ids[0, 15].tolist() == [IMAGE_POSITION_OFFSET] * 3
    assert torch.equal(packed.ref_latents[0, 5:15], ref)


def test_left_padding_aligns_a_batch_on_its_image_tokens() -> None:
    packed = packing.pack(
        [torch.arange(2), torch.arange(4)], [(None, ()), (None, ())], 1, 1, 512, "cpu"
    )
    assert packed.cond_len == 4
    assert packed.segment_ids[0].tolist() == [-1, -1, 1, 1, 1]
    assert packed.indicator[0, 4].item() == OUTPUT_IMAGE_INDICATOR


def test_image_tokens_round_trip_through_the_decoder_layout() -> None:
    codec = packing.LatentCodec("cpu")
    z = torch.randn(1, packing.AE_CHANNELS, 8, 12)
    tokens, (gh, gw) = codec.image_tokens(z)
    assert tokens.shape == (1, 4 * 6, 128)
    assert torch.allclose(codec.unpatch(tokens, gh, gw), z, atol=1e-5)
    ref, grid = codec.reference_tokens(z)
    assert ref.shape == (2 * 3, 512) and grid == (2, 3)
