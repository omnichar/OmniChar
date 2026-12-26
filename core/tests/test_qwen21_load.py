"""Qwen-Image 2.1 checkpoints load onto the vendored model: fused SwiGLU split, int8 kept int8."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from inline_core.device.policy import Quantization  # noqa: E402
from inline_core.errors import ComponentError  # noqa: E402
from inline_core.graph.loader_runners import LoraRef  # noqa: E402
from inline_core.models.int8_linear import ComfyInt8Linear  # noqa: E402
from inline_core.models.qwenimage21 import convert, lora_keys  # noqa: E402
from inline_core.models.qwenimage21.load import build_transformer  # noqa: E402
from tests.qwen21_fixtures import TINY, headers, run, tiny_model, write_comfy  # noqa: E402


def _bf16(model: object) -> object:
    """The model as a bf16 file stores it; the timestep table is computed, so it stays fp32."""
    from inline_core.models.qwenimage21.vendor.transformer_qwenimage21 import (
        QwenImage21TemporalTimesteps,
    )

    out: object = model.to(torch.bfloat16).float()  # type: ignore[attr-defined]
    out.time_text_embed.time_proj = QwenImage21TemporalTimesteps(timestep_dim=256)  # type: ignore[attr-defined]
    return out


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def test_the_released_file_names_every_model_tensor_and_nothing_else() -> None:
    from inline_core.models.qwenimage21.vendor.transformer_qwenimage21 import (
        QwenImage21Transformer2DModel,
    )

    shapes = headers()["dit_bf16"]
    geometry = convert.geometry(shapes)
    # The fixture keeps block 0 of 32; the rest is the released file's top level as shipped.
    assert geometry.config() | {"num_layers": 32} == {
        "num_layers": 32, "num_attention_heads": 32, "attention_head_dim": 128,
        "in_channels": 64, "out_channels": 64, "context_in_dim": 4096, "mlp_ratio": 3,
    }
    with torch.device("meta"):
        model = QwenImage21Transformer2DModel(**geometry.config())
    want = {k: list(v.shape) for k, v in model.state_dict().items() if "freqs" not in k}
    index = convert.source_index(shapes)
    assert set(index) == set(want)
    for name, (key, _part, parts) in index.items():
        rows = shapes[key][0] // parts
        assert [rows, *shapes[key][1:]] == want[name], name


def test_the_int8_build_is_recognised_and_its_comfy_extras_dropped() -> None:
    dtypes = headers()["dit_int8_dtypes"]
    assert convert.is_qwen21(dtypes)
    assert dtypes["transformer_blocks.0.img_mlp.gate_up.weight"] == "I8"
    assert convert.target_names("transformer_blocks.0.attn.to_q.comfy_quant") == []
    assert convert.target_names("transformer_blocks.3.attn.comfy_attention.config") == []
    assert convert.target_names("model.diffusion_model.transformer_blocks.0.img_mlp.gate_up."
                                "weight_scale") == [
        "transformer_blocks.0.img_mlp.gate_layer.weight_scale",
        "transformer_blocks.0.img_mlp.proj.weight_scale",
    ]


def test_the_comfy_vae_maps_one_to_one_onto_the_diffusers_vae() -> None:
    fixture = headers()
    comfy, diffusers = fixture["vae_comfy"], fixture["vae_diffusers"]
    assert convert.is_comfy_vae(comfy) and convert.is_diffusers_vae(diffusers)
    mapped = {convert.vae_key(k): convert.vae_shape(v) for k, v in comfy.items()}
    assert mapped == diffusers


def test_an_unexpected_vae_tensor_is_an_error_not_a_skip() -> None:
    with pytest.raises(ComponentError, match="Unexpected tensor"):
        convert.vae_key("decoder.middle.0.residual.9.weight")


def test_geometry_is_read_from_a_written_checkpoint(tmp_path: Path) -> None:
    from inline_core.models.checkpoint import CheckpointReader

    path = write_comfy(tiny_model(), tmp_path / "qwen_image_2.1_bf16.safetensors", int8=False)
    assert convert.geometry(CheckpointReader(path).shapes()).config() == TINY


def test_a_bf16_file_loads_exactly(tmp_path: Path) -> None:
    model = tiny_model()
    path = write_comfy(model, tmp_path / "qwen_image_2.1_bf16.safetensors", int8=False)
    loaded = build_transformer(str(path), torch.float32)
    expected = _bf16(model)
    assert torch.allclose(run(loaded), run(expected), atol=1e-5)


def test_an_int8_file_runs_as_stored(tmp_path: Path) -> None:
    model = tiny_model()
    path = write_comfy(model, tmp_path / "qwen_image_2.1_int8_convrot.safetensors", int8=True)
    loaded = build_transformer(str(path), torch.float32)
    int8 = [n for n, m in loaded.named_modules() if isinstance(m, ComfyInt8Linear)]
    # gate_up splits into the two Linears LoRAs address, each with its rows' scales.
    assert len(int8) == TINY["num_layers"] * 7
    assert "transformer_blocks.0.img_mlp.gate_layer" in int8
    assert _cosine(run(loaded), run(_bf16(model))) > 0.99


def test_a_bf16_file_can_be_stored_as_convrot_int8(tmp_path: Path) -> None:
    model = tiny_model()
    path = write_comfy(model, tmp_path / "qwen_image_2.1_bf16.safetensors", int8=False)
    loaded = build_transformer(str(path), torch.float32, Quantization.NONE, convrot_int8=True)
    assert isinstance(loaded.get_submodule("transformer_blocks.1.img_mlp.out"), ComfyInt8Linear)
    assert _cosine(run(loaded), run(_bf16(model))) > 0.99


def test_a_comfy_named_lora_on_the_fused_mlp_lands_on_both_halves(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    model = tiny_model()
    path = write_comfy(model, tmp_path / "qwen_image_2.1_bf16.safetensors", int8=False)
    lora = tmp_path / "style.safetensors"
    fused = "diffusion_model.transformer_blocks.0.img_mlp.gate_up"
    mlp = TINY["attention_head_dim"] * TINY["num_attention_heads"] * TINY["mlp_ratio"]
    save_file(
        {
            f"{fused}.lora_A.weight": torch.randn(4, 256),
            f"{fused}.lora_B.weight": torch.randn(2 * mlp, 4),
        },
        str(lora),
    )
    plain = build_transformer(str(path), torch.float32)
    stack = (LoraRef(file=str(lora), strength=1.0),)
    adapted = build_transformer(str(path), torch.float32, loras=stack)
    for half in ("gate_layer", "proj"):
        name = f"transformer_blocks.0.img_mlp.{half}.weight"
        assert not torch.equal(plain.get_parameter(name), adapted.get_parameter(name)), half


def test_the_lora_split_keeps_gate_rows_first() -> None:
    up = torch.arange(8.0).reshape(8, 1)
    down = torch.ones(1, 3)
    out = lora_keys.adapt({
        "transformer.transformer_blocks.2.img_mlp.gate_up.lora_A.weight": down,
        "transformer.transformer_blocks.2.img_mlp.gate_up.lora_B.weight": up,
        "transformer.transformer_blocks.2.img_mlp.gate_up.alpha": torch.tensor(4.0),
        "transformer.transformer_blocks.2.attn.to_q.lora_A.weight": down,
    })
    gate = out["transformer_blocks.2.img_mlp.gate_layer.lora_B.weight"]
    assert gate.flatten().tolist() == [0, 1, 2, 3]
    proj = out["transformer_blocks.2.img_mlp.proj.lora_B.weight"]
    assert proj.flatten().tolist() == [4, 5, 6, 7]
    assert torch.equal(out["transformer_blocks.2.img_mlp.proj.lora_A.weight"], down)
    assert float(out["transformer_blocks.2.img_mlp.gate_layer.alpha"]) == 4.0
    assert "transformer.transformer_blocks.2.attn.to_q.lora_A.weight" in out
    split = {"transformer_blocks.0.img_mlp.proj.lora_A.weight": down}
    assert lora_keys.adapt(split) is split


def test_a_file_that_is_not_qwen_21_is_refused(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    path = tmp_path / "other.safetensors"
    save_file({"double_blocks.0.img_attn.qkv.weight": torch.zeros(4, 4)}, str(path))
    with pytest.raises(ComponentError, match="not a Qwen-Image 2.1"):
        build_transformer(str(path), torch.float32)


def test_an_fp8_layer_is_refused_before_anything_loads() -> None:
    with pytest.raises(ComponentError, match="F8_E4M3"):
        convert.check_loadable({"transformer_blocks.0.attn.to_q.weight": "F8_E4M3"}, [])
