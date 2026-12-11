"""Ideogram 4.6 file resolution, size rules and checkpoint planning - pure logic, no torch."""

from __future__ import annotations

from pathlib import Path

import pytest

reqs = pytest.importorskip("inline_core.models.ideogram46.requirements")
convert = pytest.importorskip("inline_core.models.ideogram46.convert")
sizes = pytest.importorskip("inline_core.models.ideogram46.sizes")
from inline_core.errors import ComponentError  # noqa: E402


def _models_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = tmp_path / "models"
    for category in ("diffusion_models", "vae", "text_encoders"):
        (root / category).mkdir(parents=True)
    monkeypatch.setenv("INLINE_MODELS_DIR", str(root))
    for var in (
        "INLINE_IDEOGRAM46_MODEL", "INLINE_IDEOGRAM46_VAE", "INLINE_IDEOGRAM46_TEXT_ENCODER"
    ):
        monkeypatch.delenv(var, raising=False)
    return root


def _write(root: Path, category: str, name: str) -> Path:
    path = root / category / name
    path.write_bytes(b"")
    return path


def test_the_recommended_files_resolve_and_the_popup_sees_them(monkeypatch, tmp_path) -> None:
    root = _models_root(monkeypatch, tmp_path)
    assert all(not c.present for c in reqs.ideogram_requirements())
    dit = _write(root, "diffusion_models", reqs.DIFFUSION_FILE)
    te = _write(root, "text_encoders", reqs.TEXT_ENCODER_FILE)
    vae = _write(root, "vae", reqs.VAE_FILE)
    assert (reqs.resolve_diffusion(), reqs.resolve_text_encoder(), reqs.resolve_vae()) == (
        dit, te, vae
    )
    rows = reqs.ideogram_requirements()
    assert all(c.present for c in rows)
    assert {c.repo for c in rows} == {reqs.COMFY_REPO}


def test_a_dropdown_pick_cannot_escape_its_category(monkeypatch, tmp_path) -> None:
    root = _models_root(monkeypatch, tmp_path)
    (tmp_path / "secret.safetensors").write_bytes(b"")
    _write(root, "diffusion_models", reqs.DIFFUSION_BF16)
    assert reqs.resolve_diffusion({"model": "../../secret.safetensors"}) == (
        root / "diffusion_models" / reqs.DIFFUSION_FILES[1]
    )


def test_another_familys_files_are_never_a_fallback(monkeypatch, tmp_path) -> None:
    root = _models_root(monkeypatch, tmp_path)
    _write(root, "diffusion_models", "moss_image_sft_bf16.safetensors")
    assert reqs.resolve_diffusion() is None
    assert reqs.foreign_model_message("moss_image_sft_bf16.safetensors")
    assert reqs.foreign_model_message("ideogram_4.6_bf16.safetensors") is None


def test_training_rows_name_the_build_the_base_mode_trains(monkeypatch, tmp_path) -> None:
    _models_root(monkeypatch, tmp_path)
    rows = reqs.training_requirements("int8")
    assert rows[0].filename == reqs.DIFFUSION_FILE
    assert reqs.training_requirements("nonsense")[0].filename == reqs.DIFFUSION_BF16
    assert {c.id for c in rows} == {"diffusion", "text_encoder", "vae"}


def test_the_licence_notice_is_the_exact_text_the_agreement_requires() -> None:
    assert reqs.NOTICE.startswith("Ideogram 4.6 is provided under and subject to the Ideogram")
    assert reqs.NOTICE.endswith("All rights reserved. Copyright © Ideogram, Inc.")


def _shapes(layers: int = 2, split: bool = False) -> dict[str, list[int]]:
    shapes = {
        "input_proj.weight": [4608, 128],
        "ref_latent_proj.weight": [4608, 512],
        "reference_latent_indicator.weight": [2, 4608],
        "llm_cond_proj.weight": [4608, 53248],
        "adaln_proj.weight": [512, 4608],
    }
    for i in range(layers):
        shapes[f"layers.{i}.attention.norm_q.weight"] = [256]
        shapes[f"layers.{i}.feed_forward.w1.weight"] = [12288, 4608]
        if split:
            for part in ("to_q", "to_k", "to_v"):
                shapes[f"layers.{i}.attention.{part}.weight"] = [4608, 4608]
            shapes[f"layers.{i}.attention.to_out.0.weight"] = [4608, 4608]
        else:
            shapes[f"layers.{i}.attention.qkv.weight"] = [13824, 4608]
            shapes[f"layers.{i}.attention.o.weight"] = [4608, 4608]
    return shapes


def test_geometry_comes_from_the_checkpoint() -> None:
    geometry = convert.geometry({f"model.diffusion_model.{k}": v for k, v in _shapes(34).items()})
    assert geometry.config() == {
        "emb_dim": 4608, "num_layers": 34, "num_heads": 18, "intermediate_size": 12288,
        "adanln_dim": 512, "in_channels": 128, "ref_in_channels": 512, "llm_features_dim": 53248,
    }
    assert convert.is_ideogram46(_shapes())
    assert not convert.is_ideogram46(["shared_block_modulation.weight"])


def test_split_attention_maps_onto_the_fused_projection_in_q_k_v_order() -> None:
    index = convert.source_index(f"transformer.{k}" for k in _shapes(1, split=True))
    assert index["layers.0.attention.qkv.weight"] == [
        f"transformer.layers.0.attention.{p}.weight" for p in ("to_q", "to_k", "to_v")
    ]
    out = index["layers.0.attention.o.weight"]
    assert out == ["transformer.layers.0.attention.to_out.0.weight"]


def test_comfys_attention_opt_in_and_markers_are_not_model_tensors() -> None:
    keys = ["layers.0.attention.comfy_attention.config", "layers.0.attention.qkv.comfy_quant"]
    assert convert.source_index(keys) == {}
    with pytest.raises(ComponentError, match="F8_E4M3"):
        convert.check_loadable({"layers.0.attention.qkv.weight": "F8_E4M3"}, [])


def test_outputs_snap_down_onto_the_16px_grid_and_references_onto_32() -> None:
    assert sizes.snap_output(1023, 777) == (1008, 768)
    assert sizes.snap_output(10, 10) == (256, 256)
    assert sizes.snap_reference((1000, 700)) == (992, 672)
    # Over the 16 MP cap a reference is scaled down first, keeping its aspect.
    w, h = sizes.snap_reference((8192, 4096))
    assert w * h <= sizes.LIMITS.max_reference_pixels and abs(w / h - 2) < 0.02


def test_unsupported_sizes_are_refused_with_the_rule() -> None:
    with pytest.raises(ComponentError, match="6:1"):
        sizes.check_size("The output image", 4096, 256)
    with pytest.raises(ComponentError, match="at most 20,480"):
        sizes.check_references([(4096, 4096)] * 2)
