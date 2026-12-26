"""Qwen-Image 2.1 file resolution, size rules and step defaults - pure logic, no torch."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

reqs = pytest.importorskip("inline_core.models.qwenimage21.requirements")
sizes = pytest.importorskip("inline_core.models.qwenimage21.sizes")
from inline_core.errors import ComponentError  # noqa: E402


def _models_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = tmp_path / "models"
    for category in ("diffusion_models", "vae", "text_encoders"):
        (root / category).mkdir(parents=True)
    monkeypatch.setenv("INLINE_MODELS_DIR", str(root))
    for var in ("INLINE_QWEN21_MODEL", "INLINE_QWEN21_VAE", "INLINE_QWEN21_TEXT_ENCODER"):
        monkeypatch.delenv(var, raising=False)
    return root


def _write(root: Path, category: str, name: str) -> Path:
    path = root / category / name
    path.write_bytes(b"")
    return path


def test_the_recommended_files_resolve_and_the_popup_sees_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = _models_root(monkeypatch, tmp_path)
    assert all(not c.present for c in reqs.qwen21_requirements())
    dit = _write(root, "diffusion_models", reqs.DIFFUSION_FILE)
    te = _write(root, "text_encoders", reqs.TEXT_ENCODER_FILE)
    vae = _write(root, "vae", reqs.VAE_FILE)
    assert (reqs.resolve_diffusion(), reqs.resolve_text_encoder(), reqs.resolve_vae()) == (
        dit, te, vae
    )
    rows = {c.id: c for c in reqs.qwen21_requirements()}
    assert all(rows[k].present for k in ("diffusion", "text_encoder", "vae"))
    assert rows["turbo"].optional and not rows["turbo"].present
    assert {c.repo for c in rows.values()} == {reqs.COMFY_REPO}


def test_ideograms_encoder_file_is_shared_rather_than_downloaded_twice() -> None:
    from inline_core.models.ideogram46 import requirements as ideogram

    assert reqs.TEXT_ENCODER_FILE == ideogram.TEXT_ENCODER_FILE


def test_a_dropdown_pick_cannot_escape_its_category(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = _models_root(monkeypatch, tmp_path)
    (tmp_path / "secret.safetensors").write_bytes(b"")
    _write(root, "diffusion_models", reqs.DIFFUSION_BF16)
    with pytest.raises(ComponentError):
        reqs.resolve_diffusion({"model": "../../secret.safetensors"})


def test_turbo_is_picked_only_on_purpose(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = _models_root(monkeypatch, tmp_path)
    _write(root, "diffusion_models", reqs.TURBO_FILE)
    assert reqs.resolve_diffusion() is None
    assert reqs.resolve_diffusion({"model": reqs.TURBO_FILE}) == root / "diffusion_models" / (
        reqs.TURBO_FILE
    )


def test_another_familys_files_are_never_a_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = _models_root(monkeypatch, tmp_path)
    _write(root, "diffusion_models", "qwen_image_bf16.safetensors")
    assert reqs.resolve_diffusion() is None
    message = reqs.foreign_model_message("qwen_image_bf16.safetensors") or ""
    assert "original Qwen-Image" in message
    assert reqs.foreign_model_message("ideogram_4.6_bf16.safetensors")
    assert reqs.foreign_model_message(reqs.DIFFUSION_BF16) is None


def test_the_training_base_row_follows_the_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _models_root(monkeypatch, tmp_path)
    assert reqs.training_requirements("int8")[0].filename == reqs.DIFFUSION_FILE
    assert reqs.training_requirements("bf16")[0].filename == reqs.DIFFUSION_BF16
    assert reqs.training_requirements("nonsense")[0].filename == reqs.DIFFUSION_BF16
    assert reqs.TURBO_FILE not in reqs.TRAINING_BASES.values()
    rows = reqs.training_requirements("bf16")
    assert [c.id for c in rows] == ["diffusion", "text_encoder", "vae"]


def test_the_notice_names_the_licence_and_the_attribution() -> None:
    assert "Qwen RESEARCH LICENSE" in reqs.NOTICE and "Built with Qwen" in reqs.NOTICE


@pytest.mark.parametrize(
    ("size", "expected"),
    [((1000, 1000), (992, 992)), ((100, 4000), (256, 4000)), ((1537, 2753), (1536, 2752))],
)
def test_an_output_snaps_down_onto_the_32px_grid(
    size: tuple[int, int], expected: tuple[int, int]
) -> None:
    assert sizes.snap_output(*size) == expected


def test_a_reference_is_sized_to_one_megapixel_at_its_own_aspect() -> None:
    assert sizes.at_area((512, 512)) == (1024, 1024)
    width, height = sizes.at_area((1600, 900))
    assert width % 32 == 0 and height % 32 == 0
    assert abs(width * height - 1024 * 1024) < 0.05 * 1024 * 1024
    assert width / height == pytest.approx(16 / 9, rel=0.03)


def test_an_edit_follows_the_last_reference_unless_told_not_to() -> None:
    refs = [SimpleNamespace(size=(512, 512)), SimpleNamespace(size=(900, 1600))]
    plan = sizes.plan_size({"width": 1024, "height": 1024}, refs)
    assert plan.height > plan.width
    fixed = sizes.plan_size({"width": 1024, "height": 768, "match_reference": False}, refs)
    assert (fixed.width, fixed.height) == (1024, 768)


def test_more_references_than_the_model_takes_are_refused() -> None:
    refs = [SimpleNamespace(size=(512, 512))] * (sizes.MAX_REFERENCES + 1)
    with pytest.raises(ComponentError, match="at most 10"):
        sizes.reference_sizes(refs)


def test_a_size_outside_the_models_range_is_refused() -> None:
    sizes.check_size("Output", 2752, 1536)
    for width, height in ((128, 1024), (4096, 1024), (8192, 8192)):
        with pytest.raises(ComponentError):
            sizes.check_size("Output", width, height)
