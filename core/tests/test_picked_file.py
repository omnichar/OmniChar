"""A dropdown pick names a file under its category or is refused; it is never quietly replaced."""

from __future__ import annotations

from pathlib import Path

import pytest

from inline_core.errors import ComponentError
from inline_core.models.requirements import picked_file, resolves


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("INLINE_MODELS_DIR", str(tmp_path))
    (tmp_path / "diffusion_models").mkdir()
    (tmp_path / "diffusion_models" / "tuned.safetensors").write_bytes(b"x")
    return tmp_path


def test_nothing_picked_defers_to_the_default(models: Path) -> None:
    assert picked_file("diffusion_models", "") is None
    assert picked_file("diffusion_models", None) is None


def test_a_present_pick_is_returned(models: Path) -> None:
    assert picked_file("diffusion_models", "tuned.safetensors") == (
        models / "diffusion_models" / "tuned.safetensors"
    )


def test_a_symlink_placed_in_the_folder_is_honoured(
    models: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    elsewhere = tmp_path_factory.mktemp("elsewhere") / "big.safetensors"
    elsewhere.write_bytes(b"x")
    (models / "diffusion_models" / "linked.safetensors").symlink_to(elsewhere)
    assert picked_file("diffusion_models", "linked.safetensors") is not None


def test_a_missing_pick_is_an_error_not_a_fallback(models: Path) -> None:
    with pytest.raises(ComponentError, match="gone.safetensors"):
        picked_file("diffusion_models", "gone.safetensors")


@pytest.mark.parametrize(
    "name", ["../secret.safetensors", "/etc/passwd", "a/../../x", "C:\\x.safetensors", "..\\x"]
)
def test_a_pick_cannot_leave_its_category(models: Path, name: str) -> None:
    with pytest.raises(ComponentError):
        picked_file("diffusion_models", name)


def test_the_popup_counts_a_stale_pick_as_missing(models: Path) -> None:
    assert resolves(lambda: picked_file("diffusion_models", "gone.safetensors")) is False
    assert resolves(lambda: picked_file("diffusion_models", "tuned.safetensors")) is True


@pytest.mark.parametrize(
    ("module", "call"),
    [
        ("moss", lambda r: r.resolve_diffusion({"model": "gone.safetensors"})),
        ("ideogram46", lambda r: r.resolve_diffusion({"model": "gone.safetensors"})),
        ("krea2", lambda r: r.resolve_diffusion("raw", {"model": "gone.safetensors"})),
    ],
)
def test_each_fine_tunable_node_refuses_a_missing_pick(
    models: Path, module: str, call: object
) -> None:
    import importlib

    reqs = importlib.import_module(f"inline_core.models.{module}.requirements")
    (models / "diffusion_models" / f"{module}_default.safetensors").write_bytes(b"x")
    with pytest.raises(ComponentError, match="gone.safetensors"):
        call(reqs)  # type: ignore[operator]
