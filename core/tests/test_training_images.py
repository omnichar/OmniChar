"""A phone photo stored sideways with an EXIF rotation trains the way it is shown."""

from pathlib import Path

from PIL import Image

from inline_core.training.images import open_upright


def test_exif_rotation_is_applied(tmp_path: Path) -> None:
    path = tmp_path / "phone.jpg"
    exif = Image.Exif()
    exif[274] = 6  # Rotated 90 degrees: stored landscape, shown portrait.
    Image.new("RGB", (40, 20), "white").save(path, exif=exif)
    assert open_upright(path).size == (20, 40)


def test_upright_photo_is_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "plain.png"
    Image.new("RGB", (40, 20), "white").save(path)
    assert open_upright(path).size == (40, 20)
