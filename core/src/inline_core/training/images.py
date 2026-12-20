"""Opening a training photo the way it is shown, not the way the sensor stored it."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def open_upright(path: str | Path) -> Any:
    """The image with its EXIF orientation applied; a phone photo otherwise trains sideways."""
    from PIL import Image, ImageOps

    image = Image.open(path)
    return ImageOps.exif_transpose(image) or image
