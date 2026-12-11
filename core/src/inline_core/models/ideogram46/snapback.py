"""Ideogram's snapback: restore the pixels an edit did not change, ported off OpenCV onto scipy."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0

_RGB_TO_XYZ = np.array(
    [
        [0.412453, 0.357580, 0.180423],
        [0.212671, 0.715160, 0.072169],
        [0.019334, 0.119193, 0.950227],
    ],
    np.float32,
)
_XYZ_TO_RGB = np.linalg.inv(_RGB_TO_XYZ).astype(np.float32)
#: OpenCV's D65 white, so the shade match lands where the reference implementation's does.
_WHITE = np.array([0.950456, 1.0, 1.088754], np.float32)
_EPS = 0.008856


def diff_snapback(
    output: Image.Image,
    reference: Image.Image,
    *,
    change_thr: float = CHANGE_THRESHOLD,
    blur: float = BLUR,
    feather: float = FEATHER,
) -> Image.Image:
    import scipy.ndimage  # pyright: ignore[reportMissingTypeStubs]

    ndimage: Any = scipy.ndimage

    out = np.asarray(output.convert("RGB"), np.float32)
    ref_img = reference.convert("RGB")
    if ref_img.size != output.size:
        ref_img = ref_img.resize(output.size, Image.Resampling.LANCZOS)
    ref = np.asarray(ref_img, np.float32)

    diff: NDArray[Any] = np.abs(out - ref).mean(-1)
    if blur > 0:
        diff = np.asarray(ndimage.gaussian_filter(diff, blur, mode="mirror"))
    core: NDArray[np.bool_] = np.asarray(diff >= change_thr, dtype=bool)
    if not core.any():
        return Image.fromarray(ref.astype(np.uint8))

    alpha: NDArray[Any]
    if feather > 0:
        dist = np.asarray(ndimage.distance_transform_edt(~core), np.float32)
        alpha = np.clip(1.0 - dist / feather, 0.0, 1.0)
        alpha = alpha * alpha * (3 - 2 * alpha)
    else:
        alpha = core.astype(np.float32)

    radius = max(round(feather), 1)
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = (xx * xx + yy * yy) <= radius * radius
    dilated: NDArray[np.bool_] = np.asarray(ndimage.binary_dilation(core, structure=disk), bool)
    ring = dilated & ~core
    if ring.sum() > 50:
        out_lab = _to_lab(out.astype(np.uint8))
        ref_lab = _to_lab(ref.astype(np.uint8))
        for channel in range(3):
            out_lab[..., channel] += float(
                ref_lab[..., channel][ring].mean() - out_lab[..., channel][ring].mean()
            )
        out = _from_lab(out_lab).astype(np.float32)

    weight = alpha[..., None]
    blended = ref * (1 - weight) + out * weight
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))


def _to_lab(rgb_uint8: NDArray[Any]) -> NDArray[Any]:
    rgb = rgb_uint8.astype(np.float32) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _RGB_TO_XYZ.T / _WHITE
    f = np.where(xyz > _EPS, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    lum = np.where(xyz[..., 1] > _EPS, 116.0 * f[..., 1] - 16.0, 903.3 * xyz[..., 1])
    lab = [lum, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])]
    return np.stack(lab, axis=-1).astype(np.float32)


def _from_lab(lab: NDArray[Any]) -> NDArray[Any]:
    fy = (lab[..., 0] + 16.0) / 116.0
    f = np.stack([fy + lab[..., 1] / 500.0, fy, fy - lab[..., 2] / 200.0], axis=-1)
    cubed = f**3
    xyz = np.where(cubed > _EPS, cubed, (f - 16.0 / 116.0) / 7.787) * _WHITE
    lin = np.clip(xyz @ _XYZ_TO_RGB.T, 0.0, None)
    rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.asarray((rgb.clip(0, 1) * 255).round().astype(np.uint8))
