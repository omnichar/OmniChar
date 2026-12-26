"""The share of training steps near the clean image, where faces and fine detail are learned."""

from __future__ import annotations

from math import log
from statistics import NormalDist
from typing import Any

from . import arch as archs

#: Archs whose ``shift`` is the logit-normal mean itself: ``sigmoid(shift + N(0, 1))``.
LOGIT_NORMAL_ARCHS = frozenset({archs.IDEOGRAM46})
#: Archs that push ``sigmoid(N(0, 1))`` through the static shift ``s*u / (1 + (s-1)*u)``.
SHIFTED_ARCHS = frozenset({archs.Z_IMAGE, archs.MINIMAX_H3, archs.LTX25, archs.QWEN21})
#: Archs that sample ``sigmoid(N(0, 1))`` unshifted and apply their shift only at inference.
UNSHIFTED_ARCHS = frozenset({archs.KREA2, archs.FLUX1, archs.FLUX2, archs.MOSS_IMAGE})
SUPPORTED_ARCHS = LOGIT_NORMAL_ARCHS | SHIFTED_ARCHS | UNSHIFTED_ARCHS
#: Outside this the run is all composition or all polish, neither of which trains a subject.
SHARE_RANGE = (0.02, 0.6)


def _form(arch: str, shift: float) -> tuple[float, float]:
    """``(static shift, base mean)`` of the arch's sampler, so every arch reads as one formula."""
    if arch in LOGIT_NORMAL_ARCHS:
        return 1.0, shift
    if arch in SHIFTED_ARCHS:
        return max(shift, 1e-6), 0.0
    return 1.0, 0.0


def logit_mean(share: float) -> float:
    """The logit-normal mean that puts ``share`` of steps below noise 0.5, unshifted."""
    return -NormalDist().inv_cdf(share)


def share_of(mean: float) -> float:
    """The share of steps below noise 0.5 at a logit-normal mean, unshifted."""
    return NormalDist().cdf(-mean)


def default_share(arch: str, shift: float) -> float:
    """The share of steps below noise 0.5 the arch's own sampler gives, for logs and the UI."""
    static, base = _form(arch, shift)
    # sigma < 0.5 exactly when u < 1 / (s + 1), whose logit is -ln(s).
    return share_of(base + log(static))


def extra_mean(arch: str, shift: float, share: float) -> float:
    """The offset to the sampler's logit-normal mean that puts ``share`` of steps below 0.5."""
    static, base = _form(arch, shift)
    return logit_mean(share) - log(static) - base


def settings(arch: str, hp: dict[str, Any]) -> tuple[float, float] | None:
    """``(share, from_fraction)`` when the run asks for a share, refused where it cannot apply."""
    raw = hp.get("lowNoiseShare")
    if raw in (None, "", 0):
        return None
    share = float(raw)
    if arch not in SUPPORTED_ARCHS:
        raise RuntimeError(f"Low-noise share is not supported for {arch} yet.")
    low, high = SHARE_RANGE
    if not low <= share <= high:
        raise RuntimeError(f"Low-noise share must be between {low} and {high}.")
    start = min(1.0, max(0.0, float(hp.get("lowNoiseFrom") or 0.0)))
    return share, start


def mean_at(
    arch: str, shift: float, step: int, steps: int, wanted: tuple[float, float] | None
) -> float:
    """No offset until ``from`` of the run has passed, then the one the asked share needs."""
    if wanted is None:
        return 0.0
    share, start = wanted
    return 0.0 if step < start * steps else extra_mean(arch, shift, share)
