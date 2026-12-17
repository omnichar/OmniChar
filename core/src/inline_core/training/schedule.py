"""Learning-rate schedules as a pure function of the step, so a resume lands on the same rate."""

from __future__ import annotations

import math

CONSTANT = "constant"
COSINE = "cosine"
COSINE_RESTARTS = "cosine_restarts"
SCHEDULES = (CONSTANT, COSINE, COSINE_RESTARTS)


def lr_at(
    base: float,
    step: int,
    steps: int,
    *,
    schedule: str = CONSTANT,
    cycles: int = 1,
    warmup: int = 0,
) -> float:
    """The rate for 0-based ``step`` of ``steps``; an unknown schedule reads as constant."""
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    if schedule not in (COSINE, COSINE_RESTARTS):
        return base
    span = max(1, steps - max(0, warmup))
    progress = min(1.0, max(0.0, (step - max(0, warmup)) / span))
    if schedule == COSINE_RESTARTS:
        # The last step of the run is the bottom of the last cycle, not the top of a new one.
        progress = 1.0 if progress >= 1.0 else (progress * max(1, cycles)) % 1.0
    return base * 0.5 * (1.0 + math.cos(math.pi * progress))
