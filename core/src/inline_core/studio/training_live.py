"""What a running training run looks like right now: loss curve, log tail, speed and peak VRAM."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

#: Points kept on the loss curve; past this every other one is dropped, so a long run stays light.
LOSS_POINTS = 600
LOG_LINES = 200


@dataclass
class LiveRun:
    loss: list[tuple[int, float]] = field(default_factory=lambda: [])
    log: deque[str] = field(default_factory=lambda: deque(maxlen=LOG_LINES))
    peak_vram_gb: float | None = None
    started_at: float | None = None
    started_step: int = 0
    last_step: int = 0
    stride: int = 1

    def on_progress(self, step: int, loss: float | None, vram: float | None) -> None:
        if self.started_at is None and step > 0:
            self.started_at, self.started_step = time.monotonic(), step
        self.last_step = step
        if isinstance(vram, int | float):
            self.peak_vram_gb = max(self.peak_vram_gb or 0.0, float(vram))
        if loss is None or step % self.stride:
            return
        self.loss.append((step, round(float(loss), 5)))
        if len(self.loss) > LOSS_POINTS:
            self.loss, self.stride = self.loss[::2], self.stride * 2

    def on_log(self, line: str) -> None:
        self.log.append(line[:500])

    def view(self) -> dict[str, Any]:
        done = self.last_step - self.started_step
        elapsed = time.monotonic() - self.started_at if self.started_at is not None else 0.0
        return {
            "loss": [list(point) for point in self.loss],
            "log": list(self.log),
            "peakVramGb": self.peak_vram_gb,
            "secPerStep": round(elapsed / done, 3) if done > 0 else None,
        }
