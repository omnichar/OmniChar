"""A running average of the adapter's weights, which saved files are written from."""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from pathlib import Path
from typing import Any

FILE = "ema.safetensors"
_STEPS = "steps"


class LoraEma:
    """An fp32 shadow per trainable tensor; bf16 would round away a 0.98 decay's small steps."""

    def __init__(self, params: list[Any], decay: float) -> None:
        if not 0.0 < decay < 1.0:
            raise RuntimeError("EMA decay must be between 0 and 1.")
        self.decay = decay
        self.params = params
        # Zero start, bias-corrected at save, so an early snapshot is not diluted by the start.
        self.shadow = [p.detach().float().clone().zero_() for p in params]
        self.steps = 0

    def update(self) -> None:
        import torch

        with torch.no_grad():
            for shadow, param in zip(self.shadow, self.params, strict=True):
                shadow.lerp_(param.detach().float(), 1.0 - self.decay)
        self.steps += 1

    @contextlib.contextmanager
    def applied(self) -> Generator[None]:
        """The averaged weights in place for a save, the live ones back afterwards."""
        import torch

        if self.steps == 0:
            yield
            return
        scale = 1.0 / (1.0 - self.decay**self.steps)
        live = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            for shadow, param in zip(self.shadow, self.params, strict=True):
                param.copy_((shadow * scale).to(param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for saved, param in zip(live, self.params, strict=True):
                    param.copy_(saved)

    def save(self, folder: Path) -> None:
        import torch
        from safetensors.torch import save_file

        state = {str(i): t.cpu().contiguous() for i, t in enumerate(self.shadow)}
        state[_STEPS] = torch.tensor([self.steps], dtype=torch.int64)
        save_file(state, str(folder / FILE))

    def load(self, folder: Path) -> bool:
        """Resume the average; a checkpoint from before EMA was on starts a fresh one."""
        from safetensors.torch import load_file

        path = folder / FILE
        if not path.is_file():
            return False
        state = load_file(str(path))
        steps = state.pop(_STEPS, None)
        if steps is None or len(state) != len(self.shadow):
            raise RuntimeError("The checkpoint's EMA does not match this adapter's shape.")
        for i, shadow in enumerate(self.shadow):
            shadow.copy_(state[str(i)])
        self.steps = int(steps.item())
        return True


def averaged(ema: LoraEma | None) -> contextlib.AbstractContextManager[None]:
    return ema.applied() if ema is not None else contextlib.nullcontext()
