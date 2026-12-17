"""The full fine-tune step: which weights train, the fused optimizer, and exact checkpoints."""

from __future__ import annotations

import json
import random
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import arch as archs
from . import full_vram, schedule

if TYPE_CHECKING:
    import torch

Named = list[tuple[str, "torch.nn.Parameter"]]

MODEL_FILE = "model.safetensors"
_STATE_FILES = (MODEL_FILE, "optimizer.pt", "rng.pt", "step.json")
DEFAULT_WARMUP = 100
DEFAULT_MAX_GRAD_NORM = 1.0
_OTHER_WEIGHTS = "This checkpoint trained other weights; discard it or match its scope."

#: Where each arch's repeated blocks live; scope "blocks" trains their Linear weights alone.
BLOCK_PREFIXES: dict[str, tuple[str, ...]] = {
    archs.KREA2: ("transformer_blocks.", "text_fusion."),
    archs.MOSS_IMAGE: ("layers.",),
    archs.IDEOGRAM46: ("layers.",),
}


def select_trainable(transformer: torch.nn.Module, arch: str, scope: str) -> Named:
    """Mark the weights a scope trains and freeze the rest; returns them by name."""
    if scope not in full_vram.SCOPES:
        raise RuntimeError(f"Unknown fine-tune scope {scope!r}.")
    prefixes = BLOCK_PREFIXES[arch]
    chosen: Named = []
    for name, param in transformer.named_parameters():
        wanted = param.is_floating_point() and (
            scope == "all" or (name.startswith(prefixes) and param.ndim >= 2)
        )
        param.requires_grad_(wanted)
        if wanted:
            chosen.append((name, param))
    if not chosen:
        raise RuntimeError(f"Scope {scope!r} leaves nothing to train on this model.")
    return chosen


def stochastic_round_(target: torch.Tensor, value: torch.Tensor) -> None:
    """Write fp32 ``value`` into ``target``, rounding to bf16 at random so small updates survive."""
    import torch

    if target.dtype != torch.bfloat16:
        target.copy_(value)
        return
    bits = value.detach().float().contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=bits.device)
    target.copy_(((bits + noise) & -65536).view(torch.float32))


def make_optimizer(param: torch.nn.Parameter, lr: float) -> torch.optim.Optimizer:
    try:
        import bitsandbytes as bnb

        if param.is_cuda:
            return bnb.optim.AdamW8bit([param], lr=lr, weight_decay=0.01)
    except Exception:  # noqa: BLE001 - bitsandbytes is optional; fall back to torch AdamW
        pass
    import torch

    return torch.optim.AdamW([param], lr=lr, weight_decay=0.01)


def warmup_lr(base: float, step: int, warmup: int) -> float:
    return schedule.lr_at(base, step, step + 1, warmup=warmup)


class FusedStepper:
    """One optimizer per weight, stepped from that weight's post-accumulate-grad hook."""

    def __init__(
        self,
        named: Named,
        lr: float,
        warmup: int = DEFAULT_WARMUP,
        max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
        optimizer: Callable[[torch.nn.Parameter, float], torch.optim.Optimizer] = make_optimizer,
        *,
        steps: int = 0,
        lr_schedule: str = schedule.CONSTANT,
        cycles: int = 1,
    ) -> None:
        self.lr, self.warmup, self.max_grad_norm = lr, warmup, max_grad_norm
        self.steps, self.lr_schedule, self.cycles = steps, lr_schedule, cycles
        self.step_index = 0
        #: Off between accumulation boundaries, so the grad keeps accumulating instead of stepping.
        self.stepping = True
        self.named = named
        self.optimizers = {name: optimizer(param, lr) for name, param in named}
        self._by_param = {id(param): name for name, param in named}
        # Stepped in backward so each grad frees on arrival: a full grad set costs a weights copy.
        self._handles = [p.register_post_accumulate_grad_hook(self._step) for _, p in named]

    def _step(self, param: torch.Tensor) -> None:
        if not self.stepping or param.grad is None:
            return
        import torch

        grad = param.grad.float()
        if self.max_grad_norm > 0:
            # Per weight: a global norm exists only once backward ends, when the grads are gone.
            norm = torch.linalg.vector_norm(grad)
            grad = grad * torch.clamp(self.max_grad_norm / (norm + 1e-6), max=1.0)
        optimizer = self.optimizers[self._by_param[id(param)]]
        for group in optimizer.param_groups:
            group["lr"] = schedule.lr_at(
                self.lr, self.step_index, self.steps, schedule=self.lr_schedule,
                cycles=self.cycles, warmup=self.warmup,
            )
        weight = param.data
        param.data = weight.float()
        param.grad = grad
        optimizer.step()
        stochastic_round_(weight, param.data)
        param.data = weight
        param.grad = None

    def advance(self) -> None:
        self.step_index += 1

    def state_dict(self) -> dict[str, Any]:
        optimizers = {name: o.state_dict() for name, o in self.optimizers.items()}
        return {"step": self.step_index, "optimizers": optimizers}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        saved: dict[str, Any] = state["optimizers"]
        if set(saved) != set(self.optimizers):
            raise RuntimeError(_OTHER_WEIGHTS)
        for name, param in self.named:
            weight = param.data
            # An optimizer casts loaded state to its parameter's dtype; fp32 keeps moments exact.
            param.data = weight.float()
            self.optimizers[name].load_state_dict(saved[name])
            param.data = weight
        self.step_index = int(state["step"])

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()


def save_checkpoint(ckpt_dir: Path, stepper: FusedStepper, step: int) -> None:
    """The trained weights, optimizer, RNG and step; the previous checkpoint is kept beside it."""
    import torch
    from safetensors.torch import save_file

    staging = ckpt_dir / ".next"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    weights = {name: p.detach().to("cpu").contiguous() for name, p in stepper.named}
    save_file(weights, str(staging / MODEL_FILE))
    torch.save(stepper.state_dict(), staging / "optimizer.pt")
    rng: dict[str, Any] = {"cpu": torch.get_rng_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state()
    torch.save(rng, staging / "rng.pt")
    (staging / "step.json").write_text(json.dumps({"step": step}), encoding="utf-8")
    previous = ckpt_dir / "previous"
    shutil.rmtree(previous, ignore_errors=True)
    previous.mkdir()
    for name in _STATE_FILES:
        if (ckpt_dir / name).exists():
            (ckpt_dir / name).replace(previous / name)
    for name in _STATE_FILES:
        (staging / name).replace(ckpt_dir / name)
    staging.rmdir()


def load_checkpoint(resume_from: Path, stepper: FusedStepper) -> int:
    """Restore a full checkpoint exactly; refuses one written for other weights."""
    import torch
    from safetensors.torch import load_file

    saved = load_file(str(resume_from / MODEL_FILE))
    if set(saved) != {name for name, _ in stepper.named}:
        raise RuntimeError(_OTHER_WEIGHTS)
    with torch.no_grad():
        for name, param in stepper.named:
            if tuple(saved[name].shape) != tuple(param.shape):
                raise RuntimeError(f"{name} changed shape since this checkpoint was written.")
            param.copy_(saved[name])
    # weights_only: a resume state can come from another machine, and a full unpickle runs code.
    stepper.load_state_dict(torch.load(resume_from / "optimizer.pt", weights_only=True))
    rng = torch.load(resume_from / "rng.pt", weights_only=True)
    torch.set_rng_state(rng["cpu"])
    if "python" in rng:
        random.setstate(_python_state(rng["python"]))
    if torch.cuda.is_available() and "cuda" in rng:
        torch.cuda.set_rng_state(rng["cuda"])
    step = json.loads((resume_from / "step.json").read_text(encoding="utf-8"))["step"]
    return int(step)


def _python_state(raw: Any) -> Any:
    """``random.setstate`` wants tuples; a saved state can come back as lists from torch.load."""
    version, internal, gauss = raw
    return (version, tuple(internal), gauss)


def has_checkpoint(folder: Path) -> bool:
    return (folder / MODEL_FILE).is_file()
