"""A LoRA cut from a fine-tune: each target layer's change from its base, reduced by SVD."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import arch as archs
from . import export

if TYPE_CHECKING:
    import torch

DEFAULT_RANK = 64
# Randomized SVD headroom: enough that its top-rank error matches the exact SVD's.
_OVERSAMPLE = 16
_POWER_ITERS = 4


def low_rank(delta: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(down, up) with ``up @ down`` the best rank-``rank`` approximation of ``delta``."""
    import torch

    delta = delta.float()
    smallest = min(delta.shape)
    r = max(1, min(rank, smallest))
    q = r + _OVERSAMPLE
    if q >= smallest:
        u, s, vh = torch.linalg.svd(delta, full_matrices=False)
        return vh[:r].contiguous(), (u[:, :r] * s[:r]).contiguous()
    # Only the top r directions are kept, so a full SVD of a 3072x12288 layer is wasted work.
    u, s, v = torch.svd_lowrank(delta, q=q, niter=_POWER_ITERS)
    return v[:, :r].T.contiguous(), (u[:, :r] * s[:r]).contiguous()


def _targeted(stem: str, targets: list[str]) -> bool:
    return any(stem == t or stem.endswith(f".{t}") for t in targets)


def extract(
    arch_key: str,
    base_file: str,
    tuned_file: str,
    rank: int,
    out_path: str,
    metadata: dict[str, str],
    device: str = "cpu",
    on_layer: Callable[[int, int], None] | None = None,
) -> int:
    """Write the LoRA and return its layer count; refuses a fine-tune that changed nothing."""
    import torch
    from safetensors.torch import save_file

    from ..errors import ComponentError
    from ..models.checkpoint import CheckpointReader

    if rank < 1:
        raise ValueError("The LoRA rank must be at least 1.")
    arch = archs.get(arch_key)
    targets = archs.target_modules(arch, "full")
    state: dict[str, Any] = {}
    with CheckpointReader(base_file) as base, CheckpointReader(tuned_file) as tuned:
        if set(base.keys()) != set(tuned.keys()):
            raise ComponentError(
                f"{Path(tuned_file).name} is not a fine-tune of {Path(base_file).name}."
            )
        sources = [
            (name.removesuffix(".weight"), source)
            for name, source in export.model_sources(arch_key, base.keys()).items()
            if name.endswith(".weight") and _targeted(name.removesuffix(".weight"), targets)
        ]
        for done, (stem, source) in enumerate(sources, start=1):
            if on_layer is not None:
                on_layer(done, len(sources))
            before = export.model_tensor(base, source, device).float()
            if before.ndim != 2:
                continue
            delta = export.model_tensor(tuned, source, device).float() - before
            if not bool(delta.any()):
                continue
            down, up = low_rank(delta, rank)
            state[f"{stem}.lora_A.weight"] = down.to("cpu", torch.bfloat16)
            state[f"{stem}.lora_B.weight"] = up.to("cpu", torch.bfloat16)
            # alpha equal to the rank fuses at scale 1, which is what an SVD factorisation means.
            state[f"{stem}.alpha"] = torch.tensor(float(down.shape[0]))
    if not state:
        raise ComponentError("This fine-tune does not differ from its base in any LoRA layer.")
    if arch.export_keys is not None:
        state = arch.export_keys(state)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.partial")
    save_file(state, str(partial), metadata={**metadata, "inline_rank": str(rank)})
    os.replace(partial, target)
    return sum(1 for key in state if key.endswith(".lora_A.weight"))
