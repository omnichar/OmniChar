"""LoKR (Kronecker-product) adapter maths shared by training, live attach and fusing."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

from ..errors import ComponentError

#: LyCORIS' LoKR tensor suffixes, as ComfyUI, Forge and diffusers read them.
LOKR_ROLES = ("lokr_w1", "lokr_w1_a", "lokr_w1_b", "lokr_w2", "lokr_w2_a", "lokr_w2_b")
#: Present in some third-party files; refused rather than half-applied.
UNSUPPORTED_ROLES = ("lokr_t1", "lokr_t2", "dora_scale")

#: Largest delta a LoKR may describe, so a hostile header cannot make a fuse allocate terabytes.
MAX_DELTA_ELEMENTS = 1 << 31
#: Largest single factor; a real one is a layer divided by the factor squared, far below this.
MAX_FACTOR_ELEMENTS = 1 << 28


class Kron(NamedTuple):
    """One LoKR delta, ``kron(w1, w2)``, kept factored; a plan entry's ``down`` with ``up`` None."""

    w1: Any
    w2: Any


def is_lokr_role(role: str) -> bool:
    return role in LOKR_ROLES


#: Fizgig's and LyCORIS' recommended starting point.
DEFAULT_FACTOR = 8


def _whole_number(value: Any, default: int, label: str) -> int:
    """``value`` as an int, ``default`` when unset; refuses fractions, bools and text."""
    if value is None or value == "":
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
        or value != int(value):
        raise RuntimeError(f"LoKR {label} must be a whole number, not {value!r}.")
    return int(value)


def settings(hp: dict[str, Any]) -> tuple[int, int, float]:
    """``(factor, rank, alpha)`` from a run's hyperparameters; rank 0 is a full-matrix ``w2``."""
    factor = _whole_number(hp.get("lokrFactor"), DEFAULT_FACTOR, "factor")
    rank = _whole_number(hp.get("lokrRank"), 0, "rank")
    if factor != -1 and not 2 <= factor <= 64:
        raise RuntimeError(f"LoKR factor must be -1 or 2 to 64, not {factor}.")
    if not 0 <= rank <= 128:
        raise RuntimeError(f"LoKR rank must be 0 to 128, not {rank}.")
    raw_alpha = hp.get("alpha")
    if isinstance(raw_alpha, bool) or not isinstance(raw_alpha, (int, float, type(None))):
        raise RuntimeError("LoKR alpha must be a number.")
    alpha = float(raw_alpha or rank or 1)
    if not 0 < alpha <= 1024:
        raise RuntimeError(f"LoKR alpha must be above 0 and at most 1024, not {alpha:g}.")
    return factor, rank, alpha


def is_lokr(tensors: dict[str, Any]) -> bool:
    """Whether one module's grouped tensors are a LoKR rather than a LoRA."""
    return any(is_lokr_role(role) or role in UNSUPPORTED_ROLES for role in tensors)


def whole(tensors: dict[str, Any], label: str) -> dict[str, Any]:
    """One module's LoKR as full ``lokr_w1``/``lokr_w2`` with its scale folded into ``w1``."""
    w1, w2, scale = compose(tensors, label)
    return {"lokr_w1": w1.float() * scale, "lokr_w2": w2}


def factorize(dimension: int, factor: int) -> tuple[int, int]:
    """``(small, large)``: ``factor`` if it divides, else the split nearest the root within it."""
    if dimension < 1:
        raise ValueError(f"Cannot factorize {dimension}.")
    if factor > 0 and dimension % factor == 0 and factor * factor <= dimension:
        return factor, dimension // factor
    bound = dimension if factor <= 0 else factor
    best = (1, dimension)
    small = 1
    while small * small <= dimension:
        if dimension % small == 0 and small <= bound:
            best = (small, dimension // small)
        small += 1
    return best


def compose(tensors: dict[str, Any], label: str) -> tuple[Any, Any, float]:
    """``(w1, w2, scale)`` from one module's LoKR tensors, scaled the way ComfyUI scales them."""
    for role in UNSUPPORTED_ROLES:
        if role in tensors:
            raise ComponentError(f"{label} uses {role}, which this LoKR loader does not support.")
    w1, dim_1 = _factor(tensors, "lokr_w1", label)
    w2, dim_2 = _factor(tensors, "lokr_w2", label)
    dim = dim_2 or dim_1
    alpha = tensors.get("alpha")
    scale = 1.0
    if alpha is not None and dim:
        scale = float(alpha.item() if hasattr(alpha, "item") else alpha) / float(dim)
    if w1.dim() != 2 or w2.dim() != 2:
        raise ComponentError(f"{label} has a LoKR factor that is not a matrix.")
    if not (w1.is_floating_point() and w2.is_floating_point()):
        raise ComponentError(f"{label} has a LoKR factor that is not floating point.")
    rows, cols = w1.shape[0] * w2.shape[0], w1.shape[1] * w2.shape[1]
    if rows * cols > MAX_DELTA_ELEMENTS:
        raise ComponentError(f"{label} describes a {rows}x{cols} delta, larger than any layer.")
    return w1, w2, scale


def _factor(tensors: dict[str, Any], name: str, label: str) -> tuple[Any, int]:
    """One Kronecker factor, multiplied out when it is stored as a low-rank pair."""
    if (whole := tensors.get(name)) is not None:
        return whole, 0
    a, b = tensors.get(f"{name}_a"), tensors.get(f"{name}_b")
    if a is None or b is None:
        raise ComponentError(f"{label} is missing {name} (or its _a/_b pair).")
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0]:
        raise ComponentError(f"{label} has {name}_a/_b that do not multiply.")
    if not (a.is_floating_point() and b.is_floating_point()):
        raise ComponentError(f"{label} has a LoKR factor that is not floating point.")
    # Checked before the product, which is the allocation a hostile header would aim at.
    if a.shape[0] * b.shape[1] > MAX_FACTOR_ELEMENTS:
        raise ComponentError(f"{label} has a {name} pair larger than any layer.")
    return a.float() @ b.float(), int(b.shape[0])


def dense(w1: Any, w2: Any) -> Any:
    """The whole ``kron(w1, w2)`` in fp32; for one layer at a time only."""
    import torch

    return torch.kron(w1.float(), w2.float())


def shape_of(w1: Any, w2: Any) -> tuple[int, int]:
    """``(out, in)`` of ``kron(w1, w2)``."""
    return int(w1.shape[0] * w2.shape[0]), int(w1.shape[1] * w2.shape[1])


def apply(x: Any, w1: Any, w2: Any) -> Any:
    """``x @ kron(w1, w2).T`` without building the product: two small matmuls over a reshape."""
    import torch

    (a, b), (c, d) = w1.shape, w2.shape
    lead = x.shape[:-1]
    grid = x.reshape(*lead, b, d)
    out = torch.matmul(w1, torch.matmul(grid, w2.transpose(0, 1)))
    return out.reshape(*lead, a * c)


def rows(w1: Any, w2: Any, start: int, stop: int) -> Any:
    """Rows ``[start, stop)`` of ``kron(w1, w2)``, for fusing a slice at a time."""
    import torch

    c = int(w2.shape[0])
    first, last = start // c, (stop - 1) // c + 1
    block = torch.kron(w1[first:last], w2)
    return block[start - first * c : stop - first * c]


def row_parts(w1: Any, w2: Any, parts: int, label: str) -> list[tuple[Any, Any]]:
    """``kron(w1, w2)`` split into ``parts`` equal row blocks, each still a Kronecker product."""
    if w1.shape[0] % parts:
        raise ComponentError(
            f"{label}: a LoKR whose first factor has {w1.shape[0]} rows cannot be split into "
            f"{parts} fused parts."
        )
    step = w1.shape[0] // parts
    return [(w1[i * step : (i + 1) * step], w2) for i in range(parts)]


def swap_halves(w1: Any, label: str) -> Any:
    """``kron(w1, w2)`` with its two output halves exchanged, expressed on ``w1`` alone."""
    import torch

    if w1.shape[0] % 2:
        raise ComponentError(f"{label}: a LoKR with an odd first factor cannot swap halves.")
    half = w1.shape[0] // 2
    return torch.cat([w1[half:], w1[:half]], dim=0)
