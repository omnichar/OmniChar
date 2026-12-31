"""LoKr adapters for training: a Kronecker-product delta on top of any frozen Linear."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import torch

from ..models import kron

settings = kron.settings


class LokrLinear(torch.nn.Module):
    """``base(x) + scale * x @ kron(w1, w2).T``; the base stays frozen and is never rewritten."""

    def __init__(self, base: Any, factor: int, rank: int, alpha: float) -> None:
        super().__init__()
        self.base_layer = base
        out_features, in_features = int(base.out_features), int(base.in_features)
        out_small, out_large = kron.factorize(out_features, factor)
        in_small, in_large = kron.factorize(in_features, factor)
        device = _device_of(base)
        self.lokr_w1 = torch.nn.Parameter(torch.empty(out_small, in_small, device=device))
        torch.nn.init.kaiming_uniform_(self.lokr_w1, a=math.sqrt(5))
        # Low rank only pays below half the large factor's side, where LyCORIS draws the line too.
        self.rank = rank if 0 < rank < max(out_large, in_large) // 2 else 0
        if self.rank:
            self.lokr_w2_a = torch.nn.Parameter(torch.empty(out_large, self.rank, device=device))
            torch.nn.init.kaiming_uniform_(self.lokr_w2_a, a=math.sqrt(5))
            self.lokr_w2_b = torch.nn.Parameter(torch.zeros(self.rank, in_large, device=device))
            self.scale = alpha / self.rank
        else:
            self.lokr_w2 = torch.nn.Parameter(torch.zeros(out_large, in_large, device=device))
            self.scale = 1.0

    @property
    def in_features(self) -> int:
        return int(self.base_layer.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base_layer.out_features)

    @property
    def weight(self) -> Any:
        return self.base_layer.weight

    @property
    def bias(self) -> Any:
        return getattr(self.base_layer, "bias", None)

    def factors(self) -> tuple[Any, Any]:
        w2 = self.lokr_w2_a @ self.lokr_w2_b if self.rank else self.lokr_w2
        return self.lokr_w1, w2

    def forward(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        out = self.base_layer(x, *args, **kwargs)
        w1, w2 = self.factors()
        # fp32 factors keep small steps; the product runs in x's dtype, 2.5x faster in bf16.
        delta = kron.apply(x, w1.to(x.dtype), w2.to(x.dtype))
        return out + (delta * self.scale).to(out.dtype)


def _device_of(module: Any) -> Any:
    for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
        if not tensor.is_meta:
            return tensor.device
    return None


def _matches(name: str, targets: list[str]) -> bool:
    """PEFT's ``target_modules`` rule, so a LoKr reaches exactly the Linears a LoRA would."""
    return any(name == target or name.endswith("." + target) for target in targets)


def _adaptable(module: Any) -> bool:
    return hasattr(module, "in_features") and hasattr(module, "out_features")


def present(model: Any) -> bool:
    """Whether ``model`` carries LoKr adapters, which decides how it is saved and restored."""
    return any(isinstance(m, LokrLinear) for m in model.modules())


def inject(model: Any, targets: list[str], hp: dict[str, Any], dtype: Any = None) -> list[str]:
    """Wrap every target Linear in ``model`` with a LoKr; returns the wrapped module paths."""
    factor, rank, alpha = settings(hp)
    wrapped: list[str] = []
    for name, module in list(model.named_modules()):
        if not name or isinstance(module, LokrLinear) or not _matches(name, targets):
            continue
        if not _adaptable(module):
            continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        adapter = LokrLinear(module, factor, rank, alpha)
        if dtype is not None:
            for param in adapter.parameters(recurse=False):
                param.data = param.data.to(dtype)
        setattr(parent, child, adapter)
        wrapped.append(name)
    if not wrapped:
        raise RuntimeError("No module in this model matches the LoKr targets.")
    for param_name, param in model.named_parameters():
        param.requires_grad = _is_lokr_param(param_name)
    return wrapped


_LOKR_PARAM = re.compile(r"\.lokr_w[12](_[ab])?$")


def _is_lokr_param(name: str) -> bool:
    return _LOKR_PARAM.search(name) is not None


def state_dict(model: Any) -> dict[str, Any]:
    """Every LoKr tensor under its module path, in the trainer's own (unexported) names."""
    return {name: param for name, param in model.named_parameters() if _is_lokr_param(name)}


def load_state_dict(model: Any, state: dict[str, Any]) -> None:
    """Load ``state`` (as ``state_dict`` wrote it) into a model already carrying LoKrs."""
    own = state_dict(model)
    missing = sorted(set(own) - set(state))
    unexpected = sorted(set(state) - set(own))
    if missing or unexpected:
        raise ValueError(
            f"That LoKr does not match this run ({len(missing)} missing, "
            f"{len(unexpected)} unexpected tensors)."
        )
    with torch.no_grad():
        for name, param in own.items():
            value = state[name]
            if tuple(value.shape) != tuple(param.shape):
                raise ValueError(f"{name} is {tuple(value.shape)}, not {tuple(param.shape)}.")
            param.copy_(value.to(param.device, param.dtype))


def export_state(model: Any) -> dict[str, Any]:
    """The finished LoKr in LyCORIS' layout, its scale folded into ``w1`` so every loader agrees."""
    out: dict[str, Any] = {}
    for name, module in model.named_modules():
        if not isinstance(module, LokrLinear):
            continue
        w1 = (module.lokr_w1.detach().float() * module.scale).cpu().contiguous()
        out[f"{name}.lokr_w1"] = w1
        if module.rank:
            out[f"{name}.lokr_w2_a"] = module.lokr_w2_a.detach().float().cpu().contiguous()
            out[f"{name}.lokr_w2_b"] = module.lokr_w2_b.detach().float().cpu().contiguous()
            out[f"{name}.alpha"] = torch.tensor(float(module.rank))
        else:
            out[f"{name}.lokr_w2"] = module.lokr_w2.detach().float().cpu().contiguous()
            out[f"{name}.alpha"] = torch.tensor(1.0)
    return out


def load_exported(model: Any, state: dict[str, Any], prefix: str) -> None:
    """Warm-start from a file ``export_state`` wrote, unfolding the scale it put into ``w1``."""
    own: dict[str, Any] = {}
    for name, module in model.named_modules():
        if not isinstance(module, LokrLinear):
            continue
        for role in ("lokr_w1", "lokr_w2", "lokr_w2_a", "lokr_w2_b"):
            value = state.get(f"{prefix}{name}.{role}")
            if value is not None:
                own[f"{name}.{role}"] = value / module.scale if role == "lokr_w1" else value
    load_state_dict(model, own)


def metadata(hp: dict[str, Any]) -> dict[str, str]:
    """What Forge, A1111 and Civitai read to recognise a LyCORIS LoKr, plus our own settings."""
    factor, rank, alpha = settings(hp)
    args = {"algo": "lokr", "factor": str(factor), "full_matrix": str(rank == 0).lower()}
    return {
        "inline_adapter": "lokr",
        "inline_lokr_factor": str(factor),
        "inline_lokr_rank": str(rank),
        "inline_alpha": str(alpha if rank else 1),
        "ss_network_module": "lycoris.kohya",
        "ss_network_args": json.dumps(args),
    }
