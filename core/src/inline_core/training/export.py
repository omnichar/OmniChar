"""Write a fine-tuned transformer in its base checkpoint's layout, which the loader reads."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..errors import ComponentError
from ..models.export_plan import Export, Source
from . import arch as archs

_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def _convert(arch: str) -> Any:
    if arch == archs.MOSS_IMAGE:
        from ..models.moss import convert
    elif arch == archs.IDEOGRAM46:
        from ..models.ideogram46 import convert
    elif arch == archs.KREA2:
        from ..models.krea2 import convert
    else:
        raise RuntimeError(f"{arch} has no full fine-tune export.")
    return convert


def model_sources(arch: str, keys: Iterable[str]) -> dict[str, Source]:
    return _convert(arch).model_sources(keys)


def export_plan(arch: str, keys: Iterable[str]) -> dict[str, Export]:
    return _convert(arch).export_plan(keys)


def model_tensor(reader: Any, source: Source, device: str | None = None) -> Any:
    """One model tensor read from a base-layout checkpoint, as the loader would assemble it."""
    import torch

    parts = [reader.get_tensor(key, device=device) for key in source.keys]
    whole = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    if source.parts == 1:
        return whole
    step = whole.shape[0] // source.parts
    return whole[source.part * step : (source.part + 1) * step]


def checkpoint_tensor(
    key: str, export: Export, state: Mapping[str, Any], shapes: Mapping[str, list[int]]
) -> Any:
    """One checkpoint key rebuilt from model tensors, in the base file's shape."""
    import torch

    missing = [name for name in export.names if name not in state]
    if missing:
        raise ComponentError(f"The trained model has no {missing[0]} to write {key} from.")
    if export.split:
        whole = state[export.names[0]]
        offset = sum(shapes[k][0] for k in export.split[: export.split.index(key)])
        tensor = whole[offset : offset + shapes[key][0]]
    elif len(export.names) == 1:
        tensor = state[export.names[0]]
    else:
        tensor = torch.cat([state[name] for name in export.names], dim=0)
    want = list(shapes[key])
    if tensor.numel() != _numel(want):
        raise ComponentError(f"{key} is {list(tensor.shape)} in the model but {want} in the base.")
    return tensor.reshape(want)


def write_model(
    state: Mapping[str, Any], arch: str, base_file: str, out_path: str, metadata: dict[str, str]
) -> None:
    """Every key of the base file, trained where the model has it and copied where it does not."""
    import torch
    from safetensors.torch import save_file

    from ..models.checkpoint import CheckpointReader

    out: dict[str, Any] = {}
    with CheckpointReader(base_file) as reader:
        keys = reader.keys()
        shapes = reader.shapes()
        dtypes = reader.dtypes()
        plan = export_plan(arch, keys)
        for key in keys:
            export = plan.get(key)
            if export is None:
                # Derived tables and markers: the model rebuilds them, so the base's copy stands.
                out[key] = reader.get_tensor(key, device="cpu")
                continue
            dtype = _DTYPES.get(dtypes[key])
            if dtype is None:
                raise ComponentError(
                    f"{key} is stored as {dtypes[key]}, which a fine-tune cannot write."
                )
            tensor = checkpoint_tensor(key, export, state, shapes)
            out[key] = tensor.detach().to("cpu", getattr(torch, dtype)).contiguous()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.partial")
    # Written aside and renamed, so a half-written model never reaches the Diffusion model picker.
    save_file(out, str(partial), metadata=metadata)
    os.replace(partial, target)


def _numel(shape: list[int]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total
