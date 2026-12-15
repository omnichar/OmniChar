"""Invert a loader's checkpoint-to-model map, so a trained model is written in its base's layout."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..errors import ComponentError


@dataclass(frozen=True)
class Source:
    """A model tensor: rows ``part/parts`` of its checkpoint keys concatenated along dim 0."""

    keys: tuple[str, ...]
    part: int = 0
    parts: int = 1


@dataclass(frozen=True)
class Export:
    """A checkpoint key: its model tensors concatenated, or its own rows of a fused one."""

    names: tuple[str, ...]
    #: The sibling keys a fused model tensor splits back into, in row order; empty when not split.
    split: tuple[str, ...] = ()


def invert(sources: Mapping[str, Source]) -> dict[str, Export]:
    """Checkpoint key -> how to rebuild it; a key no model tensor fills is absent, so base wins."""
    exports: dict[str, Export] = {}
    fused: dict[str, dict[int, str]] = {}
    counts: dict[str, int] = {}

    def claim(key: str, export: Export) -> None:
        if key in exports:
            raise ComponentError(f"{key} is filled by more than one model tensor.")
        exports[key] = export

    for name, source in sources.items():
        if len(source.keys) == 1 and source.parts == 1:
            claim(source.keys[0], Export((name,)))
        elif len(source.keys) == 1:
            key = source.keys[0]
            if counts.setdefault(key, source.parts) != source.parts:
                raise ComponentError(f"{key} splits inconsistently across model tensors.")
            fused.setdefault(key, {})[source.part] = name
        elif source.parts == 1:
            for key in source.keys:
                claim(key, Export((name,), split=source.keys))
        else:
            raise ComponentError(f"{name} both splits and fuses its checkpoint keys.")
    for key, members in fused.items():
        if sorted(members) != list(range(counts[key])):
            raise ComponentError(f"{key} is missing part of its fused tensor.")
        claim(key, Export(tuple(members[i] for i in range(counts[key]))))
    return exports
