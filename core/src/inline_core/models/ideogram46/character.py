"""A wired .char on the Ideogram 4.6 node: its adapter when trained here, else its references."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ...errors import ComponentError
from ...graph.loader_runners import LoraRef
from ...takes import AssetRef
from .. import cast_params
from .load import ARCH

logger = logging.getLogger("inline_core.ideogram46")

#: The arch an Ideogram adapter or reference payload is filed under on a character.
CHARACTER_ARCH = ARCH
#: References a cast may take beside wired ones; each 1 MP reference is ~1,000 tokens of sequence.
MAX_REFERENCES = 8


@dataclass(frozen=True)
class AppliedCharacter:
    refs: tuple[AssetRef, ...] = ()
    loras: tuple[LoraRef, ...] = ()
    prefix: str = ""
    names: tuple[str, ...] = field(default=())


def apply_character(inputs: dict[str, Any], wired: int) -> AppliedCharacter | None:
    """The wired characters as an adapter when trained here, else as references after the wired."""
    names = cast_params.character_files(inputs)
    if not names:
        return None
    from ...characters import apply as characters

    if len(names) > 1:
        from ...characters import cast

        try:
            applied_cast = cast.apply_cast(names, CHARACTER_ARCH, budget=MAX_REFERENCES - wired)
        except cast.CastError as error:
            raise ComponentError(str(error)) from error
        return AppliedCharacter(
            refs=tuple(applied_cast.refs),
            prefix=applied_cast.prompt_prefix(wired + 1),
            names=tuple(names),
        )
    applied = characters.char_apply(names[0], CHARACTER_ARCH, limit=MAX_REFERENCES - wired)
    if applied is None or (applied.lora is None and not applied.refs):
        raise ComponentError(
            f"{names[0]} has neither an {CHARACTER_ARCH} adapter nor reference images to send."
        )
    how = "adapter" if applied.lora is not None else f"{len(applied.refs)} reference(s)"
    logger.info("Applying character %s by %s", applied.name, how)
    loras = (
        (LoraRef(file=str(applied.lora), strength=applied.lora_strength),)
        if applied.lora is not None else ()
    )
    return AppliedCharacter(
        refs=tuple(applied.refs),
        loras=loras,
        prefix=applied.prompt_prefix(wired + 1),
        names=(names[0],),
    )
