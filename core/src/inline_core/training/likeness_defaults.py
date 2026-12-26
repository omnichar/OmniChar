"""Per-arch LoRA settings measured to hold a face, applied when a run does not set them."""

from __future__ import annotations

from typing import Any

from . import arch as archs

#: Ideogram 4.6, Lin A/B on 2026-12-17, 24 paired renders each: the 16% share scored +0.10 and cut
#: seed-to-seed drift from 0.104 to 0.032; EMA 0.98 scored +0.10. The default share is only 4.5%.
LORA_DEFAULTS: dict[str, dict[str, float]] = {
    archs.IDEOGRAM46: {"lowNoiseShare": 0.16, "emaDecay": 0.98},
    # No share: 2.1's own shift already puts 24% of steps below 0.5, so 16% would take detail away.
    archs.QWEN21: {"emaDecay": 0.98},
}


def apply(arch: str, hp: dict[str, Any]) -> dict[str, Any]:
    """``hp`` with the arch's defaults under it; an explicit 0 still turns a setting off."""
    if str(hp.get("trainingType") or "lora") == "full":
        # A full fine-tune's EMA would hold an fp32 copy of every weight, not of an adapter.
        return hp
    defaults = LORA_DEFAULTS.get(arch, {})
    return {**hp, **{k: v for k, v in defaults.items() if hp.get(k) is None}}
