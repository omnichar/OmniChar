"""Which runs may fully fine-tune and the card each needs; every check refuses rather than warns."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from . import arch as archs

LORA = "lora"
LOKR = "lokr"
FULL = "full"
#: The canvas and graph node types of the fine-tune pair, named once for every Core caller.
TRAIN_FULL = "train/full"
TRAIN_EXTRACT = "train/extract_lora"
TRAIN_LORA = "train/lora"
TRAIN_LOKR = "train/lokr"
#: Every node that starts a training run, in the order the add-node menu lists them.
TRAINER_NODES = (TRAIN_LORA, TRAIN_LOKR, TRAIN_FULL)


def training_type(node_type: str) -> str:
    """The mode a training node runs in, decided by its type and never by its saved settings."""
    return {TRAIN_FULL: FULL, TRAIN_LOKR: LOKR}.get(node_type, LORA)
SCOPES = ("blocks", "all")

# Measured at 1024px (TRAINING.md): MOSS and Ideogram on an L40S, Krea 2 on an A100 80GB.
FULL_MIN_VRAM_GB: dict[str, int] = {
    archs.MOSS_IMAGE: 24,
    archs.IDEOGRAM46: 48,
    archs.KREA2: 64,
}

_LABELS = {archs.MOSS_IMAGE: "MOSS-Image", archs.IDEOGRAM46: "Ideogram 4.6", archs.KREA2: "Krea 2"}

#: Tests set this to stand in for a card; production leaves it None and asks CUDA.
VRAM_PROBE: Callable[[], float | None] | None = None


def is_full(hyperparams: dict[str, object]) -> bool:
    return str(hyperparams.get("trainingType") or "lora") == FULL


def check_request(arch: str, base_mode: str, gpu_ids: Sequence[object], scope: str) -> None:
    """The checks that need no GPU or weights, so the orchestrator refuses before any export."""
    if arch not in FULL_MIN_VRAM_GB:
        names = ", ".join(_LABELS.values())
        raise RuntimeError(f"Full fine-tuning covers {names}; {arch} trains LoRAs only.")
    if len(gpu_ids) > 1:
        raise RuntimeError("A full fine-tune runs on one GPU. Pick a single card.")
    if scope not in SCOPES:
        raise RuntimeError(f"Unknown fine-tune scope {scope!r}.")
    if arch == archs.KREA2 and base_mode != "raw":
        raise RuntimeError(
            "Fine-tune Krea 2 from its RAW base. Turbo is distilled, and its training adapter "
            "would be baked into every weight."
        )


def check(
    arch: str, models_dir: str, base_mode: str, gpu_ids: Sequence[object], scope: str
) -> None:
    """Everything ``check_request`` does, plus a full-precision base and a card big enough."""
    from ..models.checkpoint import prequantized_kind
    from ..models.comfy_int8 import is_int8_file
    from . import models

    check_request(arch, base_mode, gpu_ids, scope)
    base = models.base_path(models_dir, arch, base_mode)
    if is_int8_file(base) or prequantized_kind(base) is not None:
        raise RuntimeError(
            f"{_LABELS[arch]}'s base here is a quantized build, which has no full-precision "
            "weights to fine-tune. Pick the bf16 base."
        )
    need = FULL_MIN_VRAM_GB[arch]
    have = (VRAM_PROBE or _total_vram_gb)()
    if have is None:
        raise RuntimeError(
            f"Fine-tuning {_LABELS[arch]} needs an NVIDIA GPU with {need}GB of VRAM."
        )
    if have < need:
        raise RuntimeError(
            f"Fine-tuning {_LABELS[arch]} needs {need}GB of VRAM; this card has {have:.0f}GB. "
            "Train a LoRA instead, or use a bigger card."
        )


def _total_vram_gb() -> float | None:
    import torch

    if not torch.cuda.is_available():
        return None
    # The orchestrator narrows CUDA_VISIBLE_DEVICES to the run's gpuIds, so this is the picked card.
    return torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1e9
