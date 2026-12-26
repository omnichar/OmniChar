"""Extract LoRA's work: find a fine-tune's base from its metadata, then cut and place the LoRA."""

from __future__ import annotations

import re
from pathlib import Path

from ...config import lora_output_path, models_dir, models_dirs, trained_loras_dir
from ...errors import ComponentError


def _base_for(name: str) -> Path:
    """The base a fine-tune names, by bare file name, so its metadata cannot steer the read."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ComponentError("This model does not say which base it was fine-tuned from.")
    for root in models_dirs():
        candidate = root / "diffusion_models" / name
        if candidate.is_file():
            return candidate
    raise ComponentError(f"Its base, {name}, is not in diffusion_models.")


def _unique(stem: str) -> str:
    folder = trained_loras_dir()
    folder.mkdir(parents=True, exist_ok=True)
    for n in range(1, 1000):
        name = f"{stem}.safetensors" if n == 1 else f"{stem}-{n}.safetensors"
        if not (folder / name).exists():
            return lora_output_path(name)
    raise ComponentError("Too many LoRAs share that name; pick another.")


def extract_from(tuned_file: str, rank: int, output_name: str, device: str) -> str:
    """Write the LoRA beside the trained ones and return its absolute path."""
    from ...training import extract, full_vram
    from ..checkpoint import CheckpointReader

    if not 1 <= rank <= 1024:
        raise ComponentError("Pick a rank between 1 and 1024.")
    meta = CheckpointReader(tuned_file).metadata
    arch = str(meta.get("inline_arch") or "")
    if meta.get("inline_mode") != full_vram.FULL or arch not in full_vram.FULL_MIN_VRAM_GB:
        raise ComponentError("Extract LoRA takes a model written by Fine-tune Model.")
    base = _base_for(str(meta.get("inline_base") or ""))
    stem = re.sub(r"[^\w.-]+", "_", output_name).strip("_.") or f"{Path(tuned_file).stem}-r{rank}"
    rel = _unique(stem)
    carried: dict[str, str] = {}
    if arch == "ideogram-4.6":
        from ..ideogram46.requirements import NOTICE

        carried["modelspec.license"] = NOTICE
    if arch == "qwen-image-2.1":
        from ..qwenimage21.requirements import NOTICE as QWEN_NOTICE

        carried["modelspec.license"] = QWEN_NOTICE
    extract.extract(
        arch, str(base), tuned_file, rank, str(models_dir() / rel),
        {"inline_arch": arch, "inline_base": base.name, "inline_mode": "extracted",
         "inline_extracted_from": Path(tuned_file).name, **carried},
        device=device,
    )
    return str(models_dir() / rel)
