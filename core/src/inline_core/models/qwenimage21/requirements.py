"""What Qwen-Image 2.1 needs on disk and whether it is present, torch-free for the model popup."""

from __future__ import annotations

import os
from pathlib import Path

from ...config import models_dir
from ..comfy_int8 import is_int8_file
from ..requirements import ModelComponent, picked_file, resolves

#: ComfyUI's repack: every component one file, int8 ConvRot beside bf16, turbo beside base.
COMFY_REPO = "Comfy-Org/Qwen-Image-2.1"
DIFFUSION_FILE = "qwen_image_2.1_int8_convrot.safetensors"
DIFFUSION_BF16 = "qwen_image_2.1_bf16.safetensors"
TURBO_FILE = "qwen_image_2.1_turbo_int8_convrot.safetensors"
TURBO_BF16 = "qwen_image_2.1_turbo_bf16.safetensors"
DIFFUSION_FILES = (DIFFUSION_FILE, DIFFUSION_BF16)
#: Training base mode -> the build it trains; turbo is step-distilled and never a training base.
TRAINING_BASES = {"bf16": DIFFUSION_BF16, "int8": DIFFUSION_FILE}
DEFAULT_TRAINING_BASE = "bf16"
#: The same Qwen3-VL 8B files Ideogram 4.6 reads, so a machine with one model has the other's.
TEXT_ENCODER_FILE = "qwen3vl_8b_int8_convrot.safetensors"
TEXT_ENCODER_BF16 = "qwen3vl_8b_bf16.safetensors"
TEXT_ENCODER_FILES = (TEXT_ENCODER_FILE, TEXT_ENCODER_BF16)
VAE_FILE = "qwen_image_2.1_vae_bf16.safetensors"
#: Section 3(c) of the Qwen Research License: the notice every redistributed derivative carries.
NOTICE = (
    "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026 Hangzhou "
    "Tongyi Qianwen Technology Co., Ltd. All Rights Reserved. Built with Qwen."
)

_WEIGHT_SUFFIXES = (".safetensors", ".sft")
_FAMILY_TAGS = ("qwen_image_2.1", "qwen-image-2.1", "qwen_image_21", "qwenimage21")
_ENV = {
    "diffusion": "INLINE_QWEN21_MODEL",
    "vae": "INLINE_QWEN21_VAE",
    "text_encoder": "INLINE_QWEN21_TEXT_ENCODER",
}


def _env_path(kind: str) -> Path | None:
    value = os.environ.get(_ENV[kind], "").strip()
    if not value:
        return None
    path = Path(value)
    return path if path.is_file() else None


def _picked(category: str, params: dict[str, object] | None, key: str) -> Path | None:
    return picked_file(category, (params or {}).get(key))


def _first_present(
    category: str, names: tuple[str, ...], root: Path | None = None
) -> Path | None:
    for name in names:
        path = (root or models_dir()) / category / name
        if path.is_file():
            return path
    return None


def is_family_file(path: str | Path) -> bool:
    name = Path(path).name.lower()
    return any(tag in name for tag in _FAMILY_TAGS)


def is_turbo(path: str | Path) -> bool:
    """A step-distilled build, sampled at 8 steps rather than the base's 40."""
    return "turbo" in Path(path).name.lower()


def resolve_diffusion(params: dict[str, object] | None = None) -> Path | None:
    """The dropdown pick, the env override, a known build, else any qwen_image_2.1 weight."""
    found = (
        _picked("diffusion_models", params, "model")
        or _env_path("diffusion")
        or _first_present("diffusion_models", DIFFUSION_FILES)
    )
    if found is not None:
        return found
    root = models_dir() / "diffusion_models"
    if not root.is_dir():
        return None
    named = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in _WEIGHT_SUFFIXES and is_family_file(p)
        and not is_turbo(p)
    )
    return named[0] if named else None


def resolve_text_encoder(
    params: dict[str, object] | None = None, root: Path | None = None
) -> Path | None:
    return (
        _picked("text_encoders", params, "text_encoder")
        or _env_path("text_encoder")
        or _first_present("text_encoders", TEXT_ENCODER_FILES, root)
    )


def resolve_vae(params: dict[str, object] | None = None, root: Path | None = None) -> Path | None:
    return (
        _picked("vae", params, "vae")
        or _env_path("vae")
        or _first_present("vae", (VAE_FILE,), root)
    )


def foreign_model_message(path: str | Path) -> str | None:
    """A clear error for a diffusion file that plainly belongs to another family."""
    if is_family_file(path):
        return None
    name = Path(path).name.lower()
    for family in ("z_image", "z-image", "krea", "flux", "minimax", "ltx", "ideogram", "moss"):
        if family in name:
            return (
                f"'{Path(path).name}' is not a Qwen-Image 2.1 model. Pick a "
                "qwen_image_2.1_*.safetensors in the Diffusion model dropdown, or clear it."
            )
    if "qwen_image" in name or "qwen-image" in name:
        return (
            f"'{Path(path).name}' looks like the original Qwen-Image, which is a different model. "
            "Pick a qwen_image_2.1_*.safetensors file."
        )
    return None


def qwen21_requirements(params: dict[str, object] | None = None) -> list[ModelComponent]:
    """The three components with live presence, plus the turbo build as an optional extra."""
    return [
        ModelComponent(
            id="diffusion",
            label="Diffusion model (Qwen-Image 2.1, int8 ConvRot)",
            category="diffusion_models",
            present=resolves(lambda: resolve_diffusion(params)),
            filename=DIFFUSION_FILE,
            repo=COMFY_REPO,
            repo_file=f"diffusion_models/{DIFFUSION_FILE}",
        ),
        ModelComponent(
            id="text_encoder",
            label="Text encoder (Qwen3-VL 8B, int8 ConvRot)",
            category="text_encoders",
            present=resolves(lambda: resolve_text_encoder(params)),
            filename=TEXT_ENCODER_FILE,
            repo=COMFY_REPO,
            repo_file=f"text_encoders/{TEXT_ENCODER_FILE}",
        ),
        ModelComponent(
            id="vae",
            label="VAE (Qwen-Image 2.1)",
            category="vae",
            present=resolves(lambda: resolve_vae(params)),
            filename=VAE_FILE,
            repo=COMFY_REPO,
            repo_file=f"vae/{VAE_FILE}",
        ),
        ModelComponent(
            id="turbo",
            label="Turbo build (8 steps, int8 ConvRot)",
            category="diffusion_models",
            present=(models_dir() / "diffusion_models" / TURBO_FILE).is_file(),
            filename=TURBO_FILE,
            repo=COMFY_REPO,
            repo_file=f"diffusion_models/{TURBO_FILE}",
            optional=True,
        ),
    ]


def training_requirements(base_mode: str) -> list[ModelComponent]:
    """The popup rows with the diffusion row swapped for the build this base mode trains."""
    name = TRAINING_BASES.get(base_mode, TRAINING_BASES[DEFAULT_TRAINING_BASE])
    base = ModelComponent(
        id="diffusion",
        label=f"Training base ({name})",
        category="diffusion_models",
        present=(
            (models_dir() / "diffusion_models" / name).is_file()
            or _env_path("diffusion") is not None
        ),
        filename=name,
        repo=COMFY_REPO,
        repo_file=f"diffusion_models/{name}",
    )
    rest = (c for c in qwen21_requirements() if c.id != "diffusion" and not c.optional)
    return [base, *rest]


def download_target(component: ModelComponent) -> Path:
    return models_dir() / component.category


def _file_bytes(path: object) -> int:
    text = str(path or "").strip()
    if not text:
        return 0
    try:
        p = Path(text)
        return p.stat().st_size if p.is_file() else 0
    except OSError:
        return 0


def is_prequantized(*files: object) -> bool:
    """Whether a component is a ComfyUI int8 file, whose size on disk is its resident size."""
    return any(text and is_int8_file(text) for text in (str(f or "").strip() for f in files))


def footprint_bytes(
    diffusion: object = None, vae: object = None, text_encoder: object = None
) -> dict[str, int]:
    """On-disk sizes keyed to match ``ModelFootprint``. Torch-free (a plain ``stat``)."""
    return {
        "diffusion_bytes": _file_bytes(diffusion),
        "text_encoder_bytes": _file_bytes(text_encoder),
        "vae_bytes": _file_bytes(vae),
    }
