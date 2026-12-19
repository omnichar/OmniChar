"""Engine configuration from the environment. Small and explicit."""

from __future__ import annotations

import os
from pathlib import Path


def models_dir() -> Path:
    """The **writable** models root: where downloads and trained LoRAs land. `INLINE_MODELS_DIR`,
    else `./models`. Users drop their own weight files here; nothing is downloaded."""
    env = os.environ.get("INLINE_MODELS_DIR")
    return Path(env).expanduser() if env else Path("models")


def models_dirs() -> list[Path]:
    """Every root scanned for installed weights, writable one first.

    Pointing `INLINE_MODELS_DIR` (or `--models-dir`) somewhere else used to hide `./models`
    entirely, so a user with weights in both places could only ever see one set. The extra roots
    are read-only: only `models_dir()` is ever written to.
    """
    roots = [models_dir()]
    default = Path("models")
    for extra in (default, *_extra_models_dirs()):
        if extra not in roots and extra.is_dir():
            roots.append(extra)
    return roots


def _extra_models_dirs() -> list[Path]:
    """Additional read-only roots from `INLINE_EXTRA_MODELS_DIRS` (os.pathsep-separated)."""
    raw = os.environ.get("INLINE_EXTRA_MODELS_DIRS", "")
    return [Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip()]


def data_dir() -> Path:
    """Engine-owned working data (the run DB, takes). `INLINE_DATA_DIR`, else `./.inline`."""
    env = os.environ.get("INLINE_DATA_DIR")
    return Path(env).expanduser() if env else Path(".inline")


def run_data_dir() -> Path:
    """Takes, the run database and caches built from what runs were given. `INLINE_RUN_DATA_DIR`."""
    # Apart from the data dir, whose model configs a cloud volume shares on purpose; else the same.
    env = os.environ.get("INLINE_RUN_DATA_DIR")
    return Path(env).expanduser() if env else data_dir()


def assets_dir() -> Path:
    """Where `POST /v1/assets` stores uploads. `INLINE_ASSET_DIR`, else `./.inline-assets`."""
    # A knob of its own so callers' uploads can stay off a data dir that other workers share.
    env = os.environ.get("INLINE_ASSET_DIR")
    return Path(env).expanduser() if env else Path(".inline-assets")


def trained_loras_dir() -> Path:
    """Where training writes a LoRA. `INLINE_TRAINED_LORAS_DIR`, else `<models dir>/loras`."""
    # Separate for the same reason as characters: on a shared root one user's LoRA is everyone's.
    env = os.environ.get("INLINE_TRAINED_LORAS_DIR")
    return Path(env).expanduser() if env else models_dir() / "loras"


def lora_output_path(file_name: str) -> str:
    """How a trained LoRA is recorded: `loras/<file>` under the models root, or absolute elsewhere.

    Every reader joins this onto the models root, and joining an absolute path yields that path, so
    a LoRA kept outside the root resolves without any reader knowing where it went.
    """
    if os.environ.get("INLINE_TRAINED_LORAS_DIR"):
        return str(trained_loras_dir() / file_name)
    return f"loras/{file_name}"


def finetuned_models_dir() -> Path:
    """Where a fine-tune writes its model: `INLINE_FINETUNED_MODELS_DIR`, else diffusion_models."""
    env = os.environ.get("INLINE_FINETUNED_MODELS_DIR")
    return Path(env).expanduser() if env else models_dir() / "diffusion_models"


def finetuned_output_path(file_name: str) -> str:
    """How a fine-tuned model is recorded, by the same rule as `lora_output_path`."""
    if os.environ.get("INLINE_FINETUNED_MODELS_DIR"):
        return str(finetuned_models_dir() / file_name)
    return f"diffusion_models/{file_name}"


def characters_dir() -> Path:
    """Where `.char` files are written. `INLINE_CHARACTERS_DIR`, else `<models dir>/characters`."""
    # Separate from the models root because a shared one would hand every user's characters to all.
    env = os.environ.get("INLINE_CHARACTERS_DIR")
    return Path(env).expanduser() if env else models_dir() / "characters"


def extensions_dir() -> Path:
    """Community extensions root. `INLINE_EXTENSIONS_DIR`, else `./extensions` (so a dev checkout
    keeps it beside `./models` and `./.inline`). Holds `state.json`, the host constraint snapshot,
    and one directory per installed extension."""
    env = os.environ.get("INLINE_EXTENSIONS_DIR")
    return Path(env).expanduser() if env else Path("extensions")


def models_registry_url() -> str:
    """Where the Models settings page fetches its list. `INLINE_MODEL_REGISTRY`, else the published
    one; point it at another list to see entries the default one does not carry. Download
    coordinates only - what a checkpoint *is* stays a content check."""
    return os.environ.get(
        "INLINE_MODEL_REGISTRY",
        "https://raw.githubusercontent.com/inlineresearch/Inline-Registry/main/models.json",
    )


def registry_url() -> str:
    """Where the Available tab fetches its extension index. `INLINE_EXTENSION_REGISTRY`, else the
    public registry. Point it at a fork or a file:// path to test a registry change."""
    return os.environ.get(
        "INLINE_EXTENSION_REGISTRY",
        "https://raw.githubusercontent.com/inlineresearch/Inline-Registry/main/index.json",
    )


def server_host() -> str:
    """Address the /v1 server binds. `INLINE_HOST`, else loopback (`127.0.0.1`)."""
    return os.environ.get("INLINE_HOST", "127.0.0.1")


def server_port() -> int:
    """Port the /v1 server binds. `INLINE_PORT`, else 8848; a non-numeric value falls back."""
    raw = os.environ.get("INLINE_PORT", "")
    try:
        return int(raw)
    except ValueError:
        return 8848


def lora_mode() -> str:
    """How a LoRA stack reaches the denoiser. `INLINE_LORA_MODE`: `live` (default) or `fuse`."""
    raw = os.environ.get("INLINE_LORA_MODE", "").strip().lower() or "live"
    # An unknown value takes the old behaviour: the flag is a rollback, so a typo must not undo it.
    return raw if raw in ("live", "fuse") else "fuse"
