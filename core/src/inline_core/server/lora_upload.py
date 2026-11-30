"""Stores a LoRA a cloud worker was handed for one run, in the private trained-LoRAs dir only."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

from ..config import trained_loras_dir

#: Far above any adapter we train (the largest is ~200MB at rank 16) and far below a full model.
MAX_LORA_BYTES = 2 * 1024**3


class LoraUploadError(ValueError):
    pass


def _check_safetensors(body: bytes) -> None:
    if len(body) < 8:
        raise LoraUploadError("Not a safetensors file.")
    (length,) = struct.unpack("<Q", body[:8])
    if length <= 0 or 8 + length > len(body):
        raise LoraUploadError("Not a safetensors file.")
    try:
        header = json.loads(body[8 : 8 + length])
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LoraUploadError("Not a safetensors file.") from exc
    if not isinstance(header, dict):
        raise LoraUploadError("Not a safetensors file.")


def store_lora(body: bytes, name: str) -> str:
    """Write the adapter under a content-hashed name, which a load/lora node then reads."""
    # Refused unless a private dir is set: otherwise this would write onto a shared models root.
    if not os.environ.get("INLINE_TRAINED_LORAS_DIR"):
        raise LoraUploadError("LoRA upload needs INLINE_TRAINED_LORAS_DIR.")
    if len(body) > MAX_LORA_BYTES:
        raise LoraUploadError("That LoRA is larger than the limit.")
    _check_safetensors(body)
    stem = Path(name).stem or "lora"
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)[:60]
    landed = f"{safe}-{hashlib.sha256(body).hexdigest()[:12]}.safetensors"
    root = trained_loras_dir()
    root.mkdir(parents=True, exist_ok=True)
    target = root / landed
    if not target.is_file():
        partial = target.with_suffix(".part")
        partial.write_bytes(body)
        partial.replace(target)
    return landed
