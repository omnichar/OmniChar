"""A run's LoRA lands in the private trained dir only, and load/lora finds it there by bare name."""

from __future__ import annotations

import json
import struct
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from inline_core.errors import ComponentError
from inline_core.graph.loader_runners import _resolve_file  # pyright: ignore[reportPrivateUsage]
from inline_core.server.app import create_app
from inline_core.studio.store import StudioStore


def _safetensors() -> bytes:
    header = json.dumps({"__metadata__": {"inline_arch": "krea2"}}).encode()
    return struct.pack("<Q", len(header)) + header


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("INLINE_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("INLINE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("INLINE_TRAINED_LORAS_DIR", str(tmp_path / "private-loras"))
    monkeypatch.delenv("INLINE_EXTRA_MODELS_DIRS", raising=False)
    monkeypatch.chdir(tmp_path)
    app = create_app(
        studio_store=StudioStore(tmp_path / "appdata", tmp_path / "workspace"),
        asset_dir=str(tmp_path / "assets"),
        takes_dir=str(tmp_path / "takes"),
    )
    with TestClient(app) as c:
        yield c


def test_an_upload_lands_in_the_private_dir_under_a_content_name(
    client: TestClient, tmp_path: Path
) -> None:
    body = client.post("/upload/lora?name=mira krea.safetensors", content=_safetensors()).json()
    assert body["ok"] is True
    landed = body["value"]["file"]
    assert landed.startswith("mira_krea-") and landed.endswith(".safetensors")
    assert (tmp_path / "private-loras" / landed).is_file()
    assert not (tmp_path / "models" / "loras" / landed).exists()


def test_the_loader_finds_a_staged_lora_by_its_bare_name(client: TestClient) -> None:
    landed = client.post("/upload/lora?name=a.safetensors", content=_safetensors()).json()
    assert _resolve_file("loras", landed["value"]["file"]).is_file()


def test_a_path_never_reaches_the_private_dir(client: TestClient, tmp_path: Path) -> None:
    (tmp_path / "secret.safetensors").write_bytes(_safetensors())
    with pytest.raises(ComponentError):
        _resolve_file("loras", "../secret.safetensors")


def test_a_file_that_is_not_safetensors_is_refused(client: TestClient) -> None:
    body = client.post("/upload/lora?name=x.safetensors", content=b"not a model").json()
    assert body["ok"] is False


def test_without_a_private_dir_nothing_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inline_core.server.lora_upload import LoraUploadError, store_lora

    monkeypatch.delenv("INLINE_TRAINED_LORAS_DIR", raising=False)
    with pytest.raises(LoraUploadError):
        store_lora(_safetensors(), "x.safetensors")
