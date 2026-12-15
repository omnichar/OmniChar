"""Fine-tuning through the studio: the RPC channels, the model download route, the graph build."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from inline_core.graph.registry import build_default_registry
from inline_core.server.app import create_app
from inline_core.studio import moodboard as mb
from inline_core.studio import training_store as ts
from inline_core.studio.graph_build import build_workflow_graph
from inline_core.studio.schema import apply_schema
from inline_core.studio.store import StudioStore


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    models = tmp_path / "models"
    (models / "diffusion_models").mkdir(parents=True)
    (models / "loras").mkdir(parents=True)
    monkeypatch.setenv("INLINE_MODELS_DIR", str(models))
    monkeypatch.delenv("INLINE_FINETUNED_MODELS_DIR", raising=False)
    store = StudioStore(tmp_path / "appdata", tmp_path / "workspace")
    app = create_app(
        registry=build_default_registry(),
        studio_store=store,
        asset_dir=str(tmp_path / "assets"),
        models_root=str(models),
        takes_dir=str(tmp_path / "takes"),
    )
    with TestClient(app) as c:
        args = [{"name": "F", "parentDir": None}]
        assert c.post("/rpc", json={"channel": "project:create", "args": args}).json()["ok"]
        yield c, store, models


def _rpc(c: TestClient, channel: str, *args: Any) -> dict[str, Any]:
    return c.post("/rpc", json={"channel": channel, "args": list(args)}).json()


def _run(store: StudioStore, patch: dict[str, Any]) -> str:
    # The project connection lives on the server thread, so write over our own connection.
    conn = sqlite3.connect(str(store.folder() / "project.db"), isolation_level=None)
    conn.row_factory = sqlite3.Row
    dataset = ts.create_dataset(conn, "set", "sks")
    run = ts.create_run(conn, dataset["id"], "ft", {"trainingType": "full", "arch": "moss-image"})
    ts.update_run(conn, run["id"], patch)
    conn.close()
    return run["id"]


# --- RPC ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("channel", "kind", "data"),
    [
        ("moodboard:addFinetune", "train/full", {"hyperparams": {"trainingType": "full"}}),
        ("moodboard:addExtractLora", "train/extract_lora", {"rank": 64, "outputName": ""}),
    ],
)
def test_the_add_node_channels_place_the_new_nodes(
    client: Any, channel: str, kind: str, data: dict[str, Any]
) -> None:
    c, _store, _models = client
    res = _rpc(c, channel, 10, 20)
    assert res["ok"] is True
    item = res["value"]
    assert item["type"] == kind
    assert {k: item["data"][k] for k in data} == data


def test_extract_lora_refuses_a_run_that_has_not_finished(client: Any) -> None:
    c, store, _models = client
    run_id = _run(store, {"status": "training"})
    res = _rpc(c, "training:extractLora", run_id, 64)
    assert res["ok"] is False
    assert "finished fine-tune" in str(res)


def test_extract_lora_refuses_a_silly_rank(client: Any) -> None:
    c, store, _models = client
    run_id = _run(store, {"status": "done", "outputModelPath": "diffusion_models/ft.safetensors"})
    assert _rpc(c, "training:extractLora", run_id, 0)["ok"] is False


def test_a_run_reports_its_model_size(client: Any) -> None:
    c, store, models = client
    (models / "diffusion_models" / "ft.safetensors").write_bytes(b"x" * 1234)
    run_id = _run(store, {"status": "done", "outputModelPath": "diffusion_models/ft.safetensors"})
    run = _rpc(c, "training:status", run_id)["value"]
    assert run["outputModelPath"] == "diffusion_models/ft.safetensors"
    assert run["outputModelBytes"] == 1234


# --- GET /download/model/{run_id} -----------------------------------------------------------------


def test_the_model_download_streams_the_recorded_file(client: Any) -> None:
    c, store, models = client
    (models / "diffusion_models" / "ft.safetensors").write_bytes(b"MODEL")
    run_id = _run(store, {"status": "done", "outputModelPath": "diffusion_models/ft.safetensors"})
    res = c.get(f"/download/model/{run_id}")
    assert res.status_code == 200 and res.content == b"MODEL"
    assert "attachment" in res.headers["content-disposition"]


@pytest.mark.parametrize(
    "recorded",
    [
        "loras/ft.safetensors",
        "diffusion_models/../loras/ft.safetensors",
        "diffusion_models/sub/ft.safetensors",
        "diffusion_models/ft.ckpt",
        "/etc/passwd",
    ],
)
def test_the_model_download_refuses_anything_outside_the_fine_tune_folder(
    client: Any, recorded: str
) -> None:
    c, store, models = client
    planted = (
        "loras/ft.safetensors", "diffusion_models/sub/ft.safetensors", "diffusion_models/ft.ckpt"
    )
    for path in planted:
        (models / path).parent.mkdir(parents=True, exist_ok=True)
        (models / path).write_bytes(b"SECRET")
    run_id = _run(store, {"status": "done", "outputModelPath": recorded})
    assert c.get(f"/download/model/{run_id}").status_code == 403


def test_the_model_download_is_404_without_a_model(client: Any) -> None:
    c, store, _models = client
    assert c.get("/download/model/nope").status_code == 404
    assert c.get(f"/download/model/{_run(store, {'status': 'training'})}").status_code == 404


# --- the canvas -> graph mapping ------------------------------------------------------------------


@pytest.fixture
def conn() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    apply_schema(c)
    c.execute("INSERT INTO project (id, name, created_at, updated_at) VALUES ('p', 'Proj', 0, 0)")
    return c


def test_extract_reads_its_wired_fine_tunes_run_and_never_reruns_it(
    conn: sqlite3.Connection,
) -> None:
    dataset = mb.add_train_dataset(conn, 0, 0)
    tune = mb.add_finetune(conn, 0, 0)
    extract = mb.add_extract_lora(conn, 0, 0)
    mb.update_item(conn, tune["id"], {"data": {**tune["data"], "runId": "run-9"}})
    mb.update_item(conn, extract["id"], {"data": {"rank": 32, "outputName": "skin"}})
    mb.create_connector(conn, dataset["id"], tune["id"], "dataset", "dataset")
    mb.create_connector(conn, tune["id"], extract["id"], "model", "model")

    graph, target = build_workflow_graph(conn, Path("/tmp"), extract["id"])
    node = next(n for n in graph["nodes"] if n["id"] == target)
    assert node["type"] == "train/extract_lora"
    assert node["params"] == {"rank": 32, "output_name": "skin", "run_id": "run-9"}
    assert not node.get("inputs")


def test_fine_tune_is_built_with_its_hyperparams_and_dataset_wire(conn: sqlite3.Connection) -> None:
    dataset = mb.add_train_dataset(conn, 0, 0)
    tune = mb.add_finetune(conn, 0, 0)
    mb.create_connector(conn, dataset["id"], tune["id"], "dataset", "dataset")
    graph, target = build_workflow_graph(conn, Path("/tmp"), tune["id"])
    node = next(n for n in graph["nodes"] if n["id"] == target)
    assert node["type"] == "train/full"
    assert node["params"]["hyperparams"]["trainingType"] == "full"
    assert [e["from"] for e in node["inputs"]["dataset"]] == [dataset["id"]]


@pytest.mark.parametrize(
    ("add", "saved", "expected"),
    [
        (mb.add_trainer, "full", "lora"),
        (mb.add_finetune, "lora", "full"),
        (mb.add_trainer, None, "lora"),
    ],
)
def test_the_node_type_decides_the_training_mode_not_its_saved_settings(
    conn: sqlite3.Connection, add: Any, saved: str | None, expected: str
) -> None:
    node = add(conn, 0, 0)
    hp = {} if saved is None else {"trainingType": saved, "rank": 8}
    mb.update_item(conn, node["id"], {"data": {**node["data"], "hyperparams": hp}})
    graph, target = build_workflow_graph(conn, Path("/tmp"), node["id"])
    built = next(n for n in graph["nodes"] if n["id"] == target)
    assert built["params"]["hyperparams"]["trainingType"] == expected
