"""CRUD for the LoRA-training tables (``training_datasets`` / ``_dataset_items`` / ``_runs``).

Pure DB functions over an open ``sqlite3.Connection``, mirroring ``assets.py``. Row mappers emit the
camelCase shapes the wire contract (``TrainingDataset`` / ``TrainingDatasetItem`` / ``TrainingRun``
in ``src/shared/types.ts``) expects. The ``Training`` orchestrator (``training.py``) drives the
actual run; this module only owns the rows.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from typing import Any

from ..training import likeness_defaults

# The hyperparam fields that also get their own columns for querying/display.
_DEFAULT_HYPERPARAMS: dict[str, Any] = {
    # Defaulted so a run row written before Krea 2 existed still resumes as Z-Image.
    "arch": "z-image",
    "baseMode": "turbo_adapter",
    "baseQuant": "auto",
    "loraScope": "full",
    "captionDropout": 0.05,
    "flipAugment": False,
    "rank": 16,
    "alpha": 16,
    "learningRate": 1e-4,
    "steps": 1500,
    "batchSize": 1,
    "resolution": 1024,
    "saveEvery": 250,
    # Off by default: a snapshot is a full LoRA, so keeping one per checkpoint costs real disk.
    "saveSnapshots": False,
    "gpuIds": [],
    "trainingType": "lora",
    # Fizgig's and LyCORIS' starting point; rank 0 trains the second factor as a full matrix.
    "lokrFactor": 8,
    "lokrRank": 0,
    "fullScope": "blocks",
    "extractRank": 64,
    "warmupSteps": 100,
    "maxGradNorm": 1.0,
    # Off by default: a square crop is what every LoRA trained so far was measured with.
    "aspectBuckets": False,
    "lrSchedule": "constant",
    "lrCycles": 3,
}

#: "arch:baseMode" wins over "arch". Ideogram: internal A/B 2026-12-20; rest: Lin sweep 2026-12-21.
LORA_ARCH_DEFAULTS: dict[str, dict[str, Any]] = {
    "ideogram-4.6": {"steps": 1200, "learningRate": 5e-5, "aspectBuckets": True},
    # Lin, 2026-12-23: likeness 0.856 at 750, 0.863 at 1000, flat to 1750 and 0.846 at 2000.
    "qwen-image-2.1": {"steps": 1000, "learningRate": 1e-4, "aspectBuckets": True},
    "krea2:turbo_adapter": {"steps": 1000, "aspectBuckets": True},
    "z-image:deturbo": {"steps": 1000},
    "flux1": {"aspectBuckets": True},
    # H3 measured 768px at 2.9x the step time of 512px; motion LoRAs start at 512px and a 3s clip.
    "minimax-h3": {"resolution": 512, "clipSeconds": 3},
    "ltx-2-5": {"resolution": 512, "clipSeconds": 3},
}


def lora_arch_defaults(arch: str, base_mode: str) -> dict[str, Any]:
    """One architecture's LoRA defaults, a base-specific entry winning over the arch's."""
    return LORA_ARCH_DEFAULTS.get(f"{arch}:{base_mode}") or LORA_ARCH_DEFAULTS.get(arch, {})


#: Full fine-tune defaults: every weight moves, so the rate is ten times an adapter's lower.
FULL_DEFAULTS: dict[str, Any] = {"learningRate": 1e-5, "steps": 2000, "resolution": 1024}
# Ideogram at 1e-5 and 5e-6 cropped unrelated prompts to close-ups within 200 steps; 2e-6 kept them.
FULL_LEARNING_RATES: dict[str, float] = {"ideogram-4.6": 2e-6}


#: 5e-5 held Kara likeness flat from 1000 to 1500 steps on Qwen (2026-12-30).
LOKR_DEFAULTS: dict[str, Any] = {"learningRate": 5e-5}
# Kara: FLUX.1 peaks by 1000 steps; Krea 2 RAW at 1e-4 reaches 0.62 at 2000 (LoRA 0.59).
LOKR_ARCH_DEFAULTS: dict[str, dict[str, Any]] = {
    "flux1": {"steps": 1000},
    "krea2:raw": {"steps": 2000, "learningRate": 1e-4},
}


def merged_hyperparams(hyperparams: dict[str, Any]) -> dict[str, Any]:
    """The defaults under what the caller sent, with the full fine-tune ones for a full run."""
    kind = str(hyperparams.get("trainingType") or "lora")
    if kind != "full":
        arch = str(hyperparams.get("arch") or _DEFAULT_HYPERPARAMS["arch"])
        base = str(hyperparams.get("baseMode") or _DEFAULT_HYPERPARAMS["baseMode"])
        own = LOKR_ARCH_DEFAULTS.get(f"{arch}:{base}", LOKR_ARCH_DEFAULTS.get(arch, {}))
        lokr = {**LOKR_DEFAULTS, **own} if kind == "lokr" else {}
        merged = {
            **_DEFAULT_HYPERPARAMS, **lora_arch_defaults(arch, base), **lokr, **hyperparams
        }
        return likeness_defaults.apply(str(merged["arch"]), merged)
    rate = FULL_LEARNING_RATES.get(str(hyperparams.get("arch")), FULL_DEFAULTS["learningRate"])
    return {**_DEFAULT_HYPERPARAMS, **FULL_DEFAULTS, "learningRate": rate, **hyperparams}


def _now() -> int:
    return int(time.time() * 1000)


def _uuid() -> str:
    return str(uuid.uuid4())


def _project_id(conn: sqlite3.Connection) -> str:
    row = conn.execute("SELECT id FROM project LIMIT 1").fetchone()
    if row is None:
        raise RuntimeError("No project is open.")
    return row["id"]


# --- datasets -----------------------------------------------------------------------------------


def _row_to_dataset(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "projectId": row["project_id"],
        "name": row["name"],
        "triggerWord": row["trigger_word"],
        "mode": row["mode"] if "mode" in row.keys() else "clip",
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


def list_datasets(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM training_datasets ORDER BY created_at DESC").fetchall()
    return [_row_to_dataset(r) for r in rows]


def get_dataset(conn: sqlite3.Connection, dataset_id: str) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM training_datasets WHERE id = ?", (dataset_id,)).fetchone()
    if row is None:
        raise ValueError("Training dataset not found.")
    return _row_to_dataset(row)


def create_dataset(conn: sqlite3.Connection, name: str, trigger_word: str) -> dict[str, Any]:
    trimmed = name.strip()
    if not trimmed:
        raise ValueError("Dataset name is required.")
    now = _now()
    row = {
        "id": _uuid(),
        "project_id": _project_id(conn),
        "name": trimmed,
        "trigger_word": trigger_word.strip(),
        "created_at": now,
        "updated_at": now,
    }
    conn.execute(
        "INSERT INTO training_datasets "
        "(id, project_id, name, trigger_word, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        tuple(row.values()),
    )
    return get_dataset(conn, row["id"])


def _touch_dataset(conn: sqlite3.Connection, dataset_id: str) -> None:
    conn.execute(
        "UPDATE training_datasets SET updated_at = ? WHERE id = ?", (_now(), dataset_id)
    )


# --- dataset items ------------------------------------------------------------------------------


def _row_to_item(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "datasetId": row["dataset_id"],
        "assetId": row["asset_id"],
        # NULL on every clip-mode item; a Control LoRA pairs this with the target above.
        "referenceAssetId": row["reference_asset_id"] if "reference_asset_id" in row.keys()
        else None,
        "caption": row["caption"],
        "position": row["position"],
        "createdAt": row["created_at"],
    }


def list_items(conn: sqlite3.Connection, dataset_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM training_dataset_items WHERE dataset_id = ? ORDER BY position",
        (dataset_id,),
    ).fetchall()
    return [_row_to_item(r) for r in rows]


def add_items(
    conn: sqlite3.Connection, dataset_id: str, asset_ids: list[str]
) -> list[dict[str, Any]]:
    """Append library assets as items, skipping any already in the dataset. Returns the new rows."""
    get_dataset(conn, dataset_id)  # validate
    existing = {
        r["asset_id"]
        for r in conn.execute(
            "SELECT asset_id FROM training_dataset_items WHERE dataset_id = ?", (dataset_id,)
        ).fetchall()
    }
    start = conn.execute(
        "SELECT COALESCE(MAX(position) + 1, 0) AS n FROM training_dataset_items "
        "WHERE dataset_id = ?",
        (dataset_id,),
    ).fetchone()["n"]
    created: list[dict[str, Any]] = []
    position = start
    for asset_id in asset_ids:
        if asset_id in existing:
            continue
        existing.add(asset_id)
        item_id = _uuid()
        conn.execute(
            "INSERT INTO training_dataset_items (id, dataset_id, asset_id, caption, position, "
            "created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (item_id, dataset_id, asset_id, "", position, _now()),
        )
        created.append(get_item(conn, item_id))
        position += 1
    if created:
        _touch_dataset(conn, dataset_id)
    return created


def get_item(conn: sqlite3.Connection, item_id: str) -> dict[str, Any]:
    row = conn.execute(
        "SELECT * FROM training_dataset_items WHERE id = ?", (item_id,)
    ).fetchone()
    if row is None:
        raise ValueError("Dataset item not found.")
    return _row_to_item(row)


def set_caption(conn: sqlite3.Connection, item_id: str, caption: str) -> dict[str, Any]:
    item = get_item(conn, item_id)
    conn.execute(
        "UPDATE training_dataset_items SET caption = ? WHERE id = ?", (caption, item_id)
    )
    _touch_dataset(conn, item["datasetId"])
    return get_item(conn, item_id)


def remove_item(conn: sqlite3.Connection, item_id: str) -> None:
    item = get_item(conn, item_id)
    conn.execute("DELETE FROM training_dataset_items WHERE id = ?", (item_id,))
    _touch_dataset(conn, item["datasetId"])


# --- runs ---------------------------------------------------------------------------------------


def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
    hyperparams = json.loads(row["hyperparams"] or "{}")
    return {
        "id": row["id"],
        "projectId": row["project_id"],
        "datasetId": row["dataset_id"],
        "name": row["name"],
        "status": row["status"],
        "hyperparams": merged_hyperparams(hyperparams),
        "outputLoraPath": row["output_lora_path"],
        "outputModelPath": row["output_model_path"] if "output_model_path" in row.keys() else None,
        "progressFraction": row["progress_fraction"],
        "progressStatus": row["progress_status"],
        "step": row["step"],
        "totalSteps": row["total_steps"],
        "error": row["error"],
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


def list_runs(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM training_runs ORDER BY created_at DESC").fetchall()
    return [_row_to_run(r) for r in rows]


def get_run(conn: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM training_runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        raise ValueError("Training run not found.")
    return _row_to_run(row)


def create_run(
    conn: sqlite3.Connection, dataset_id: str, name: str, hyperparams: dict[str, Any]
) -> dict[str, Any]:
    dataset = get_dataset(conn, dataset_id)
    merged = merged_hyperparams(hyperparams)
    now = _now()
    run_id = _uuid()
    conn.execute(
        "INSERT INTO training_runs (id, project_id, dataset_id, name, status, base_mode, "
        "hyperparams, total_steps, gpu_ids, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?)",
        (
            run_id,
            dataset["projectId"],
            dataset_id,
            name.strip() or dataset["name"],
            str(merged["baseMode"]),
            json.dumps(merged),
            int(merged["steps"]),
            json.dumps(merged["gpuIds"]),
            now,
            now,
        ),
    )
    return get_run(conn, run_id)


# Columns the orchestrator may patch as a run progresses (camelCase key -> column).
_RUN_PATCH_COLUMNS = {
    "status": "status",
    "outputLoraPath": "output_lora_path",
    "outputModelPath": "output_model_path",
    "progressFraction": "progress_fraction",
    "progressStatus": "progress_status",
    "step": "step",
    "totalSteps": "total_steps",
    "checkpointPath": "checkpoint_path",
    "error": "error",
}


def update_run(conn: sqlite3.Connection, run_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    sets: list[str] = []
    values: list[Any] = []
    for key, value in patch.items():
        column = _RUN_PATCH_COLUMNS.get(key)
        if column is None:
            continue
        sets.append(f"{column} = ?")
        values.append(value)
    sets.append("updated_at = ?")
    values.append(_now())
    values.append(run_id)
    conn.execute(f"UPDATE training_runs SET {', '.join(sets)} WHERE id = ?", tuple(values))
    return get_run(conn, run_id)


def set_item_reference(
    conn: sqlite3.Connection, item_id: str, reference_asset_id: str | None
) -> dict[str, Any]:
    """Pair a reference clip with an item, or clear it by passing None.

    Separate from ``add_items`` because the two halves arrive separately: a user drops the targets
    in first and pairs them afterwards, and an unpaired item has to be a legible state rather than
    a reason the import failed.
    """
    row = conn.execute(
        "SELECT * FROM training_dataset_items WHERE id = ?", (item_id,)
    ).fetchone()
    if row is None:
        raise KeyError(f"No training dataset item {item_id!r}.")
    conn.execute(
        "UPDATE training_dataset_items SET reference_asset_id = ? WHERE id = ?",
        (reference_asset_id, item_id),
    )
    conn.commit()
    updated = conn.execute(
        "SELECT * FROM training_dataset_items WHERE id = ?", (item_id,)
    ).fetchone()
    return _row_to_item(updated)


def update_dataset(
    conn: sqlite3.Connection,
    dataset_id: str,
    *,
    name: str | None = None,
    trigger_word: str | None = None,
) -> dict[str, Any]:
    """Rename a dataset or change its trigger word; an omitted field is left alone."""
    get_dataset(conn, dataset_id)  # validate
    sets: list[str] = []
    values: list[Any] = []
    if name is not None:
        trimmed = name.strip()
        if not trimmed:
            raise ValueError("Dataset name is required.")
        sets.append("name = ?")
        values.append(trimmed)
    if trigger_word is not None:
        sets.append("trigger_word = ?")
        values.append(trigger_word.strip())
    if sets:
        sets.append("updated_at = ?")
        values.extend([_now(), dataset_id])
        conn.execute(f"UPDATE training_datasets SET {', '.join(sets)} WHERE id = ?", values)
        conn.commit()
    return get_dataset(conn, dataset_id)


def set_dataset_mode(conn: sqlite3.Connection, dataset_id: str, mode: str) -> dict[str, Any]:
    """Switch a dataset between clip and control training."""
    if mode not in ("clip", "control"):
        raise ValueError(f"Unknown training dataset mode {mode!r}.")
    get_dataset(conn, dataset_id)  # validate
    conn.execute("UPDATE training_datasets SET mode = ? WHERE id = ?", (mode, dataset_id))
    conn.commit()
    return get_dataset(conn, dataset_id)


def unpaired_items(conn: sqlite3.Connection, dataset_id: str) -> list[str]:
    """Item ids that a control run cannot use, so the Trainer can refuse before it starts.

    A missing reference does not fail loudly during training - the pair is simply absent - so it has
    to be caught at submit, next to the tile the user can actually fix.
    """
    rows = conn.execute(
        "SELECT id FROM training_dataset_items "
        "WHERE dataset_id = ? AND (reference_asset_id IS NULL OR reference_asset_id = '') "
        "ORDER BY position",
        (dataset_id,),
    ).fetchall()
    return [r["id"] for r in rows]
