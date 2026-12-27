"""Log every training run to a small SQLite database (experiments.db)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id       TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    model        TEXT NOT NULL,
    settings     TEXT NOT NULL,
    num_classes  INTEGER,
    val_macro_f1 REAL,
    val_accuracy REAL,
    weights_path TEXT,
    duration_s   REAL,
    notes        TEXT
)
"""


def new_run_id(model: str) -> str:
    """Readable unique id, e.g. keras-20261113-142501-1a2b."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{model}-{stamp}-{uuid.uuid4().hex[:4]}"


def _connect(db_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute(SCHEMA)
    return connection


def log_run(db_path: Path, run: dict[str, Any]) -> None:
    """Insert one finished run."""
    row = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": "",
        **run,
        "settings": json.dumps(run.get("settings", {}), sort_keys=True),
    }
    with _connect(db_path) as connection:
        connection.execute(
            "INSERT INTO runs VALUES (:run_id, :created_at, :model, :settings, :num_classes, "
            ":val_macro_f1, :val_accuracy, :weights_path, :duration_s, :notes)",
            row,
        )


def list_runs(db_path: Path, model: str | None = None) -> list[dict[str, Any]]:
    """All runs, newest first (optionally only one model type)."""
    if not Path(db_path).exists():
        return []
    query = "SELECT * FROM runs" + (" WHERE model = ?" if model else "")
    with _connect(db_path) as connection:
        rows = connection.execute(query + " ORDER BY created_at DESC", (model,) if model else ())
        return [dict(row) for row in rows]
