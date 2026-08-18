"""Progress and artifact helpers for the isolated Step 6 v2 bounded cohort."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .grouped_cmr import atomic_json


def metadata_json(state: sqlite3.Connection, key: str) -> Any:
    row = state.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
    if row is None:
        raise KeyError(key)
    return json.loads(str(row[0]))


def ensure_counters(state: sqlite3.Connection) -> None:
    state.executescript(
        """CREATE TABLE IF NOT EXISTS v2_counters(
               singleton INTEGER PRIMARY KEY CHECK(singleton=1),
               requests INTEGER NOT NULL DEFAULT 0,
               bytes_transferred INTEGER NOT NULL DEFAULT 0,
               errors INTEGER NOT NULL DEFAULT 0,
               throttles INTEGER NOT NULL DEFAULT 0,
               retries INTEGER NOT NULL DEFAULT 0,
               run_started_at TEXT,
               last_error TEXT
           );
           INSERT OR IGNORE INTO v2_counters(singleton) VALUES(1);"""
    )
    state.commit()


def write_v2_progress(
    state: sqlite3.Connection,
    path: Path,
    status: str,
    *,
    last_error: str | None = None,
) -> dict[str, Any]:
    ensure_counters(state)
    counts = {
        str(row[0]): int(row[1])
        for row in state.execute("SELECT status,count(*) FROM row_state GROUP BY status")
    }
    counter = state.execute("SELECT * FROM v2_counters WHERE singleton=1").fetchone()
    rows_total = int(metadata_json(state, "v2_bounded_rows_total"))
    eligible = int(metadata_json(state, "v2_bounded_eligible_total"))
    embeddings = counts.get("embedding_complete", 0)
    terminal = counts.get("terminal_ineligible", 0)
    assessed = embeddings + terminal
    started_at = counter[6]
    rows_per_hour = 0.0
    eta = None
    if started_at and embeddings:
        elapsed = max(
            1e-6,
            (datetime.now(timezone.utc) - datetime.fromisoformat(str(started_at))).total_seconds(),
        )
        rows_per_hour = 3600.0 * embeddings / elapsed
        eta = max(0, eligible - embeddings) / rows_per_hour if rows_per_hour else None
    checkpoint = state.execute(
        """SELECT max(updated_at) FROM row_state
           WHERE status IN ('terminal_ineligible','embedding_complete')"""
    ).fetchone()[0]
    latest_failure = state.execute(
        """SELECT last_error_code FROM row_state WHERE last_error_code IS NOT NULL
           ORDER BY updated_at DESC LIMIT 1"""
    ).fetchone()
    payload = {
        "status": status,
        "rows_total": rows_total,
        "rows_assessed": assessed,
        "EO_eligible": eligible,
        "terminally_ineligible": terminal,
        "embeddings_complete": embeddings,
        "pending": counts.get("pending_fmask", 0),
        "processing": counts.get("processing", 0),
        "retryable_failures": counts.get("retryable_failure", 0),
        "requests": int(counter[1]),
        "bytes_transferred": int(counter[2]),
        "errors": int(counter[3]),
        "throttles": int(counter[4]),
        "retries": int(counter[5]),
        "rows_per_hour": rows_per_hour,
        "ETA_hours": eta,
        "last_successful_checkpoint": checkpoint,
        "last_error": last_error or counter[7] or (latest_failure[0] if latest_failure else None),
        "eo_contract_version": 2,
        "fmask_requests": 0,
        "contains_credentials": False,
        "contains_signed_urls": False,
    }
    atomic_json(path, payload)
    return payload


def export_v2_artifacts(
    state: sqlite3.Connection,
    embeddings_path: Path,
    provenance_path: Path,
) -> None:
    embeddings = []
    for row in state.execute(
        """SELECT e.source_row_id,e.embedding,e.embedding_sha256,rs.split,rs.target_date,
                  rs.sensor_composition FROM embeddings e JOIN row_state rs USING(source_row_id)
           ORDER BY e.source_row_id"""
    ):
        embeddings.append(
            {
                "source_row_id": int(row[0]),
                "split": str(row[3]),
                "target_date": str(row[4]),
                "sensor_composition": str(row[5]),
                "embedding_sha256": str(row[2]),
                "t4_embedding": np.frombuffer(row[1], dtype="<f4").copy(),
            }
        )
    frame_rows = [
        dict(row)
        for row in state.execute(
            "SELECT * FROM selected_frames ORDER BY source_row_id,frame_index"
        )
    ]
    embedding_frame = pd.DataFrame(embeddings)
    provenance_frame = pd.DataFrame(frame_rows)
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    embedding_tmp = embeddings_path.with_suffix(embeddings_path.suffix + ".tmp")
    provenance_tmp = provenance_path.with_suffix(provenance_path.suffix + ".tmp")
    embedding_frame.to_parquet(embedding_tmp, index=False)
    provenance_frame.to_parquet(provenance_tmp, index=False)
    embedding_tmp.replace(embeddings_path)
    provenance_tmp.replace(provenance_path)
