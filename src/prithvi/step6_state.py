"""Crash-safe, label-free retrieval state for the Step 6 matched cohort.

The state database deliberately excludes ``is_fire``. Target labels are joined only
after every row has a terminal scientific eligibility result and every eligible row
has a validated embedding.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


SCHEMA_VERSION = 1
TERMINAL_STATUSES = frozenset({"terminal_ineligible", "embedding_complete"})
RETRYABLE_STATUSES = frozenset({"pending_fmask", "retryable_failure"})


SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS row_state (
    source_row_id INTEGER PRIMARY KEY,
    split TEXT NOT NULL CHECK(split IN ('train','validation','test')),
    target_date TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    year INTEGER NOT NULL,
    season TEXT NOT NULL,
    spatial_group TEXT NOT NULL,
    sensor_era TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending_discovery',
    terminal_reason TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    last_error_code TEXT,
    candidate_count INTEGER,
    selected_frame_count INTEGER,
    sensor_composition TEXT,
    embedding_sha256 TEXT,
    provenance_source TEXT,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_row_state_status ON row_state(status, split, source_row_id);
CREATE INDEX IF NOT EXISTS idx_row_state_group ON row_state(year, spatial_group);

CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY,
    collection TEXT NOT NULL,
    acquisition_time TEXT NOT NULL,
    assets_json TEXT NOT NULL,
    granule_cloud_percent REAL,
    stable_item_url TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS row_candidates (
    source_row_id INTEGER NOT NULL,
    product_id TEXT NOT NULL,
    candidate_order INTEGER NOT NULL,
    PRIMARY KEY(source_row_id, product_id),
    FOREIGN KEY(source_row_id) REFERENCES row_state(source_row_id),
    FOREIGN KEY(product_id) REFERENCES products(product_id)
);
CREATE INDEX IF NOT EXISTS idx_row_candidates_row_order
ON row_candidates(source_row_id, candidate_order);

CREATE TABLE IF NOT EXISTS candidate_qa (
    source_row_id INTEGER NOT NULL,
    product_id TEXT NOT NULL,
    collection TEXT NOT NULL,
    acquisition_time TEXT NOT NULL,
    status TEXT NOT NULL,
    reason_code TEXT,
    selected_for_t4 INTEGER NOT NULL DEFAULT 0,
    valid_fraction REAL,
    cloud_fraction REAL,
    cloud_shadow_fraction REAL,
    snow_fraction REAL,
    nodata_fraction REAL,
    water_fraction REAL,
    fmask_seconds REAL NOT NULL DEFAULT 0,
    six_band_seconds REAL NOT NULL DEFAULT 0,
    bytes_read INTEGER NOT NULL DEFAULT 0,
    fmask_cache_hit INTEGER NOT NULL DEFAULT 0,
    six_band_cache_hit INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(source_row_id, product_id)
);

CREATE TABLE IF NOT EXISTS selected_frames (
    source_row_id INTEGER NOT NULL,
    frame_index INTEGER NOT NULL,
    product_id TEXT NOT NULL,
    collection TEXT NOT NULL,
    acquisition_time TEXT NOT NULL,
    acquisition_date TEXT NOT NULL,
    days_before_target INTEGER NOT NULL,
    valid_fraction REAL NOT NULL,
    cloud_fraction REAL NOT NULL,
    cloud_shadow_fraction REAL NOT NULL,
    snow_fraction REAL NOT NULL,
    nodata_fraction REAL NOT NULL,
    water_fraction REAL NOT NULL,
    chip_sha256 TEXT NOT NULL,
    fmask_sha256 TEXT NOT NULL,
    preprocessing_version TEXT NOT NULL,
    eo_contract_version INTEGER NOT NULL,
    PRIMARY KEY(source_row_id, frame_index)
);

CREATE TABLE IF NOT EXISTS embeddings (
    source_row_id INTEGER PRIMARY KEY,
    dimension INTEGER NOT NULL CHECK(dimension = 192),
    dtype TEXT NOT NULL CHECK(dtype = 'float32'),
    embedding BLOB NOT NULL,
    embedding_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS row_metrics (
    source_row_id INTEGER NOT NULL,
    attempt INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    fmask_seconds REAL NOT NULL DEFAULT 0,
    six_band_seconds REAL NOT NULL DEFAULT 0,
    qa_seconds REAL NOT NULL DEFAULT 0,
    preprocessing_seconds REAL NOT NULL DEFAULT 0,
    inference_seconds REAL NOT NULL DEFAULT 0,
    cache_write_seconds REAL NOT NULL DEFAULT 0,
    bytes_read INTEGER NOT NULL DEFAULT 0,
    total_seconds REAL NOT NULL DEFAULT 0,
    PRIMARY KEY(source_row_id, attempt)
);

CREATE TABLE IF NOT EXISTS materialized_groups (
    group_id TEXT PRIMARY KEY,
    query_hash TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    association_count INTEGER NOT NULL,
    completed_at TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=120)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.executescript(SCHEMA)
    candidate_columns = {
        str(row[1]) for row in connection.execute("PRAGMA table_info(candidate_qa)")
    }
    for name in ["fmask_cache_hit", "six_band_cache_hit"]:
        if name not in candidate_columns:
            connection.execute(
                f"ALTER TABLE candidate_qa ADD COLUMN {name} INTEGER NOT NULL DEFAULT 0"
            )
    connection.execute(
        "INSERT OR IGNORE INTO metadata(key,value) VALUES('schema_version',?)",
        (str(SCHEMA_VERSION),),
    )
    actual = connection.execute(
        "SELECT value FROM metadata WHERE key='schema_version'"
    ).fetchone()[0]
    if int(actual) != SCHEMA_VERSION:
        raise ValueError(f"Step 6 state schema mismatch: {actual} != {SCHEMA_VERSION}")
    connection.commit()
    return connection


@contextmanager
def transaction(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield connection
    except Exception:
        connection.rollback()
        raise
    else:
        connection.commit()


def initialize_rows(connection: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    payload = []
    for row in rows:
        target_date = str(row["target_date"]).split()[0]
        date.fromisoformat(target_date)
        payload.append((
            int(row["source_row_id"]), str(row["split"]), target_date,
            float(row["latitude"]), float(row["longitude"]), int(row["year"]),
            str(row["season"]), str(row["spatial_group"]), str(row["sensor_era"]),
            utc_now(),
        ))
    before = connection.total_changes
    connection.executemany(
        """
        INSERT OR IGNORE INTO row_state(
          source_row_id,split,target_date,latitude,longitude,year,season,
          spatial_group,sensor_era,updated_at
        ) VALUES(?,?,?,?,?,?,?,?,?,?)
        """,
        payload,
    )
    inserted = connection.total_changes - before
    connection.executemany(
        """UPDATE row_state SET target_date=?
           WHERE source_row_id=? AND target_date<>? AND substr(target_date,1,10)=?""",
        [(row[2], row[0], row[2], row[2]) for row in payload],
    )
    connection.commit()
    return inserted


def embedding_bytes(values: np.ndarray) -> tuple[bytes, str]:
    array = np.asarray(values, dtype="<f4")
    if array.shape != (192,) or not np.isfinite(array).all():
        raise ValueError("Step 6 embedding must be a finite 192-D float32 vector")
    payload = array.tobytes(order="C")
    return payload, hashlib.sha256(payload).hexdigest()


def store_complete_embedding(
    connection: sqlite3.Connection,
    source_row_id: int,
    values: np.ndarray,
    frames: list[dict[str, Any]],
    *,
    provenance_source: str,
) -> str:
    if len(frames) != 4 or [int(row["frame_index"]) for row in frames] != [0, 1, 2, 3]:
        raise ValueError("A complete Step 6 embedding requires four ordered frames")
    identity = [(str(row["product_id"]), str(row["acquisition_time"])) for row in frames]
    if len(set(identity)) != 4:
        raise ValueError("A complete Step 6 embedding requires four unique acquisitions")
    acquisition_dates = [date.fromisoformat(str(row["acquisition_date"])) for row in frames]
    target_row = connection.execute(
        "SELECT target_date FROM row_state WHERE source_row_id=?", (source_row_id,)
    ).fetchone()
    if target_row is None:
        raise ValueError("Step 6 embedding source row is absent from retrieval state")
    target = date.fromisoformat(str(target_row["target_date"]))
    if acquisition_dates != sorted(acquisition_dates):
        raise ValueError("Step 6 embedding frames are not chronological")
    if any(not (target - timedelta(days=90) <= value < target) for value in acquisition_dates):
        raise ValueError("Step 6 embedding contains an acquisition outside [D-90,D)")
    if any((right - left).days < 5 for left, right in zip(acquisition_dates, acquisition_dates[1:])):
        raise ValueError("Step 6 embedding violates the five-day frame separation")
    payload, digest = embedding_bytes(values)
    collections = {str(row["collection"]) for row in frames}
    composition = (
        "S30_only" if collections == {"HLSS30_2.0"}
        else "L30_only" if collections == {"HLSL30_2.0"}
        else "mixed"
    )
    with transaction(connection):
        connection.execute("DELETE FROM selected_frames WHERE source_row_id=?", (source_row_id,))
        connection.executemany(
            """
            INSERT INTO selected_frames(
              source_row_id,frame_index,product_id,collection,acquisition_time,
              acquisition_date,days_before_target,valid_fraction,cloud_fraction,
              cloud_shadow_fraction,snow_fraction,nodata_fraction,water_fraction,
              chip_sha256,fmask_sha256,preprocessing_version,eo_contract_version
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            [
                (
                    source_row_id, int(row["frame_index"]), row["product_id"], row["collection"],
                    row["acquisition_time"], row["acquisition_date"], int(row["days_before_target"]),
                    float(row["valid_fraction"]), float(row["cloud_fraction"]),
                    float(row["cloud_shadow_fraction"]), float(row["snow_fraction"]),
                    float(row["nodata_fraction"]), float(row["water_fraction"]),
                    row["chip_sha256"], row["fmask_sha256"], row["preprocessing_version"],
                    int(row["eo_contract_version"]),
                )
                for row in frames
            ],
        )
        connection.execute(
            """INSERT OR REPLACE INTO embeddings(
                 source_row_id,dimension,dtype,embedding,embedding_sha256,created_at
               ) VALUES(?,192,'float32',?,?,?)""",
            (source_row_id, payload, digest, utc_now()),
        )
        connection.execute(
            """UPDATE row_state SET status='embedding_complete',terminal_reason=NULL,
                 selected_frame_count=4,sensor_composition=?,embedding_sha256=?,provenance_source=?,
                 last_error_code=NULL,updated_at=? WHERE source_row_id=?""",
            (composition, digest, provenance_source, utc_now(), source_row_id),
        )
    return digest


def mark_terminal_ineligible(
    connection: sqlite3.Connection, source_row_id: int, reason: str, *, candidate_count: int
) -> None:
    with transaction(connection):
        connection.execute(
            """UPDATE row_state SET status='terminal_ineligible',terminal_reason=?,
               candidate_count=?,selected_frame_count=0,last_error_code=NULL,
               updated_at=? WHERE source_row_id=?""",
            (reason, candidate_count, utc_now(), source_row_id),
        )


def mark_retryable_failure(
    connection: sqlite3.Connection,
    source_row_id: int,
    code: str,
    *,
    increment_attempt: bool = True,
) -> None:
    with transaction(connection):
        connection.execute(
            """UPDATE row_state SET status='retryable_failure',
               attempt_count=attempt_count+?,
               last_error_code=?,updated_at=? WHERE source_row_id=?""",
            (int(increment_attempt), code, utc_now(), source_row_id),
        )


def recover_interrupted_rows(
    connection: sqlite3.Connection, *, minimum_year: int | None = None
) -> int:
    where = "status='processing'"
    parameters: list[Any] = [utc_now()]
    if minimum_year is not None:
        where += " AND year>=?"
        parameters.append(int(minimum_year))
    with transaction(connection):
        cursor = connection.execute(
            f"""UPDATE row_state SET status='retryable_failure',
                last_error_code='interrupted_process',updated_at=? WHERE {where}""",
            parameters,
        )
    return int(cursor.rowcount)


def claim_row(
    connection: sqlite3.Connection,
    source_row_id: int,
    *,
    minimum_year: int | None = None,
) -> bool:
    where = "source_row_id=? AND status IN ('pending_fmask','retryable_failure')"
    parameters: list[Any] = [utc_now(), source_row_id]
    if minimum_year is not None:
        where += " AND year>=?"
        parameters.append(int(minimum_year))
    with transaction(connection):
        cursor = connection.execute(
            f"""UPDATE row_state SET status='processing',attempt_count=attempt_count+1,
                last_error_code=NULL,updated_at=? WHERE {where}""",
            parameters,
        )
    return cursor.rowcount == 1


def state_counts(connection: sqlite3.Connection) -> dict[str, int]:
    return {
        str(row["status"]): int(row["count"])
        for row in connection.execute(
            "SELECT status,count(*) AS count FROM row_state GROUP BY status ORDER BY status"
        )
    }


def metadata_value(connection: sqlite3.Connection, key: str, value: Any) -> None:
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":"))
    with transaction(connection):
        connection.execute(
            "INSERT OR REPLACE INTO metadata(key,value) VALUES(?,?)", (key, serialized)
        )
