#!/usr/bin/env python3
"""Create a secret-free recovery inventory for large VM-only project state."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sqlite3
import subprocess
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "recovery_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def parquet_info(relative: str, reason: str, regeneration: str) -> dict:
    path = ROOT / relative
    parquet = pq.ParquetFile(path)
    return {
        "path": relative,
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
        "row_count": parquet.metadata.num_rows,
        "schema": str(parquet.schema_arrow),
        "git_backed": False,
        "reason": reason,
        "regeneration": regeneration,
    }


def sqlite_info(relative: str, regeneration: str) -> dict:
    path = ROOT / relative
    uri = f"file:{path}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    tables = [
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    counts = {
        table: connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        for table in tables
    }
    schema = {
        row[0]: row[1]
        for row in connection.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    }
    connection.close()
    companions = []
    for suffix in ("-wal", "-shm"):
        companion = Path(f"{path}{suffix}")
        if companion.exists():
            companions.append(
                {
                    "path": str(companion.relative_to(ROOT)),
                    "size_bytes": companion.stat().st_size,
                    "sha256": sha256(companion),
                }
            )
    return {
        "path": relative,
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
        "table_row_counts": counts,
        "schema": schema,
        "wal_companions": companions,
        "git_backed": False,
        "reason": "SQLite checkpoint is too large and mutable for ordinary Git",
        "regeneration": regeneration,
    }


def package_versions() -> dict[str, str]:
    names = [
        "earthaccess",
        "numpy",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "torch",
        "transformers",
        "xgboost",
    ]
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def main() -> None:
    source = parquet_info(
        "fire_dataset_v1.0.0.parquet",
        "Immutable source parquet exceeds ordinary GitHub file limits",
        "Restore the exact file at project root and verify its SHA-256 before use.",
    )
    embedding = parquet_info(
        "artifacts/step9/v2_full_embeddings.parquet",
        "Full 192-D embedding parquet is intentionally excluded from ordinary Git",
        "Restore from the VM snapshot or rerun the frozen Step 9 v2 pipeline using its state/provenance.",
    )
    states = [
        sqlite_info(
            "artifacts/step6/retrieval_state.sqlite",
            "Recreate with scripts/build_step6_population.py and resume with scripts/run_step6_unattended.py.",
        ),
        sqlite_info(
            "artifacts/step6/v2_bounded_state.sqlite",
            "Recreate with scripts/build_step6_v2_bounded_cohort.py and the frozen v2 runner.",
        ),
        sqlite_info(
            "artifacts/step9/v2_full_state.sqlite",
            "Recreate/restore using scripts/prepare_step9_full_state.py and scripts/run_step9_unattended.py.",
        ),
    ]
    reports = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "reports").glob("*.md"))
    contracts = [
        str(path.relative_to(ROOT))
        for path in (ROOT / "configs").glob("eo_contract*.yaml")
    ]
    step22 = sorted(
        str(path.relative_to(ROOT))
        for path in (ROOT / "artifacts" / "step22").rglob("*")
        if path.is_file()
    )
    manifest = {
        "format_version": 1,
        "project": "wildfire-prithvi",
        "scientific_snapshot_commit": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "remote": git("remote", "get-url", "origin"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependency_files": ["requirements.txt", "requirements-lock.txt"],
        "important_package_versions": package_versions(),
        "eo_contracts": sorted(contracts),
        "source_parquet": source,
        "full_embedding_artifact": embedding,
        "sqlite_state": states,
        "major_reports": reports,
        "important_generated_artifacts": step22,
        "environment_recreation": [
            "python3 -m venv .venv",
            ".venv/bin/pip install -r requirements-lock.txt",
            ".venv/bin/pip check",
            ".venv/bin/pytest -q",
        ],
        "step22_reproduction": [
            "Restore and checksum-verify every VM-only artifact listed in this manifest.",
            ".venv/bin/python scripts/run_step22_temporal_panel_models.py develop",
            ".venv/bin/python scripts/run_step22_temporal_panel_models.py evaluate",
        ],
        "limitations": [
            "The source parquet, full Step 9 embedding parquet, and SQLite checkpoints remain VM-only.",
            "GitHub contains their checksums, schemas, row counts, and regeneration instructions, not their bytes.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
