#!/usr/bin/env python3
"""One-row isolated v2 retrieval/embedding and restart-skip preflight."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json  # noqa: E402


def counts(path: Path) -> dict[str, int]:
    state = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return {str(row[0]): int(row[1]) for row in state.execute(
            "SELECT status,count(*) FROM row_state GROUP BY status"
        )}
    finally:
        state.close()


def main() -> None:
    source_state = ROOT / "artifacts/step6/v2_bounded_state.sqlite"
    main_state = ROOT / "artifacts/step6/retrieval_state.sqlite"
    main_before = counts(main_state)
    source = sqlite3.connect(f"file:{source_state}?mode=ro", uri=True)
    row_id = int(source.execute(
        """SELECT source_row_id FROM row_state WHERE split='train' AND year>=2020
           AND status='pending_fmask' ORDER BY source_row_id LIMIT 1"""
    ).fetchone()[0])
    with tempfile.TemporaryDirectory(prefix="wildfire-v2-bounded-preflight-") as directory:
        scratch = Path(directory)
        state_path = scratch / "state.sqlite"
        target = sqlite3.connect(state_path)
        source.backup(target)
        target.close()
        source.close()
        progress = scratch / "progress.json"
        command = [
            sys.executable,
            str(ROOT / "scripts/run_step6_v2_bounded_retrieval.py"),
            "--max-new-rows", "1",
            "--io-workers", "1",
            "--state-database", str(state_path),
            "--progress-output", str(progress),
            "--source-row-id", str(row_id),
        ]
        first = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        if first.returncode:
            raise RuntimeError("Isolated v2 preflight retrieval failed")
        state = sqlite3.connect(state_path)
        state.row_factory = sqlite3.Row
        first_status = str(state.execute(
            "SELECT status FROM row_state WHERE source_row_id=?", (row_id,)
        ).fetchone()[0])
        embedding = state.execute(
            "SELECT dimension,dtype,embedding FROM embeddings WHERE source_row_id=?", (row_id,)
        ).fetchone()
        if first_status != "embedding_complete" or embedding is None:
            raise RuntimeError("Isolated v2 preflight did not atomically complete an embedding")
        values = np.frombuffer(embedding["embedding"], dtype="<f4")
        if int(embedding["dimension"]) != 192 or str(embedding["dtype"]) != "float32":
            raise RuntimeError("Isolated v2 embedding metadata changed")
        if values.shape != (192,) or not np.isfinite(values).all():
            raise RuntimeError("Isolated v2 embedding is invalid")
        state.close()
        second = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        if second.returncode:
            raise RuntimeError("Isolated v2 checkpoint restart failed")
        second_payload = json.loads(second.stdout.strip().splitlines()[-1])
        if int(second_payload["rows_claimed"]) != 0:
            raise RuntimeError("Completed row was reclaimed on isolated restart")
        progress_payload = json.loads(progress.read_text())
        if int(progress_payload["fmask_requests"]) != 0:
            raise RuntimeError("Fmask request occurred under eo_contract_v2")
        result = {
            "status": "PASS",
            "source_row_id": row_id,
            "first_status": first_status,
            "embedding_dimension": 192,
            "embedding_finite": True,
            "checkpoint_restart_rows_claimed": 0,
            "fmask_requests": 0,
            "planetary_computer_requests": int(progress_payload["requests"]),
            "main_state_unchanged": counts(main_state) == main_before,
            "contains_credentials": False,
            "contains_signed_urls": False,
        }
        if not result["main_state_unchanged"]:
            raise RuntimeError("Main Step 6 checkpoint changed during isolated preflight")
        atomic_json(ROOT / "artifacts/step6/v2_bounded_preflight.json", result)
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
