#!/usr/bin/env python3
"""Print a secret-free, read-only progress snapshot for resumable Step 6."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) if path.exists() else 0


def main() -> None:
    config: dict[str, Any] = yaml.safe_load(
        (ROOT / "configs/step6_matched_benchmark.yaml").read_text(encoding="utf-8")
    )
    state = sqlite3.connect(ROOT / config["state"]["database"])
    counts = dict(state.execute("SELECT status,count(*) FROM row_state GROUP BY status"))
    expected = int(config["population"]["expected_rows"])
    terminal = int(counts.get("terminal_ineligible", 0) + counts.get("embedding_complete", 0))
    maximum_attempts = int(config["state"]["maximum_total_row_attempts"])
    exhausted = state.execute(
        "SELECT count(*) FROM row_state WHERE status='retryable_failure' AND attempt_count>=?",
        (maximum_attempts,),
    ).fetchone()[0]
    failures = dict(state.execute(
        """SELECT coalesce(last_error_code,'none'),count(*) FROM row_state
           WHERE status='retryable_failure' GROUP BY last_error_code ORDER BY count(*) DESC"""
    ))
    summary = {
        "expected_rows": expected,
        "state_counts": counts,
        "terminal_rows": terminal,
        "terminal_fraction": terminal / expected,
        "embedding_rows": state.execute("SELECT count(*) FROM embeddings").fetchone()[0],
        "selected_frame_rows": state.execute("SELECT count(DISTINCT source_row_id) FROM selected_frames").fetchone()[0],
        "materialized_groups": state.execute("SELECT count(*) FROM materialized_groups").fetchone()[0],
        "candidate_associations": state.execute("SELECT count(*) FROM row_candidates").fetchone()[0],
        "candidate_qa_rows": state.execute("SELECT count(*) FROM candidate_qa").fetchone()[0],
        "retryable_failures_exhausted": exhausted,
        "retryable_failure_codes": failures,
        "bounded_cache_bytes": directory_bytes(Path(config["retrieval"]["bounded_cache_root"])),
        "bounded_cache_limit_bytes": int(config["retrieval"]["bounded_cache_max_bytes"]),
        "contains_credentials": False,
    }
    state.close()
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
