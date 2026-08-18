#!/usr/bin/env python3
"""Detached chunk supervisor for the frozen Step 6 v2 bounded cohort."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.step6_state import connect, transaction  # noqa: E402
from prithvi.v2_bounded import export_v2_artifacts, write_v2_progress  # noqa: E402


STATE = ROOT / "artifacts/step6/v2_bounded_state.sqlite"
PROGRESS = ROOT / "artifacts/step6/v2_bounded_progress.json"
EMBEDDINGS = ROOT / "artifacts/step6/v2_bounded_embeddings.parquet"
PROVENANCE = ROOT / "artifacts/step6/v2_bounded_provenance.parquet"


def runnable(state: object) -> int:
    return int(
        state.execute(
            """SELECT count(*) FROM row_state WHERE year>=2020
               AND status IN ('pending_fmask','retryable_failure') AND attempt_count<3"""
        ).fetchone()[0]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--io-workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.chunk_size <= 512:
        raise SystemExit("STOP: bounded v2 chunk size must be between 1 and 512")
    if args.io_workers != 8:
        raise SystemExit("STOP: approved bounded v2 unattended configuration requires 8 workers")
    state = connect(STATE)
    if int(state.execute("SELECT count(*) FROM row_state WHERE year<2020").fetchone()[0]):
        raise SystemExit("STOP: historical row entered the bounded v2 state")
    with transaction(state):
        state.execute(
            """UPDATE v2_counters SET run_started_at=COALESCE(run_started_at,?),last_error=NULL
               WHERE singleton=1""",
            (datetime.now(timezone.utc).isoformat(),),
        )
    write_v2_progress(state, PROGRESS, "RUNNING")
    first_chunk = True
    try:
        while runnable(state):
            size = min(runnable(state), 8 if first_chunk else args.chunk_size)
            first_chunk = False
            command = [
                sys.executable,
                str(ROOT / "scripts/run_step6_v2_bounded_retrieval.py"),
                "--max-new-rows", str(size),
                "--io-workers", str(args.io_workers),
                "--state-database", str(STATE),
                "--progress-output", str(PROGRESS),
            ]
            completed = subprocess.run(command, cwd=ROOT, check=False)
            if completed.returncode:
                write_v2_progress(
                    state,
                    PROGRESS,
                    "FAILED",
                    last_error=f"v2_bounded_child_exit_{completed.returncode}",
                )
                raise SystemExit(completed.returncode)
            export_v2_artifacts(state, EMBEDDINGS, PROVENANCE)
            write_v2_progress(state, PROGRESS, "RUNNING")
            time.sleep(2)
        rows_total = int(state.execute("SELECT count(*) FROM row_state").fetchone()[0])
        terminal = int(
            state.execute(
                """SELECT count(*) FROM row_state
                   WHERE status IN ('terminal_ineligible','embedding_complete')"""
            ).fetchone()[0]
        )
        retryable = int(
            state.execute(
                "SELECT count(*) FROM row_state WHERE status IN ('processing','retryable_failure','pending_fmask')"
            ).fetchone()[0]
        )
        status = "COMPLETE" if terminal == rows_total and retryable == 0 else "FAILED"
        error = None if status == "COMPLETE" else "no_runnable_rows_before_full_terminal_state"
        export_v2_artifacts(state, EMBEDDINGS, PROVENANCE)
        write_v2_progress(state, PROGRESS, status, last_error=error)
    finally:
        state.close()


if __name__ == "__main__":
    main()
