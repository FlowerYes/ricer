#!/usr/bin/env python3
"""Detached, resumable chunk supervisor for the Step 6 EO-only stage."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.step6_progress import write_progress  # noqa: E402
from prithvi.step6_state import connect  # noqa: E402


def load_credentials(fifo: Path) -> tuple[str, str]:
    with fifo.open("r", encoding="utf-8") as stream:
        username = stream.readline().rstrip("\n")
        password = stream.readline().rstrip("\n")
    fifo.unlink(missing_ok=True)
    try:
        fifo.parent.rmdir()
    except OSError:
        pass
    if not username or not password:
        raise RuntimeError("Earthdata credentials were not supplied")
    return username, password


def runnable_rows(state: Any, maximum_attempts: int, minimum_year: int | None) -> int:
    query = """SELECT count(*) FROM row_state
               WHERE status IN ('pending_fmask','retryable_failure') AND attempt_count<?"""
    parameters: list[Any] = [maximum_attempts]
    if minimum_year is not None:
        query += " AND year>=?"
        parameters.append(int(minimum_year))
    return int(state.execute(
        query,
        parameters,
    ).fetchone()[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--credential-fifo", type=Path)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--backend", choices=["nasa", "planetary_computer"], default="nasa")
    parser.add_argument("--minimum-year", type=int)
    parser.add_argument("--io-workers", type=int, default=1)
    parser.add_argument("--progress-output", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text(encoding="utf-8"))
    process_limit = int(config["retrieval"]["maximum_rows_per_process"])
    if not 1 <= args.chunk_size <= process_limit:
        raise SystemExit("STOP: unattended chunk size exceeds the bounded runner limit")
    if args.backend == "planetary_computer" and (args.minimum_year is None or args.minimum_year < 2020):
        raise SystemExit("STOP: Planetary Computer unattended mode requires a 2020+ scope")
    if args.backend == "nasa":
        if args.credential_fifo is None:
            raise SystemExit("STOP: NASA unattended mode requires --credential-fifo")
        username, password = load_credentials(args.credential_fifo)
    else:
        username = password = ""
    state = connect(ROOT / config["state"]["database"])
    maximum_attempts = int(config["state"]["maximum_total_row_attempts"])
    progress_output = args.progress_output
    if progress_output is not None and not progress_output.is_absolute():
        progress_output = ROOT / progress_output
    write_progress(
        state, ROOT, config, "RUNNING",
        minimum_year=args.minimum_year, output_path=progress_output,
    )
    first_chunk = True
    try:
        while runnable_rows(state, maximum_attempts, args.minimum_year):
            chunk_size = 1 if first_chunk else args.chunk_size
            first_chunk = False
            environment = os.environ.copy()
            if args.backend == "nasa":
                environment["EARTHDATA_USERNAME"] = username
                environment["EARTHDATA_PASSWORD"] = password
            command = [
                sys.executable,
                str(ROOT / "scripts/run_step6_retrieval.py"),
                "--max-new-rows", str(chunk_size),
                "--backend", args.backend,
                "--io-workers", str(args.io_workers),
            ]
            if args.minimum_year is not None:
                command.extend(["--minimum-year", str(args.minimum_year)])
            if progress_output is not None:
                command.extend(["--progress-output", str(progress_output)])
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=environment,
                check=False,
            )
            environment.pop("EARTHDATA_USERNAME", None)
            environment.pop("EARTHDATA_PASSWORD", None)
            if completed.returncode:
                write_progress(
                    state,
                    ROOT,
                    config,
                    "FAILED",
                    last_error=f"retrieval_child_exit_{completed.returncode}",
                    minimum_year=args.minimum_year,
                    output_path=progress_output,
                )
                raise SystemExit(completed.returncode)
            write_progress(
                state, ROOT, config, "RUNNING",
                minimum_year=args.minimum_year, output_path=progress_output,
            )
            time.sleep(2)
        terminal = int(state.execute(
            """SELECT count(*) FROM row_state
               WHERE status IN ('terminal_ineligible','embedding_complete')"""
            + ("" if args.minimum_year is None else " AND year>=?"),
            () if args.minimum_year is None else (int(args.minimum_year),),
        ).fetchone()[0])
        rows_total = int(state.execute(
            "SELECT count(*) FROM row_state" + ("" if args.minimum_year is None else " WHERE year>=?"),
            () if args.minimum_year is None else (int(args.minimum_year),),
        ).fetchone()[0])
        status = "COMPLETE" if terminal == rows_total else "FAILED"
        error = None if status == "COMPLETE" else "no_runnable_rows_before_full_terminal_state"
        write_progress(
            state, ROOT, config, status, last_error=error,
            minimum_year=args.minimum_year, output_path=progress_output,
        )
    finally:
        username = ""
        password = ""
        state.close()
        for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
            os.environ.pop(name, None)


if __name__ == "__main__":
    main()
