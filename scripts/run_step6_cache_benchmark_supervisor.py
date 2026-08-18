#!/usr/bin/env python3
"""Securely orchestrate the two bounded cache benchmark passes."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def credentials(path: Path) -> tuple[str, str]:
    with path.open("r", encoding="utf-8") as stream:
        username = stream.readline().rstrip("\n")
        password = stream.readline().rstrip("\n")
    path.unlink(missing_ok=True)
    try:
        path.parent.rmdir()
    except OSError:
        pass
    if not username or not password:
        raise RuntimeError("Earthdata credentials were not supplied")
    return username, password


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--credential-fifo", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=12)
    parser.add_argument(
        "--modes", nargs="+", choices=["current", "ordered", "corrected"],
        default=["current", "corrected"],
    )
    args = parser.parse_args()
    if not 4 <= args.rows <= 32:
        raise SystemExit("STOP: cache benchmark must contain 4-32 rows")
    config = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text(encoding="utf-8"))
    state = sqlite3.connect(f"file:{ROOT / config['state']['database']}?mode=ro", uri=True)
    state.row_factory = sqlite3.Row
    rows = state.execute(
        """SELECT source_row_id,split,target_date,latitude,longitude,spatial_group
           FROM row_state WHERE split='train'
           AND status IN ('pending_fmask','retryable_failure')
           ORDER BY spatial_group,target_date,source_row_id LIMIT ?""",
        (args.rows,),
    ).fetchall()
    state.close()
    subset = ROOT / "artifacts/step6/cache_benchmark_subset.csv"
    subset.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(row) for row in rows]).to_csv(subset, index=False)
    username, password = credentials(args.credential_fifo)
    outputs = {}
    benchmark_root = Path(config["retrieval"]["bounded_cache_root"]) / "cache_benchmark"
    try:
        for mode in args.modes:
            output = ROOT / f"artifacts/step6/cache_benchmark_{mode}.json"
            environment = os.environ.copy()
            environment["EARTHDATA_USERNAME"] = username
            environment["EARTHDATA_PASSWORD"] = password
            completed = subprocess.run(
                [
                    sys.executable, str(ROOT / "scripts/run_step6_cache_benchmark.py"),
                    "--mode", mode, "--subset", str(subset), "--output", str(output),
                    "--cache-root", str(benchmark_root / mode),
                ],
                cwd=ROOT, env=environment, check=False,
            )
            environment.pop("EARTHDATA_USERNAME", None)
            environment.pop("EARTHDATA_PASSWORD", None)
            if completed.returncode:
                raise SystemExit(completed.returncode)
            outputs[mode] = json.loads(output.read_text(encoding="utf-8"))
        scientific_outputs_identical = True
        reference = next(iter(outputs.values()))["outcomes"]
        if any(value["outcomes"] != reference for value in outputs.values()):
            scientific_outputs_identical = False
            raise RuntimeError("Cache benchmark mode changed scientific outputs")
        summary = {
            "subset": str(subset),
            "rows": args.rows,
            "scientific_outputs_identical": scientific_outputs_identical,
            "modes": {
                mode: {key: value for key, value in output.items() if key != "outcomes"}
                for mode, output in outputs.items()
            },
            "contains_credentials": False,
        }
        suffix = "_".join(args.modes)
        path = ROOT / f"artifacts/step6/cache_benchmark_comparison_{suffix}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)
        print(json.dumps(summary, sort_keys=True))
    finally:
        username = ""
        password = ""
        for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
            os.environ.pop(name, None)


if __name__ == "__main__":
    main()
