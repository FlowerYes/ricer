#!/usr/bin/env python3
"""Secure supervisor for the fixed-subset rasterio/rioxarray benchmark."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--credential-fifo", type=Path, required=True)
    args = parser.parse_args()
    with args.credential_fifo.open("r", encoding="utf-8") as stream:
        username = stream.readline().rstrip("\n")
        password = stream.readline().rstrip("\n")
    args.credential_fifo.unlink(missing_ok=True)
    try:
        args.credential_fifo.parent.rmdir()
    except OSError:
        pass
    if not username or not password:
        raise RuntimeError("Earthdata credentials were not supplied")
    config = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text(encoding="utf-8"))
    subset = ROOT / "artifacts/step6/cache_benchmark_subset.csv"
    frame = pd.read_csv(subset)
    state = sqlite3.connect(f"file:{ROOT / config['state']['database']}?mode=ro", uri=True)
    statuses = state.execute(
        f"SELECT split,status,count(*) FROM row_state WHERE source_row_id IN ({','.join('?' for _ in frame.source_row_id)}) GROUP BY split,status",
        frame.source_row_id.astype(int).tolist(),
    ).fetchall()
    state.close()
    if statuses != [("train", "pending_fmask", len(frame))]:
        raise RuntimeError(f"Established benchmark subset changed: {statuses}")
    run_root = Path(config["retrieval"]["bounded_cache_root"]) / f"rioxarray_benchmark_{int(time.time())}"
    results: dict[str, dict[str, object]] = {}
    baseline = None
    try:
        stopped = {"rasterio": False, "rioxarray_lock_false": False}
        for threads in [1, 2, 4, 8]:
            for implementation in ["rasterio", "rioxarray_lock_false"]:
                if stopped[implementation]:
                    continue
                output = ROOT / f"artifacts/step6/rioxarray_benchmark_{implementation}_{threads}.json"
                environment = os.environ.copy()
                environment["EARTHDATA_USERNAME"] = username
                environment["EARTHDATA_PASSWORD"] = password
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts/run_step6_rioxarray_benchmark.py"),
                        "--implementation", implementation,
                        "--threads", str(threads),
                        "--subset", str(subset),
                        "--output", str(output),
                        "--cache-root", str(run_root / implementation / f"t{threads}"),
                    ],
                    cwd=ROOT, env=environment, check=False,
                )
                environment.pop("EARTHDATA_USERNAME", None)
                environment.pop("EARTHDATA_PASSWORD", None)
                if completed.returncode:
                    raise SystemExit(completed.returncode)
                result = json.loads(output.read_text(encoding="utf-8"))
                if baseline is None:
                    baseline = result
                result["scientific_equality"] = (
                    result["outcomes"] == baseline["outcomes"]
                    and result["array_hashes"] == baseline["array_hashes"]
                )
                result["speedup_versus_current"] = baseline["wall_seconds"] / result["wall_seconds"]
                results[f"{implementation}_t{threads}"] = result
                if (
                    result["HTTP_429s"]
                    or result["HTTP_403s"]
                    or result["HTTP_5xx"]
                    or result["timeouts"]
                    or result["transient_asset_errors"]
                ):
                    stopped[implementation] = True
        summary = {
            "subset": str(subset),
            "rows": len(frame),
            "native_chunk_shape": [256, 256],
            "results": {
                key: {name: value for name, value in result.items() if name not in {"outcomes", "array_hashes"}}
                for key, result in results.items()
            },
            "contains_credentials": False,
        }
        output = ROOT / "artifacts/step6/rioxarray_lock_false_comparison.json"
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(output)
        print(json.dumps(summary, sort_keys=True))
    finally:
        username = password = ""
        for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
            os.environ.pop(name, None)


if __name__ == "__main__":
    main()
