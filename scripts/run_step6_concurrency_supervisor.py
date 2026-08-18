#!/usr/bin/env python3
"""Securely select and run the fixed Step 6 concurrency benchmark."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def spaced_four(values: list[str]) -> bool:
    selected: list[pd.Timestamp] = []
    for value in sorted({pd.Timestamp(item) for item in values}, reverse=True):
        if all(abs((value - prior).days) >= 5 for prior in selected):
            selected.append(value)
        if len(selected) == 4:
            return True
    return False


def choose_subset(state: sqlite3.Connection) -> pd.DataFrame:
    rows = state.execute(
        """SELECT * FROM row_state WHERE split='train' AND status='pending_fmask'
           ORDER BY CASE sensor_era WHEN 'l30_dominant' THEN 0 WHEN 'transition' THEN 1 ELSE 2 END,
                    spatial_group,target_date,source_row_id"""
    ).fetchall()
    selected: list[dict[str, object]] = []
    era_counts = defaultdict(int)
    groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        era = str(row["sensor_era"])
        if era_counts[era] >= 4 or str(row["spatial_group"]) in groups[era]:
            continue
        candidates = state.execute(
            """SELECT p.collection,p.acquisition_time,p.granule_cloud_percent
               FROM row_candidates c JOIN products p USING(product_id)
               WHERE c.source_row_id=? ORDER BY c.candidate_order""",
            (int(row["source_row_id"]),),
        ).fetchall()
        dates: dict[str, list[str]] = defaultdict(list)
        for candidate in candidates:
            cloud = candidate["granule_cloud_percent"]
            if cloud is not None and float(cloud) <= 10.0:
                dates[str(candidate["collection"])].append(str(candidate["acquisition_time"]))
        if not any(spaced_four(values) for values in dates.values()):
            continue
        selected.append(dict(row))
        era_counts[era] += 1
        groups[era].add(str(row["spatial_group"]))
        if all(era_counts[name] >= 4 for name in ["l30_dominant", "transition", "s30_available"]):
            break
    if len(selected) != 12:
        raise RuntimeError(f"Could not construct fixed 12-row proxy-qualified subset: {era_counts}")
    return pd.DataFrame(selected)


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
    state = sqlite3.connect(f"file:{ROOT / config['state']['database']}?mode=ro", uri=True)
    state.row_factory = sqlite3.Row
    subset_path = ROOT / "artifacts/step6/systems_concurrency_subset.csv"
    subset = choose_subset(state)
    state.close()
    subset.to_csv(subset_path, index=False)
    run_root = Path(config["retrieval"]["bounded_cache_root"]) / f"systems_concurrency_{int(time.time())}"
    outputs = {}
    try:
        for concurrency in [1, 2, 4, 8]:
            output = ROOT / f"artifacts/step6/systems_concurrency_{concurrency}.json"
            environment = os.environ.copy()
            environment["EARTHDATA_USERNAME"] = username
            environment["EARTHDATA_PASSWORD"] = password
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/run_step6_concurrency_benchmark.py"),
                    "--concurrency", str(concurrency),
                    "--subset", str(subset_path),
                    "--output", str(output),
                    "--cache-root", str(run_root / f"c{concurrency}"),
                ],
                cwd=ROOT, env=environment, check=False,
            )
            environment.pop("EARTHDATA_USERNAME", None)
            environment.pop("EARTHDATA_PASSWORD", None)
            if completed.returncode:
                raise SystemExit(completed.returncode)
            result = json.loads(output.read_text(encoding="utf-8"))
            outputs[str(concurrency)] = result
            if (
                result["HTTP_429s"]
                or result["HTTP_5xx_or_timeouts"]
                or result["transient_asset_errors"]
            ):
                break
        reference = next(iter(outputs.values()))["outcomes"]
        identical = all(result["outcomes"] == reference for result in outputs.values())
        if not identical:
            raise RuntimeError("Concurrency changed scientific outputs")
        summary = {
            "subset": str(subset_path),
            "rows": len(subset),
            "sensor_era_rows": subset.sensor_era.value_counts().sort_index().to_dict(),
            "scientific_outputs_identical": True,
            "results": {
                key: {name: value for name, value in result.items() if name != "outcomes"}
                for key, result in outputs.items()
            },
            "contains_credentials": False,
        }
        output = ROOT / "artifacts/step6/systems_concurrency_comparison.json"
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
