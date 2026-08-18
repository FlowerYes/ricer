#!/usr/bin/env python3
"""Freeze the label-free Step 6 retrieval population and grouped CMR plan."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json, build_bbox_discovery_plan  # noqa: E402
from prithvi.step6_state import connect, initialize_rows, metadata_value, state_counts  # noqa: E402


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sensor_era(value: pd.Timestamp, config: dict[str, Any]) -> str:
    for name, bounds in config["population"]["sensor_eras"].items():
        if pd.Timestamp(bounds["start"]) <= value < pd.Timestamp(bounds["end_exclusive"]):
            return str(name)
    raise ValueError(f"No frozen sensor era covers {value.date()}")


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def build_population(config: dict[str, Any]) -> pd.DataFrame:
    source = ROOT / config["source_parquet"]
    if sha256(source) != config["source_sha256"]:
        raise SystemExit("STOP: immutable source SHA-256 mismatch")
    contract = load_yaml(ROOT / config["eo_contract"])
    if contract.get("contract_version") != 1 or contract.get("contract_status") != "frozen":
        raise SystemExit("STOP: frozen EO contract integrity failure")

    split = pd.read_csv(ROOT / config["primary_split"], usecols=[
        "source_row_id", "split", "station_or_spatial_group"
    ])
    included = set(config["population"]["included_splits"])
    split = split[split.split.isin(included)].copy()
    connection = duckdb.connect()
    connection.register("primary_split", split)
    population = connection.execute(
        """
        SELECT
          CAST(p.file_row_number AS BIGINT) AS source_row_id,
          s.split,
          CAST(p.acq_date AS VARCHAR) AS target_date,
          CAST(p.latitude AS DOUBLE) AS latitude,
          CAST(p.longitude AS DOUBLE) AS longitude,
          CAST(p.year AS INTEGER) AS year,
          CAST(p.season AS VARCHAR) AS season,
          s.station_or_spatial_group AS spatial_group
        FROM read_parquet(?, file_row_number=true) p
        JOIN primary_split s ON s.source_row_id = p.file_row_number
        ORDER BY p.file_row_number
        """,
        [str(source)],
    ).df()
    connection.close()
    if len(population) != int(config["population"]["expected_rows"]):
        raise ValueError("Step 6 primary retrieval population size changed")
    if population.source_row_id.nunique() != len(population):
        raise ValueError("Step 6 retrieval population contains duplicate source IDs")
    if not set(population.split) == included:
        raise ValueError("Step 6 retrieval population does not cover all primary splits")
    if not population[["latitude", "longitude"]].map(pd.notna).all().all():
        raise ValueError("Step 6 retrieval population has missing coordinates")
    dates = pd.to_datetime(population.target_date)
    population["target_date"] = dates.dt.strftime("%Y-%m-%d")
    population["sensor_era"] = [sensor_era(value, config) for value in dates]
    if "is_fire" in population.columns or "target" in population.columns:
        raise AssertionError("Target label entered the Step 6 EO retrieval population")
    return population


def main() -> None:
    config = load_yaml(ROOT / "configs/step6_matched_benchmark.yaml")
    contract = load_yaml(ROOT / config["eo_contract"])
    population = build_population(config)
    output = ROOT / config["population"]["output"]
    atomic_parquet(output, population)

    planning = population.copy()
    planning["s30_candidates"] = 0
    planning["l30_candidates"] = 0
    plan = build_bbox_discovery_plan(planning, contract, config["catalog"])
    # Step 6 materializes by (year, spatial_group), so embedding hundreds of
    # thousands of row IDs into the request plan is unnecessary.
    for group in plan["groups"]:
        group.pop("source_row_ids", None)
    atomic_json(ROOT / config["catalog"]["grouped_plan_output"], plan)

    state = connect(ROOT / config["state"]["database"])
    inserted = initialize_rows(state, population.to_dict("records"))
    metadata_value(state, "source_sha256", config["source_sha256"])
    metadata_value(state, "eo_contract_version", int(contract["contract_version"]))
    metadata_value(state, "population_parquet_sha256", sha256(output))
    counts = state_counts(state)
    state.close()
    print(json.dumps({
        "population_rows": len(population),
        "split_counts": population.split.value_counts().sort_index().to_dict(),
        "group_count": plan["root_group_count"],
        "state_rows_inserted": inserted,
        "state_counts": counts,
        "contains_target_label": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
