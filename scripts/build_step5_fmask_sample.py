#!/usr/bin/env python3
"""Build the deterministic TRAIN-only Step 5 Fmask validation sample."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def sensor_era(target_date: pd.Timestamp, config: dict[str, Any]) -> str:
    for name, bounds in config["sample"]["sensor_eras"].items():
        if pd.Timestamp(bounds["start"]) <= target_date < pd.Timestamp(bounds["end_exclusive"]):
            return name
    raise ValueError(f"Target date {target_date.date()} is outside configured sensor eras")


def deterministic_hash(seed: int, source_row_id: int) -> str:
    return hashlib.sha256(f"step5:{seed}:{source_row_id}".encode("utf-8")).hexdigest()


def assert_train_only(frame: pd.DataFrame, split_path: Path) -> None:
    con = duckdb.connect()
    con.register("sample", frame[["source_row_id"]])
    wrong, missing = con.execute(
        """
        SELECT count(*) FILTER (WHERE m.split <> 'train'),
               count(*) FILTER (WHERE m.source_row_id IS NULL)
        FROM sample s LEFT JOIN read_csv_auto(?, header=true) m USING (source_row_id)
        """,
        [str(split_path)],
    ).fetchone()
    con.close()
    if wrong or missing:
        raise ValueError(f"Step 5 sample has non-TRAIN={wrong}, missing manifest IDs={missing}")


def build_sample(config: dict[str, Any]) -> pd.DataFrame:
    source = ROOT / config["source_parquet"]
    if file_sha256(source) != config["source_sha256"]:
        raise SystemExit("STOP: immutable source SHA-256 mismatch")
    contract = load_yaml(ROOT / config["eo_contract"])
    if contract.get("contract_status") != "frozen" or contract.get("contract_version") != 1:
        raise SystemExit("STOP: configs/eo_contract_v1.yaml is not the frozen v1 contract")

    pool = pd.read_csv(ROOT / config["step4_availability"])
    pool["target_date"] = pd.to_datetime(pool["target_date"])
    pool["step4_proxy_group"] = pool["status"].eq("proxy_t4_available").map(
        {True: "proxy_qualified", False: "proxy_rejected"}
    )
    pool["sensor_era"] = [sensor_era(value, config) for value in pool["target_date"]]
    pool["selection_hash"] = [
        deterministic_hash(int(config["random_seed"]), int(value)) for value in pool["source_row_id"]
    ]

    # Round-robin by rank makes every populated year/class/season/proxy stratum
    # contribute before a second row is accepted from any one stratum.
    strata = ["year", "is_fire", "season", "step4_proxy_group"]
    pool["rank_in_step5_stratum"] = (
        pool.sort_values(["selection_hash", "source_row_id"])
        .groupby(strata, sort=True)
        .cumcount()
        .add(1)
    )
    desired = int(config["sample"]["desired_rows"])
    sample = pool.sort_values(
        ["rank_in_step5_stratum", "year", "is_fire", "season", "step4_proxy_group", "selection_hash"]
    ).head(desired).copy()
    sample["target_date"] = sample["target_date"].dt.strftime("%Y-%m-%d")
    sample["sample_selection_rule"] = "round_robin_hash_rank_year_class_season_proxy"

    if len(sample) != desired or sample["source_row_id"].nunique() != desired:
        raise ValueError("Step 5 sample size/uniqueness invariant failed")
    assert_train_only(sample, ROOT / config["primary_split"])
    required_proxy = set(config["sample"]["required_proxy_groups"])
    if set(sample["step4_proxy_group"]) != required_proxy:
        raise ValueError("Step 5 sample does not include both proxy-qualified and proxy-rejected rows")
    if set(sample["sensor_era"]) != set(config["sample"]["sensor_eras"]):
        raise ValueError("Step 5 sample does not cover every configured sensor era")

    ordered_columns = [
        "source_row_id", "is_fire", "year", "season", "spatial_group", "geographic_area",
        "target_date", "latitude", "longitude", "sensor_era", "step4_proxy_group",
        "status", "reason", "s30_candidates", "l30_candidates", "valid_candidates",
        "selected_source", "num_usable_timestamps", "selected_frame_count",
        "nearest_days_before_target", "qa_evaluation", "rank_in_step5_stratum",
        "selection_hash", "sample_selection_rule",
    ]
    sample = sample[ordered_columns].sort_values("source_row_id").reset_index(drop=True)
    output = ROOT / config["sample"]["output"]
    output.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output, index=False)
    return sample


def main() -> None:
    config = load_yaml(ROOT / "configs/step5_fmask_pilot.yaml")
    sample = build_sample(config)
    summary = {
        "rows": len(sample),
        "classes": sample.is_fire.value_counts().sort_index().to_dict(),
        "years": sample.year.value_counts().sort_index().to_dict(),
        "seasons": sample.season.value_counts().sort_index().to_dict(),
        "spatial_groups": int(sample.spatial_group.nunique()),
        "sensor_eras": sample.sensor_era.value_counts().sort_index().to_dict(),
        "proxy_groups": sample.step4_proxy_group.value_counts().sort_index().to_dict(),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
