#!/usr/bin/env python3
"""Freeze and initialize the deterministic 20k Step 6 v2 benchmark cohort."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_state import connect, initialize_rows, metadata_value, transaction, utc_now  # noqa: E402


COHORT = ROOT / "artifacts/step6/v2_bounded_cohort.csv"
SUMMARY = ROOT / "artifacts/step6/v2_bounded_cohort_summary.json"
STATE = ROOT / "artifacts/step6/v2_bounded_state.sqlite"
TARGET_SIZE = 20_000
SEED = 20260817
STRATA = ["split", "is_fire", "year", "spatial_group", "sensor_composition", "v2_t4_available"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def proportional_sample(frame: pd.DataFrame) -> pd.DataFrame:
    counts = frame.groupby(STRATA, dropna=False, sort=True).size().rename("population").reset_index()
    ideal = counts.population * TARGET_SIZE / len(frame)
    counts["take"] = np.floor(ideal).astype(int)
    counts["remainder"] = ideal - counts["take"]
    remaining = TARGET_SIZE - int(counts["take"].sum())
    counts = counts.sort_values(STRATA).reset_index(drop=True)
    counts["tie"] = counts.apply(
        lambda row: hashlib.sha256(
            ("step6-v2-bounded-stratum:" + ":".join(str(row[name]) for name in STRATA)).encode()
        ).hexdigest(),
        axis=1,
    )
    bonus = counts.sort_values(["remainder", "tie"], ascending=[False, True]).head(remaining).index
    counts.loc[bonus, "take"] += 1
    allocations = {
        tuple(getattr(row, name) for name in STRATA): int(row.take)
        for row in counts.itertuples(index=False)
    }
    selected = []
    for key, group in frame.groupby(STRATA, dropna=False, sort=True):
        take = allocations[tuple(key)]
        ordered = group.assign(
            _hash=group.source_row_id.map(
                lambda value: hashlib.sha256(
                    f"step6-v2-bounded:{SEED}:{int(value)}".encode()
                ).hexdigest()
            )
        ).sort_values(["_hash", "source_row_id"])
        selected.append(ordered.head(take).drop(columns="_hash"))
    result = pd.concat(selected, ignore_index=True).sort_values("source_row_id").reset_index(drop=True)
    if len(result) != TARGET_SIZE or result.source_row_id.nunique() != TARGET_SIZE:
        raise RuntimeError("Deterministic cohort allocation did not produce exactly 20,000 unique rows")
    return result


def distribution(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    result = frame.groupby(columns, dropna=False, sort=True).size().rename("rows").reset_index()
    return result.to_dict("records")


def seed_state(cohort: pd.DataFrame, contract: dict[str, Any], cohort_sha: str) -> None:
    if STATE.exists():
        existing = connect(STATE)
        try:
            stored = existing.execute("SELECT value FROM metadata WHERE key='v2_bounded_cohort_sha256'").fetchone()
            if stored is None or json.loads(stored[0]) != cohort_sha:
                raise RuntimeError("Existing bounded v2 state does not match the frozen cohort")
            if int(existing.execute("SELECT count(*) FROM row_state").fetchone()[0]) != TARGET_SIZE:
                raise RuntimeError("Existing bounded v2 state row count changed")
            return
        finally:
            existing.close()

    main_config = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text())
    source = sqlite3.connect(
        f"file:{ROOT / main_config['state']['database']}?mode=ro", uri=True
    )
    source.row_factory = sqlite3.Row
    state = connect(STATE)
    try:
        ids = [int(value) for value in cohort.source_row_id]
        source_rows: list[dict[str, Any]] = []
        for start in range(0, len(ids), 800):
            batch = ids[start:start + 800]
            placeholders = ",".join("?" for _ in batch)
            source_rows.extend(
                dict(row) for row in source.execute(
                    f"SELECT * FROM row_state WHERE source_row_id IN ({placeholders})", batch
                )
            )
        if len(source_rows) != TARGET_SIZE:
            raise RuntimeError("A frozen cohort row is absent from the preserved materialization")
        initialize_rows(state, source_rows)
        eligible = cohort.loc[cohort.v2_t4_available.astype(bool)]
        ineligible_ids = [
            ("metadata_proxy_fewer_than_four_spaced_frames", utc_now(), int(value))
            for value in cohort.loc[~cohort.v2_t4_available.astype(bool), "source_row_id"]
        ]
        with transaction(state):
            state.execute("UPDATE row_state SET status='pending_fmask'")
            state.executemany(
                """UPDATE row_state SET status='terminal_ineligible',terminal_reason=?,
                   candidate_count=0,selected_frame_count=0,provenance_source='eo_contract_v2_local_selector',
                   updated_at=? WHERE source_row_id=?""",
                ineligible_ids,
            )

        selected_associations: list[tuple[int, str, int]] = []
        product_ids: set[str] = set()
        for row in eligible.itertuples(index=False):
            products = str(row.selected_product_ids).split("|")
            if len(products) != 4 or len(set(products)) != 4:
                raise RuntimeError("Eligible bounded row does not contain an exact unique T4")
            for index, product_id in enumerate(products):
                selected_associations.append((int(row.source_row_id), product_id, index))
                product_ids.add(product_id)
        product_rows: list[tuple[Any, ...]] = []
        ordered_products = sorted(product_ids)
        for start in range(0, len(ordered_products), 800):
            batch = ordered_products[start:start + 800]
            placeholders = ",".join("?" for _ in batch)
            product_rows.extend(
                tuple(row) for row in source.execute(
                    f"""SELECT product_id,collection,acquisition_time,assets_json,
                               granule_cloud_percent,stable_item_url FROM products
                        WHERE product_id IN ({placeholders})""",
                    batch,
                )
            )
        if len(product_rows) != len(product_ids):
            raise RuntimeError("A selected v2 HLS product is missing from materialization")
        with transaction(state):
            state.executemany(
                """INSERT INTO products(product_id,collection,acquisition_time,assets_json,
                   granule_cloud_percent,stable_item_url) VALUES(?,?,?,?,?,?)""",
                product_rows,
            )
            state.executemany(
                "INSERT INTO row_candidates(source_row_id,product_id,candidate_order) VALUES(?,?,?)",
                selected_associations,
            )
            state.executescript(
                """CREATE TABLE IF NOT EXISTS v2_counters(
                       singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                       requests INTEGER NOT NULL DEFAULT 0,
                       bytes_transferred INTEGER NOT NULL DEFAULT 0,
                       errors INTEGER NOT NULL DEFAULT 0,
                       throttles INTEGER NOT NULL DEFAULT 0,
                       retries INTEGER NOT NULL DEFAULT 0,
                       run_started_at TEXT,
                       last_error TEXT
                   );
                   INSERT OR IGNORE INTO v2_counters(singleton) VALUES(1);"""
            )
        metadata_value(state, "eo_contract_version", 2)
        metadata_value(state, "eo_contract_path", "configs/eo_contract_v2.yaml")
        metadata_value(state, "v2_bounded_cohort_sha256", cohort_sha)
        metadata_value(state, "v2_bounded_rows_total", TARGET_SIZE)
        metadata_value(state, "v2_bounded_eligible_total", len(eligible))
        metadata_value(state, "source_materialization_read_only", main_config["state"]["database"])
    finally:
        state.close()
        source.close()


def main() -> None:
    contract = yaml.safe_load((ROOT / "configs/eo_contract_v2.yaml").read_text())
    if contract["contract_version"] != 2 or not contract["contract_status"].startswith("approved"):
        raise SystemExit("STOP: approved eo_contract_v2 is unavailable")
    selection = pd.read_parquet(ROOT / "artifacts/step6/v2_2020_selection.parquet")
    source = pd.read_parquet(ROOT / "fire_dataset_v1.0.0.parquet", columns=["row_id", "is_fire"])
    source = source.rename(columns={"row_id": "source_row_id"})
    primary = pd.read_csv(
        ROOT / "artifacts/splits/spatiotemporal_primary.csv",
        usecols=["source_row_id", "split", "target", "year", "station_or_spatial_group"],
    )
    frame = selection.merge(source, on="source_row_id", validate="one_to_one")
    frame["year"] = pd.to_datetime(frame.target_date).dt.year.astype(int)
    check = frame.merge(primary, on="source_row_id", suffixes=("", "_primary"), validate="one_to_one")
    if not (check.split == check.split_primary).all():
        raise RuntimeError("Primary split membership changed")
    if not (check.is_fire.astype(int) == check.target.astype(int)).all():
        raise RuntimeError("Source labels no longer match the frozen split manifest")
    if not (check.year == check.year_primary).all() or int(check.year.min()) < 2020:
        raise RuntimeError("Historical or year-mismatched row entered the 2020+ source population")
    frame = frame.sort_values("source_row_id").reset_index(drop=True)
    cohort = proportional_sample(frame)
    columns = [
        "source_row_id", "split", "target_date", "year", "latitude", "longitude",
        "spatial_group", "is_fire", "v2_t4_available", "selected_product_ids",
        "selected_collections", "selected_acquisition_times", "selected_acquisition_dates",
        "sensor_composition", "selection_failure_reason",
    ]
    temporary = COHORT.with_suffix(".csv.tmp")
    cohort[columns].to_csv(temporary, index=False)
    temporary.replace(COHORT)
    cohort_sha = sha256_file(COHORT)
    split_counts = cohort.groupby("split").size().to_dict()
    summary = {
        "status": "FROZEN",
        "selection_algorithm": "Hamilton proportional allocation over split,class,year,spatial_group,sensor_composition,v2_eligibility then seeded SHA-256 ordering",
        "random_seed": SEED,
        "population_rows": len(frame),
        "total_rows": len(cohort),
        "split_counts": {str(key): int(value) for key, value in split_counts.items()},
        "class_prevalence_by_split": [
            dict(row) for row in (
                cohort.groupby(["split", "is_fire"]).size().rename("rows").reset_index()
                .assign(prevalence=lambda value: value.rows / value.groupby("split").rows.transform("sum"))
                .to_dict("records")
            )
        ],
        "year_distribution": distribution(cohort, ["split", "year"]),
        "spatial_group_coverage": {
            "unique_groups": int(cohort.spatial_group.nunique()),
            "by_split": {str(key): int(value) for key, value in cohort.groupby("split").spatial_group.nunique().items()},
            "distribution": distribution(cohort, ["split", "spatial_group"]),
        },
        "sensor_composition": distribution(cohort, ["split", "sensor_composition"]),
        "v2_eligible_rows": int(cohort.v2_t4_available.sum()),
        "v2_terminally_ineligible_rows": int((~cohort.v2_t4_available.astype(bool)).sum()),
        "cohort_sha256": cohort_sha,
        "contains_target_labels": True,
        "retrieval_state_contains_target_labels": False,
        "contains_credentials": False,
    }
    atomic_json(SUMMARY, summary)
    seed_state(cohort, contract, cohort_sha)
    print(json.dumps({"total": len(cohort), "splits": split_counts, "sha256": cohort_sha}, sort_keys=True))


if __name__ == "__main__":
    main()
