#!/usr/bin/env python3
"""Reuse validated Step 5 evidence without regenerating completed embeddings."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.step6_state import (  # noqa: E402
    connect,
    mark_terminal_ineligible,
    state_counts,
    store_complete_embedding,
)


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def frame_record(row: Any) -> dict[str, Any]:
    return {
        "frame_index": int(row.frame_index),
        "product_id": str(row.product_id),
        "collection": str(row.collection),
        "acquisition_time": str(row.eo_acquisition_time),
        "acquisition_date": str(row.eo_acquisition_date),
        "days_before_target": int(row.days_before_target),
        "valid_fraction": float(row.valid_fraction),
        "cloud_fraction": float(row.cloud_fraction),
        "cloud_shadow_fraction": float(row.cloud_shadow_fraction),
        "snow_fraction": float(row.snow_fraction),
        "nodata_fraction": float(row.nodata_fraction),
        "water_fraction": float(row.water_fraction),
        "chip_sha256": str(row.chip_sha256),
        "fmask_sha256": str(row.fmask_sha256),
        "preprocessing_version": "eo_contract_v1",
        "eo_contract_version": 1,
    }


def seed_fmask_cache(config: dict[str, Any]) -> int:
    source = ROOT / config["retrieval"]["seed_step5_fmask_cache"]
    destination = Path(config["retrieval"]["fmask_window_cache_directory"])
    destination.mkdir(parents=True, exist_ok=True)
    created = 0
    for path in source.glob("*.npz"):
        target = destination / path.name
        if target.exists():
            continue
        try:
            os.link(path, target)
        except OSError:
            target.write_bytes(path.read_bytes())
        created += 1
    return created


def main() -> None:
    config = load_yaml(ROOT / "configs/step6_matched_benchmark.yaml")
    state = connect(ROOT / config["state"]["database"])
    embeddings = pq.read_table(ROOT / config["retrieval"]["seed_step5_embeddings"]).to_pandas()
    frames = pd.read_csv(ROOT / config["retrieval"]["seed_step5_frames"])
    reused = 0
    for record in embeddings.itertuples(index=False):
        source_row_id = int(record.source_row_id)
        exists = state.execute(
            "SELECT 1 FROM row_state WHERE source_row_id=?", (source_row_id,)
        ).fetchone()
        if not exists:
            raise ValueError("A validated Step 5 embedding is outside the Step 6 primary population")
        group = frames[frames.source_row_id == source_row_id].sort_values("frame_index")
        store_complete_embedding(
            state,
            source_row_id,
            np.asarray(record.t4_embedding, dtype=np.float32),
            [frame_record(row) for row in group.itertuples(index=False)],
            provenance_source="reused_validated_step5",
        )
        reused += 1

    availability = pd.read_csv(
        ROOT / "artifacts/step5_true_t4_availability.csv",
        usecols=["source_row_id", "t4_available", "failure_reason", "catalog_candidate_count", "asset_error_count"],
    )
    terminal_reused = 0
    for row in availability.itertuples(index=False):
        if bool(row.t4_available) or int(row.asset_error_count) != 0:
            continue
        mark_terminal_ineligible(
            state,
            int(row.source_row_id),
            str(row.failure_reason),
            candidate_count=int(row.catalog_candidate_count),
        )
        state.execute(
            "UPDATE row_state SET provenance_source='reused_validated_step5' WHERE source_row_id=?",
            (int(row.source_row_id),),
        )
        state.commit()
        terminal_reused += 1
    state.commit()
    fmask_files = seed_fmask_cache(config)
    counts = state_counts(state)
    state.close()
    print(json.dumps({
        "embedding_rows_reused": reused,
        "terminal_ineligible_rows_reused": terminal_reused,
        "fmask_cache_files_seeded": fmask_files,
        "state_counts": counts,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
