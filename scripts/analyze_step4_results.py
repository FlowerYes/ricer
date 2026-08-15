#!/usr/bin/env python3
"""Summarize bounded EO availability bias and estimate scale without retrieval."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml


ROOT = Path(__file__).resolve().parents[1]


def rate_summary(frame: pd.DataFrame, variable: str) -> pd.DataFrame:
    rows = []
    for value, group in frame.groupby(variable, dropna=False):
        nearest = group.loc[group.nearest_days_before_target.notna(), "nearest_days_before_target"]
        rows.append(
            {
                "variable": variable,
                "value": value,
                "rows": len(group),
                "t4_proxy_success_rate": float((group.status == "proxy_t4_available").mean()),
                "qa_proxy_rejection_rate": float((group.status == "proxy_no_clear_candidates").mean()),
                "no_imagery_rate": float(group.status.isin(["archive_unavailable", "no_catalog_imagery"]).mean()),
                "insufficient_frame_rate": float((group.status == "proxy_insufficient_frames").mean()),
                "median_nearest_days_before_target": float(nearest.median()) if len(nearest) else None,
                "median_usable_timestamps": float(group.num_usable_timestamps.median()),
            }
        )
    return pd.DataFrame(rows)


def year_rate_map(availability: pd.DataFrame) -> dict[int, float]:
    return availability.groupby("year").apply(lambda group: float((group.status == "proxy_t4_available").mean())).to_dict()


def scope_counts() -> tuple[pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect()
    source = str((ROOT / "fire_dataset_v1.0.0.parquet").resolve()).replace("'", "''")
    split = str((ROOT / "artifacts/splits/spatiotemporal_primary.csv").resolve()).replace("'", "''")
    con.execute(f"CREATE VIEW source AS SELECT * FROM read_parquet('{source}',file_row_number=true)")
    con.execute(f"CREATE VIEW primary_split AS SELECT * FROM read_csv_auto('{split}',header=true)")
    primary = con.execute(
        "SELECT split,year,count(*)::BIGINT AS row_count FROM primary_split "
        "WHERE split IN ('train','validation','test') GROUP BY split,year ORDER BY year,split"
    ).fetchdf()
    all_source = con.execute(
        "SELECT year,count(*)::BIGINT AS row_count,count(*) FILTER(WHERE CAST(acq_date AS DATE)>DATE '2013-04-11')::BIGINT AS eligible_rows "
        "FROM source GROUP BY year ORDER BY year"
    ).fetchdf()
    con.close()
    return primary, all_source


def estimate_scope(
    name: str,
    year_counts: dict[int, int],
    rates: dict[int, float],
    post2020_rate: float,
    reflectance_bytes: float,
    qa_bytes: float,
    embedding_bytes: float,
    seconds_per_row: float,
) -> dict[str, Any]:
    expected = 0.0
    for year, rows in year_counts.items():
        rate = rates.get(year, post2020_rate)
        expected += rows * rate
    served = int(round(expected))
    candidates = int(sum(year_counts.values()))
    frames = served * 4
    reflectance = frames * reflectance_bytes
    qa = frames * qa_bytes
    embeddings = served * embedding_bytes
    inference_seconds = served * seconds_per_row
    return {
        "scope": name,
        "candidate_rows": candidates,
        "expected_served_rows": served,
        "expected_success_rate": served / candidates if candidates else 0,
        "timestamp_chips": frames,
        "reflectance_storage_bytes": int(round(reflectance)),
        "qa_storage_bytes": int(round(qa)),
        "download_volume_bytes": int(round(reflectance + qa)),
        "embedding_storage_bytes_float32_payload": int(round(embeddings)),
        "catalog_queries": candidates,
        "asset_range_read_streams": frames * 7,
        "prithvi_inference_seconds": inference_seconds,
        "prithvi_gpu_hours": inference_seconds / 3600,
    }


def main() -> None:
    availability_path = ROOT / "artifacts/eo_availability_sample.csv"
    availability = pd.read_csv(availability_path)
    if (availability.status == "catalog_error").any():
        raise ValueError("Availability sample still contains catalog errors")
    availability["geographic_area"] = [
        f"lat_{math.floor(lat / 2) * 2:+03d}_{math.floor(lat / 2) * 2 + 2:+03d}__lon_{math.floor(lon / 2) * 2:+03d}_{math.floor(lon / 2) * 2 + 2:+03d}"
        for lat, lon in zip(availability.latitude, availability.longitude)
    ]
    availability.to_csv(availability_path, index=False)

    summaries = pd.concat(
        [
            rate_summary(availability, variable)
            for variable in ["is_fire", "year", "season", "spatial_group", "geographic_area"]
        ],
        ignore_index=True,
    )
    summaries.to_csv(ROOT / "artifacts/eo_availability_bias_summary.csv", index=False)

    temporal_metrics = json.loads((ROOT / "artifacts/step4_temporal_metrics.json").read_text(encoding="utf-8"))
    temporal_metrics["runtime_ratio_basis"] = "median per-row latency to reduce first-call GPU warm-up distortion"
    temporal_metrics["t4_to_t1_runtime_ratio"] = (
        temporal_metrics["t4"]["median_seconds"] / temporal_metrics["t1"]["median_seconds"]
    )
    (ROOT / "artifacts/step4_temporal_metrics.json").write_text(
        json.dumps(temporal_metrics, indent=2) + "\n", encoding="utf-8"
    )
    frames = pd.read_csv(ROOT / "artifacts/step4_temporal_frames.csv")
    reflectance_bytes = float(frames.drop_duplicates("cache_key").chip_bytes.mean())
    qa_bytes = float(frames.drop_duplicates("cache_key").fmask_bytes.mean())
    embedding_payload_bytes = 192 * 4
    seconds_per_row = float(temporal_metrics["t4"]["median_seconds"])
    primary, all_source = scope_counts()
    rates = year_rate_map(availability)
    post2020_rate = float(np.mean([rates[year] for year in rates if year >= 2016]))

    scope_a = primary[primary.split == "train"].set_index("year").row_count.astype(int).to_dict()
    scope_b = primary.set_index("year").row_count.astype(int).to_dict()
    scope_c = all_source.set_index("year").eligible_rows.astype(int).to_dict()
    estimates = [
        estimate_scope("A_primary_train", scope_a, rates, post2020_rate, reflectance_bytes, qa_bytes, embedding_payload_bytes, seconds_per_row),
        estimate_scope("B_primary_train_validation_test", scope_b, rates, post2020_rate, reflectance_bytes, qa_bytes, embedding_payload_bytes, seconds_per_row),
        estimate_scope("C_all_source_temporally_eligible", scope_c, rates, post2020_rate, reflectance_bytes, qa_bytes, embedding_payload_bytes, seconds_per_row),
    ]
    pd.DataFrame(estimates).to_csv(ROOT / "artifacts/eo_scale_estimates.csv", index=False)

    nearest = availability.loc[availability.nearest_days_before_target.notna(), "nearest_days_before_target"]
    overall = {
        "availability_sample_rows": len(availability),
        "sample_years": sorted(int(value) for value in availability.year.unique()),
        "sample_spatial_groups": int(availability.spatial_group.nunique()),
        "sample_geographic_areas_2deg": int(availability.geographic_area.nunique()),
        "status_counts": availability.status.value_counts().to_dict(),
        "t4_proxy_success_rate": float((availability.status == "proxy_t4_available").mean()),
        "qa_proxy_rejection_rate": float((availability.status == "proxy_no_clear_candidates").mean()),
        "no_imagery_rate": float(availability.status.isin(["archive_unavailable", "no_catalog_imagery"]).mean()),
        "insufficient_frame_rate": float((availability.status == "proxy_insufficient_frames").mean()),
        "median_nearest_days_before_target": float(nearest.median()),
        "median_usable_timestamps": float(availability.num_usable_timestamps.median()),
        "mean_reflectance_chip_bytes": reflectance_bytes,
        "mean_qa_chip_bytes": qa_bytes,
        "post2020_extrapolation_rate": post2020_rate,
        "scope_counts_primary": primary.to_dict("records"),
        "scope_counts_all_source": all_source.to_dict("records"),
        "scale_estimates": estimates,
    }
    (ROOT / "artifacts/step4_summary_metrics.json").write_text(json.dumps(overall, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
