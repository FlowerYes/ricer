#!/usr/bin/env python3
"""Build bounded public CMR metadata and reuse evidence for Step 5."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.authenticated_hls import proxy_accepts, query_cmr_candidates  # noqa: E402
from prithvi.eo_retrieval import Observation  # noqa: E402


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def spaced(candidate: Any, selected: list[Any], minimum_days: int) -> bool:
    return all(abs((candidate.acquisition_time.date() - other.acquisition_time.date()).days) >= minimum_days for other in selected)


def proxy_select(candidates: list[Any], contract: dict[str, Any]) -> list[Any]:
    selected: list[Any] = []
    for collection in contract["temporal_selection_rule"]["collection_order"]:
        ordered = sorted(
            (item for item in candidates if item.collection == collection and proxy_accepts(item, contract)),
            key=lambda item: (-item.acquisition_time.timestamp(), item.product_id),
        )
        for candidate in ordered:
            if spaced(candidate, selected, int(contract["minimum_frame_separation_days"])):
                selected.append(candidate)
                if len(selected) == int(contract["num_frames"]):
                    return sorted(selected, key=lambda item: item.acquisition_time)
    return sorted(selected, key=lambda item: item.acquisition_time)


def query_record(record: dict[str, Any], contract: dict[str, Any], config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    observation = Observation(
        int(record["source_row_id"]), float(record["latitude"]), float(record["longitude"]), str(record["target_date"])
    )
    candidates, catalog_seconds, discovery_seconds, request_metrics = query_cmr_candidates(
        observation, contract, config["catalog"]
    )
    selected = proxy_select(candidates, contract)
    selected_index = {item.product_id: index for index, item in enumerate(selected)}
    target = date.fromisoformat(observation.target_date)
    rows = []
    for candidate in candidates:
        product_parts = candidate.product_id.split(".")
        tile = product_parts[2] if len(product_parts) > 2 else ""
        rows.append(
            {
                "source_row_id": observation.source_row_id,
                "target_date": observation.target_date,
                "latitude": observation.latitude,
                "longitude": observation.longitude,
                "product_id": candidate.product_id,
                "collection": candidate.collection,
                "hls_tile": tile,
                "eo_acquisition_time": candidate.acquisition_time.isoformat(),
                "eo_acquisition_date": candidate.acquisition_time.date().isoformat(),
                "days_before_target": (target - candidate.acquisition_time.date()).days,
                "granule_cloud_percent": candidate.granule_cloud_percent,
                "required_assets_present": len(candidate.assets) == 7,
                "step4_proxy_accepted": proxy_accepts(candidate, contract),
                "proxy_selected": candidate.product_id in selected_index,
                "proxy_frame_index": selected_index.get(candidate.product_id),
                "stable_item_url": candidate.stable_item_url,
            }
        )
    latency = {
        "source_row_id": observation.source_row_id,
        "catalog_query_seconds": catalog_seconds,
        "asset_discovery_seconds": discovery_seconds,
        "candidate_count": len(candidates),
        "proxy_selected_frame_count": len(selected),
        "catalog_request_count": request_metrics.request_count,
        "catalog_http_429_count": request_metrics.http_429_count,
        "catalog_retry_count": request_metrics.retry_count,
        "catalog_backoff_seconds": request_metrics.backoff_seconds,
    }
    return rows, latency


def overlap_summary(selected: pd.DataFrame) -> dict[str, Any]:
    overlapping_pairs = 0
    same_product_pairs = 0
    nearby_pairs = 0
    for _, group in selected.groupby("product_id"):
        records = group[["source_row_id", "latitude", "longitude"]].drop_duplicates("source_row_id").to_records(index=False)
        for index, left in enumerate(records):
            for right in records[index + 1 :]:
                same_product_pairs += 1
                mean_lat = math.radians((float(left.latitude) + float(right.latitude)) / 2)
                dx = (float(right.longitude) - float(left.longitude)) * 111_320 * math.cos(mean_lat)
                dy = (float(right.latitude) - float(left.latitude)) * 110_540
                distance = math.hypot(dx, dy)
                if distance <= 6_720:
                    nearby_pairs += 1
                if abs(dx) < 6_720 and abs(dy) < 6_720:
                    overlapping_pairs += 1
    requests = len(selected)
    unique_granules = int(selected.product_id.nunique()) if requests else 0
    unique_product_centers = int(selected[["product_id", "latitude", "longitude"]].drop_duplicates().shape[0]) if requests else 0
    return {
        "proxy_selected_frame_requests": requests,
        "unique_granules": unique_granules,
        "granule_request_reuse_fraction": float(1 - unique_granules / requests) if requests else 0.0,
        "granules_requested_by_multiple_rows": int((selected.groupby("product_id").source_row_id.nunique() > 1).sum()) if requests else 0,
        "maximum_rows_per_granule": int(selected.groupby("product_id").source_row_id.nunique().max()) if requests else 0,
        "unique_product_center_keys": unique_product_centers,
        "identical_product_center_reuse_fraction": float(1 - unique_product_centers / requests) if requests else 0.0,
        "identical_spatial_centers": int(selected[["latitude", "longitude"]].duplicated().sum()) if requests else 0,
        "same_granule_row_pairs": same_product_pairs,
        "same_granule_pairs_within_6_72km": nearby_pairs,
        "same_granule_approx_overlapping_chip_pairs": overlapping_pairs,
        "unique_acquisition_dates": int(selected.eo_acquisition_date.nunique()) if requests else 0,
        "acquisition_dates_used_by_multiple_rows": int((selected.groupby("eo_acquisition_date").source_row_id.nunique() > 1).sum()) if requests else 0,
        "interpretation": "Metadata-only proxy selection; overlap uses local equirectangular center offsets and the 6.72 km chip width.",
    }


def main() -> None:
    config = load_yaml(ROOT / "configs/step5_fmask_pilot.yaml")
    contract = load_yaml(ROOT / config["eo_contract"])
    if file_sha256(ROOT / config["source_parquet"]) != config["source_sha256"]:
        raise SystemExit("STOP: immutable source SHA-256 mismatch")
    sample = pd.read_csv(ROOT / config["sample"]["output"])
    completed_rows: list[dict[str, Any]] = []
    latencies: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(query_record, row, contract, config): int(row["source_row_id"]) for row in sample.to_dict("records")}
        for index, future in enumerate(as_completed(futures), start=1):
            rows, timing = future.result()
            completed_rows.extend(rows)
            latencies.append(timing)
            if index % 50 == 0 or index == len(futures):
                print(f"public_metadata_progress={index}/{len(futures)}", flush=True)
    candidates = pd.DataFrame(completed_rows).sort_values(["source_row_id", "eo_acquisition_time", "product_id"])
    latency = pd.DataFrame(latencies).sort_values("source_row_id")
    candidates.to_csv(ROOT / "artifacts/step5_public_candidate_metadata.csv", index=False)
    latency.to_csv(ROOT / "artifacts/step5_public_catalog_latency.csv", index=False)
    selected = candidates[candidates.proxy_selected].copy()
    summary = overlap_summary(selected)
    summary |= {
        "sample_rows": len(sample),
        "rows_with_four_proxy_frames": int((latency.proxy_selected_frame_count == 4).sum()),
        "catalog_query_seconds_median": float(latency.catalog_query_seconds.median()),
        "catalog_query_seconds_p90": float(latency.catalog_query_seconds.quantile(0.90)),
        "catalog_query_seconds_p95": float(latency.catalog_query_seconds.quantile(0.95)),
        "asset_discovery_seconds_median": float(latency.asset_discovery_seconds.median()),
        "asset_discovery_seconds_p90": float(latency.asset_discovery_seconds.quantile(0.90)),
        "asset_discovery_seconds_p95": float(latency.asset_discovery_seconds.quantile(0.95)),
        "total_public_candidates": len(candidates),
    }
    (ROOT / "artifacts/step5_reuse_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
