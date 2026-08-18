#!/usr/bin/env python3
"""Diagnose v1 and build the metadata-only v2 reference/population selections."""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.metadata_t4 import MetadataCandidate, select_metadata_t4  # noqa: E402


def pipe(values: list[str]) -> str:
    return "|".join(values)


def split_pipe(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)) or not str(value):
        return []
    return str(value).split("|")


def collection_composition(collections: list[str]) -> str:
    values = set(collections)
    if values == {"HLSS30_2.0"}:
        return "S30_only"
    if values == {"HLSL30_2.0"}:
        return "L30_only"
    return "mixed" if values else "unavailable"


def v1_production_diagnostic(state: sqlite3.Connection) -> dict[str, Any]:
    processed = [
        int(row[0])
        for row in state.execute(
            """SELECT DISTINCT rm.source_row_id FROM row_metrics rm
               JOIN row_state rs USING(source_row_id) WHERE rs.year>=2020"""
        )
    ]
    placeholders = ",".join("?" for _ in processed)
    candidate_counts = dict(
        state.execute(
            f"""SELECT rc.source_row_id,count(*) FROM row_candidates rc
                JOIN products p USING(product_id)
                WHERE rc.source_row_id IN ({placeholders})
                  AND p.acquisition_time>='2020-01-01' GROUP BY rc.source_row_id""",
            processed,
        )
    )
    candidates = np.asarray([int(candidate_counts.get(row_id, 0)) for row_id in processed])
    qa = state.execute(
        f"""SELECT qa.*,rs.status FROM candidate_qa qa JOIN row_state rs USING(source_row_id)
            WHERE qa.source_row_id IN ({placeholders})""",
        processed,
    ).fetchall()
    evaluations = Counter(int(row["source_row_id"]) for row in qa)
    status = dict(
        state.execute(
            f"SELECT source_row_id,status FROM row_state WHERE source_row_id IN ({placeholders})",
            processed,
        )
    )
    terminal_evaluations = [evaluations[row_id] for row_id in processed if status[row_id] == "terminal_ineligible"]
    eligible_evaluations = [evaluations[row_id] for row_id in processed if status[row_id] == "embedding_complete"]
    band_rows = [
        row for row in qa
        if float(row["six_band_seconds"] or 0) > 0 or int(row["six_band_cache_hit"] or 0)
    ]
    fmask_remote = sum(int(row["fmask_cache_hit"] or 0) == 0 for row in qa)
    band_remote_bundles = sum(int(row["six_band_cache_hit"] or 0) == 0 for row in band_rows)
    recorded_bytes = sum(int(row["bytes_read"] or 0) for row in qa)
    useful_fmask = len(qa) * 224 * 224
    useful_bands = len(band_rows) * 6 * 224 * 224 * 2
    fmask_only_by_collection: dict[str, dict[str, float | int]] = {}
    median_fmask_bytes: dict[str, float] = {}
    for collection in ["HLSS30_2.0", "HLSL30_2.0"]:
        values = [
            int(row["bytes_read"] or 0)
            for row in qa
            if row["collection"] == collection
            and float(row["six_band_seconds"] or 0) == 0
            and not int(row["six_band_cache_hit"] or 0)
        ]
        median_fmask_bytes[collection] = float(np.median(values)) if values else 0.0
        fmask_only_by_collection[collection] = {
            "n": len(values),
            "mean": float(np.mean(values)) if values else 0.0,
            "median": median_fmask_bytes[collection],
            "p90": float(np.percentile(values, 90)) if values else 0.0,
        }
    estimated_fmask_bytes = 0
    estimated_six_band_bytes = 0
    for row in qa:
        total = int(row["bytes_read"] or 0)
        if row in band_rows:
            fmask = min(total, int(median_fmask_bytes[str(row["collection"])]))
            estimated_fmask_bytes += fmask
            estimated_six_band_bytes += total - fmask
        else:
            estimated_fmask_bytes += total
    timestamps = state.execute(
        """SELECT min(rs.updated_at),max(rs.updated_at) FROM row_metrics rm
           JOIN row_state rs USING(source_row_id) WHERE rs.year>=2020"""
    ).fetchone()
    wall_seconds = (
        datetime.fromisoformat(timestamps[1]) - datetime.fromisoformat(timestamps[0])
    ).total_seconds()
    return {
        "completed_production_rows": len(processed),
        "candidate_products_per_row": {
            "mean": float(np.mean(candidates)),
            "median": float(np.median(candidates)),
            "p90": float(np.percentile(candidates, 90)),
            "max": int(np.max(candidates)),
        },
        "fmask": {
            "logical_windows": len(qa),
            "remote_asset_opens": fmask_remote,
            "estimated_bytes": estimated_fmask_bytes,
            "useful_224x224_bytes": useful_fmask,
            "estimation_basis": fmask_only_by_collection,
        },
        "six_band": {
            "candidate_bundles_read": len(band_rows),
            "logical_windows": 6 * len(band_rows),
            "remote_asset_opens": 6 * band_remote_bundles,
            "estimated_bytes": estimated_six_band_bytes,
            "useful_224x224_bytes": useful_bands,
        },
        "stac_item_resolution_requests": 0,
        "total_logical_remote_asset_opens": fmask_remote + 6 * band_remote_bundles,
        "requests_per_completed_row": (fmask_remote + 6 * band_remote_bundles) / len(processed),
        "recorded_bytes": recorded_bytes,
        "recorded_bytes_per_completed_row": recorded_bytes / len(processed),
        "useful_bytes": useful_fmask + useful_bands,
        "recorded_to_useful_byte_ratio": recorded_bytes / (useful_fmask + useful_bands),
        "byte_measurement_caveat": "Per-read host RX deltas overlap under concurrency; recorded bytes are approximate and may be inflated.",
        "fmask_evaluations": {
            "terminal_mean": float(np.mean(terminal_evaluations)),
            "terminal_median": float(np.median(terminal_evaluations)),
            "eligible_mean": float(np.mean(eligible_evaluations)),
            "eligible_median": float(np.median(eligible_evaluations)),
        },
        "exact_chip_cache_hits": sum(
            int(row["fmask_cache_hit"] or 0) + int(row["six_band_cache_hit"] or 0)
            for row in qa
        ),
        "reads_every_plausible_acquisition": False,
        "stops_after_exact_t4": True,
        "checkpoint_wall_rows_per_hour": 3600 * len(processed) / wall_seconds,
        "reported_problem_snapshot_rows_per_hour": 49.7,
        "root_cause": "E_combination_B_and_C",
        "root_cause_detail": (
            "Candidate-level Fmask qualification is followed by six-band retrieval for every "
            "Fmask-acceptable candidate before spacing yields T4. There is no evidence of duplicate "
            "post-T4 reads; zero exact-cache hits reflect mostly unique product/window identities."
        ),
    }


def step5_pair(
    contract: dict[str, Any], state: sqlite3.Connection
) -> tuple[pd.DataFrame, dict[str, Any]]:
    availability = pd.read_csv(ROOT / "artifacts/step5_true_t4_availability.csv")
    sample_ids = [int(value) for value in availability.source_row_id]
    placeholders = ",".join("?" for _ in sample_ids)
    required = {
        "HLSS30_2.0": {band["s30_asset"] for band in contract["bands"]},
        "HLSL30_2.0": {band["l30_asset"] for band in contract["bands"]},
    }
    by_row: dict[int, list[MetadataCandidate]] = defaultdict(list)
    catalog_counts: dict[int, int] = Counter()
    for row in state.execute(
        f"""SELECT rc.source_row_id,p.product_id,p.collection,p.acquisition_time,
                   p.granule_cloud_percent,p.assets_json
            FROM row_candidates rc JOIN products p USING(product_id)
            WHERE rc.source_row_id IN ({placeholders})
            ORDER BY rc.source_row_id,rc.candidate_order""",
        sample_ids,
    ):
        assets = set(json.loads(row["assets_json"]))
        cloud = row["granule_cloud_percent"]
        catalog_counts[int(row["source_row_id"])] += 1
        by_row[int(row["source_row_id"])].append(
            MetadataCandidate(
                product_id=str(row["product_id"]),
                collection=str(row["collection"]),
                acquisition_time=pd.Timestamp(row["acquisition_time"]).to_pydatetime(),
                granule_cloud_percent=None if cloud is None else float(cloud),
                required_assets_present=required[str(row["collection"])] <= assets,
            )
        )
    output: list[dict[str, Any]] = []
    for row in availability.itertuples(index=False):
        source_row_id = int(row.source_row_id)
        selected = select_metadata_t4(by_row[source_row_id], str(row.target_date), contract)
        v1_products = split_pipe(row.selected_product_ids)
        v2_products = [item.product_id for item in selected]
        v1_dates = split_pipe(row.selected_acquisition_dates)
        v2_dates = [item.acquisition_time.date().isoformat() for item in selected]
        v1_collections = split_pipe(row.selected_collections)
        v2_collections = [item.collection for item in selected]
        shared = len(set(v1_products) & set(v2_products))
        both = bool(row.t4_available) and len(selected) == int(contract["num_frames"])
        date_differences = [
            abs((pd.Timestamp(left) - pd.Timestamp(right)).days)
            for left, right in zip(v1_dates, v2_dates)
        ] if both else []
        output.append(
            {
                "source_row_id": source_row_id,
                "target_date": str(row.target_date),
                "is_fire": int(row.is_fire),
                "year": int(row.year),
                "season": str(row.season),
                "spatial_group": str(row.spatial_group),
                "materialized_candidate_count": int(catalog_counts[source_row_id]),
                "v1_t4_available": bool(row.t4_available),
                "v2_t4_available": len(selected) == int(contract["num_frames"]),
                "v1_product_ids": pipe(v1_products),
                "v2_product_ids": pipe(v2_products),
                "v1_acquisition_dates": pipe(v1_dates),
                "v2_acquisition_dates": pipe(v2_dates),
                "shared_frames": shared,
                "exact_t4_sequence_match": both and v1_products == v2_products,
                "mean_position_date_difference_days": float(np.mean(date_differences)) if date_differences else np.nan,
                "max_position_date_difference_days": max(date_differences) if date_differences else np.nan,
                "v1_sensor_composition": collection_composition(v1_collections),
                "v2_sensor_composition": collection_composition(v2_collections),
                "sensor_composition_match": both and collection_composition(v1_collections) == collection_composition(v2_collections),
            }
        )
    frame = pd.DataFrame(output).sort_values("source_row_id").reset_index(drop=True)
    v1 = frame.v1_t4_available.astype(bool)
    v2 = frame.v2_t4_available.astype(bool)
    both = frame[v1 & v2]
    metrics = {
        "rows": len(frame),
        "materialized_candidates": int(sum(catalog_counts.values())),
        "rows_with_materialized_candidates": int(sum(value > 0 for value in catalog_counts.values())),
        "v1_eligible": int(v1.sum()),
        "v2_eligible": int(v2.sum()),
        "eligibility_agreement": float((v1 == v2).mean()),
        "false_eligible_v2_vs_v1": int((~v1 & v2).sum()),
        "false_eligible_rate_overall": float((~v1 & v2).mean()),
        "false_ineligible_v2_vs_v1": int((v1 & ~v2).sum()),
        "false_ineligible_rate_overall": float((v1 & ~v2).mean()),
        "both_eligible": len(both),
        "exact_sequence_agreement_among_both": float(both.exact_t4_sequence_match.mean()) if len(both) else None,
        "mean_shared_frames_among_both": float(both.shared_frames.mean()) if len(both) else None,
        "median_shared_frames_among_both": float(both.shared_frames.median()) if len(both) else None,
        "shared_frame_distribution_among_both": {
            str(key): int(value) for key, value in both.shared_frames.value_counts().sort_index().items()
        },
        "interpretation_bands_predeclared_before_embedding_comparison": {
            "strong": "median cosine similarity >= 0.95",
            "moderate": "0.90 <= median cosine similarity < 0.95",
            "weak": "median cosine similarity < 0.90",
        },
    }
    return frame, metrics


def population_selection(
    state: sqlite3.Connection, contract: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = state.execute(
        """SELECT source_row_id,split,target_date,latitude,longitude,spatial_group
           FROM row_state WHERE year>=2020 ORDER BY source_row_id"""
    ).fetchall()
    required = {
        "HLSS30_2.0": {band["s30_asset"] for band in contract["bands"]} | {"Fmask"},
        "HLSL30_2.0": {band["l30_asset"] for band in contract["bands"]} | {"Fmask"},
    }
    product_meta: dict[str, MetadataCandidate] = {}
    for row in state.execute(
        """SELECT product_id,collection,acquisition_time,granule_cloud_percent,assets_json
           FROM products WHERE acquisition_time>='2020-01-01'
             AND granule_cloud_percent IS NOT NULL AND granule_cloud_percent<=10"""
    ):
        assets = set(json.loads(row["assets_json"]))
        product_meta[str(row["product_id"])] = MetadataCandidate(
            product_id=str(row["product_id"]),
            collection=str(row["collection"]),
            acquisition_time=pd.Timestamp(row["acquisition_time"]).to_pydatetime(),
            granule_cloud_percent=float(row["granule_cloud_percent"]),
            required_assets_present=required[str(row["collection"])] <= assets,
        )
    cursor = iter(
        state.execute(
            """SELECT rc.source_row_id,rc.product_id FROM row_candidates rc
               JOIN row_state rs USING(source_row_id) JOIN products p USING(product_id)
               WHERE rs.year>=2020 AND p.acquisition_time>='2020-01-01'
                 AND p.granule_cloud_percent IS NOT NULL AND p.granule_cloud_percent<=10
               ORDER BY rc.source_row_id,rc.candidate_order"""
        )
    )
    current = next(cursor, None)
    selected_products: set[str] = set()
    output: list[dict[str, Any]] = []
    started = time.perf_counter()
    for row in rows:
        source_row_id = int(row["source_row_id"])
        candidates: list[MetadataCandidate] = []
        while current is not None and int(current["source_row_id"]) < source_row_id:
            current = next(cursor, None)
        while current is not None and int(current["source_row_id"]) == source_row_id:
            candidate = product_meta.get(str(current["product_id"]))
            if candidate is not None:
                candidates.append(candidate)
            current = next(cursor, None)
        selected = select_metadata_t4(candidates, str(row["target_date"]), contract)
        eligible = len(selected) == int(contract["num_frames"])
        if eligible:
            selected_products.update(item.product_id for item in selected)
        output.append(
            {
                "source_row_id": source_row_id,
                "split": str(row["split"]),
                "target_date": str(row["target_date"]),
                "latitude": float(row["latitude"]),
                "longitude": float(row["longitude"]),
                "spatial_group": str(row["spatial_group"]),
                "v2_t4_available": eligible,
                "selected_product_ids": pipe([item.product_id for item in selected]),
                "selected_collections": pipe([item.collection for item in selected]),
                "selected_acquisition_times": pipe([item.acquisition_time.isoformat() for item in selected]),
                "selected_acquisition_dates": pipe([item.acquisition_time.date().isoformat() for item in selected]),
                "sensor_composition": collection_composition([item.collection for item in selected]),
                "selection_failure_reason": "" if eligible else "fewer_than_four_spaced_metadata_qualified_frames",
            }
        )
    elapsed = time.perf_counter() - started
    frame = pd.DataFrame(output)
    eligible = int(frame.v2_t4_available.sum())
    benchmark = json.loads((ROOT / "artifacts/step6/planetary_computer_2020_pc_8.json").read_text())
    bytes_per_asset = float(benchmark["bytes_transferred_approximate"]) / float(benchmark["asset_opens"])
    logical_windows = eligible * 4 * 6
    metrics = {
        "rows_total": len(frame),
        "eligible_rows": eligible,
        "terminally_ineligible_rows": len(frame) - eligible,
        "eligible_by_split": {
            str(key): int(value)
            for key, value in frame[frame.v2_t4_available].groupby("split").size().items()
        },
        "selected_acquisitions": eligible * 4,
        "unique_selected_products": len(selected_products),
        "six_band_logical_windows": logical_windows,
        "expected_raster_requests": logical_windows,
        "expected_bytes": logical_windows * bytes_per_asset,
        "expected_bytes_per_asset_from_bounded_pc_measurement": bytes_per_asset,
        "local_selection_seconds": elapsed,
        "local_selection_rows_per_hour": 3600 * len(frame) / elapsed,
        "population_candidate_floor": "2020-01-01 Planetary Computer archive availability",
    }
    return frame, metrics


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text())
    contract = yaml.safe_load((ROOT / config["eo_contract"]).read_text())
    state = sqlite3.connect(f"file:{ROOT / config['state']['database']}?mode=ro", uri=True)
    state.row_factory = sqlite3.Row
    try:
        diagnostic = v1_production_diagnostic(state)
        atomic_json(ROOT / "artifacts/step6/v1_production_diagnostic.json", diagnostic)
        comparison, paired = step5_pair(contract, state)
        comparison.to_csv(ROOT / "artifacts/step6/v1_vs_v2_t4_comparison.csv", index=False)
        population, projection = population_selection(state, contract)
        population.to_parquet(ROOT / "artifacts/step6/v2_2020_selection.parquet", index=False)
        atomic_json(
            ROOT / "artifacts/step6/v2_population_projection.json",
            {
                "v1_production_diagnostic": diagnostic,
                "step5_paired_validation": paired,
                "v2_population": projection,
                "contains_target_labels": False,
                "contains_credentials": False,
            },
        )
        print(json.dumps({"diagnostic": diagnostic, "paired": paired, "population": projection}, sort_keys=True))
    finally:
        state.close()


if __name__ == "__main__":
    main()
