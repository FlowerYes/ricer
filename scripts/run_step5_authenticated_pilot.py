#!/usr/bin/env python3
"""Run the resumable authenticated, bounded, TRAIN-only Step 5 pilot."""

from __future__ import annotations

import argparse
import atexit
import gc
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.authenticated_hls import (  # noqa: E402
    CatalogRequestMetrics,
    EarthdataAuthenticationUnavailable,
    EvaluatedCandidate,
    PersistentCMRRateLimit,
    authenticated_raster_access,
    candidate_from_record,
    candidate_to_record,
    evaluate_candidate,
    inspect_authentication,
    proxy_accepts,
    query_cmr_candidates,
    required_assets,
    select_evaluated_candidates,
    write_authentication_status,
)
from prithvi.encoder import PrithviEncoder  # noqa: E402
from prithvi.eo_retrieval import Observation  # noqa: E402
from prithvi.multitemporal import stack_inputs, write_cached_frame  # noqa: E402
from prithvi.preprocessing import load_prithvi_input  # noqa: E402


TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".json", ".csv", ".txt"}


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_train_only(frame: pd.DataFrame, split_path: Path) -> None:
    con = duckdb.connect()
    con.register("sample", frame[["source_row_id"]])
    wrong, missing = con.execute(
        """
        SELECT count(*) FILTER (WHERE m.split <> 'train'),
               count(*) FILTER (WHERE m.source_row_id IS NULL)
        FROM sample s LEFT JOIN read_csv_auto(?,header=true) m USING(source_row_id)
        """,
        [str(split_path)],
    ).fetchone()
    con.close()
    if wrong or missing:
        raise ValueError("Authenticated Step 5 pilot sample is not entirely primary TRAIN")


def runtime_secrets() -> list[bytes]:
    values = [
        os.environ.get("EARTHDATA_USERNAME", ""),
        os.environ.get("EARTHDATA_PASSWORD", ""),
        os.environ.get("EARTHDATA_TOKEN", ""),
    ]
    return [value.encode("utf-8") for value in values if value]


def assert_runtime_secrets_not_persisted() -> None:
    """Fail without revealing values if a live credential appears in project text."""

    secrets = runtime_secrets()
    if not secrets:
        return
    roots = [ROOT / name for name in ["configs", "src", "scripts", "tests", "reports", "artifacts"]]
    for root in roots:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            data = path.read_bytes()
            if any(secret in data for secret in secrets):
                raise RuntimeError("A live Earthdata credential was detected in project text; aborting")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def metadata_cache_path(observation: Observation, config: dict[str, Any]) -> Path:
    identity = hashlib.sha256(
        f"{observation.source_row_id}:{observation.latitude:.8f}:{observation.longitude:.8f}:{observation.target_date}".encode()
    ).hexdigest()[:16]
    return ROOT / config["catalog"]["metadata_cache_directory"] / f"{observation.source_row_id}_{identity}.json"


def load_or_query_candidates(
    observation: Observation,
    contract: dict[str, Any],
    config: dict[str, Any],
    last_uncached_query_time: list[float],
    catalog_session: requests.Session | None = None,
) -> tuple[list[Any], float, float, CatalogRequestMetrics, float]:
    path = metadata_cache_path(observation, config)
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["source_row_id"] != observation.source_row_id or payload["target_date"] != observation.target_date:
            raise ValueError("CMR metadata cache identity mismatch")
        candidates = [candidate_from_record(record) for record in payload["candidates"]]
        return candidates, 0.0, 0.0, CatalogRequestMetrics(0, 0, 0, 0, 0.0, True), 0.0

    minimum_interval = float(config["catalog"]["minimum_seconds_between_uncached_row_queries"])
    elapsed = time.monotonic() - last_uncached_query_time[0]
    throttle_wait = max(0.0, minimum_interval - elapsed) if last_uncached_query_time[0] else 0.0
    if throttle_wait:
        time.sleep(throttle_wait)
    candidates, catalog_seconds, discovery_seconds, metrics = query_cmr_candidates(
        observation, contract, config["catalog"], session=catalog_session
    )
    last_uncached_query_time[0] = time.monotonic()
    records = [candidate_to_record(item) for item in candidates]
    for record in records:
        urls = list(record["assets"].values()) + [record["stable_item_url"]]
        if any("?" in value or "authorization" in value.lower() for value in urls):
            raise ValueError("CMR metadata cache refused a temporary or sensitive URL")
    atomic_json(
        path,
        {
            "source_row_id": observation.source_row_id,
            "target_date": observation.target_date,
            "latitude": observation.latitude,
            "longitude": observation.longitude,
            "contract_version": int(contract["contract_version"]),
            "candidates": records,
        },
    )
    return candidates, catalog_seconds, discovery_seconds, metrics, throttle_wait


def process_observation(
    observation: Observation,
    contract: dict[str, Any],
    config: dict[str, Any],
    filesystem: Any,
    last_uncached_query_time: list[float],
    catalog_session: requests.Session | None = None,
) -> tuple[list[EvaluatedCandidate], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Discover and QA every candidate; target labels are intentionally absent.

    The 480-row population pass is deliberately Fmask-only. Full six-band
    spectral/grid validation is performed later only for the bounded embedding
    pilot, as required by the Step 5 execution authorization.
    """

    row_started = time.perf_counter()
    candidates, catalog_seconds, discovery_seconds, request_metrics, throttle_wait = load_or_query_candidates(
        observation, contract, config, last_uncached_query_time, catalog_session
    )
    deduplicated = {(item.collection, item.product_id): item for item in candidates}
    candidates = list(deduplicated.values())
    collection_rank = {
        name: index for index, name in enumerate(contract["temporal_selection_rule"]["collection_order"])
    }
    candidates.sort(
        key=lambda item: (
            collection_rank[item.collection],
            -item.acquisition_time.timestamp(),
            item.product_id,
        )
    )

    evaluated_rows: list[EvaluatedCandidate] = []
    audit: list[dict[str, Any]] = []
    asset_errors = 0
    for candidate in candidates:
        base = {
            "source_row_id": observation.source_row_id,
            "target_date": observation.target_date,
            "product_id": candidate.product_id,
            "collection": candidate.collection,
            "eo_acquisition_time": candidate.acquisition_time.isoformat(),
            "eo_acquisition_date": candidate.acquisition_time.date().isoformat(),
            "days_before_target": (date.fromisoformat(observation.target_date) - candidate.acquisition_time.date()).days,
            "granule_cloud_percent": candidate.granule_cloud_percent,
            "proxy_accepted": proxy_accepts(candidate, contract),
            "required_assets_present": all(name in candidate.assets for name in required_assets(contract, candidate.collection)),
            "stable_item_url": candidate.stable_item_url,
        }
        try:
            evaluated = evaluate_candidate(candidate, observation, contract, filesystem, config["retrieval"])
        except Exception as exc:  # never persist exception text, which may contain request state
            asset_errors += 1
            audit.append(
                base
                | {
                    "fmask_tested": False,
                    "comparison_eligible": False,
                    "fmask_accepted": False,
                    "selected_for_t4": False,
                    "status": "asset_error",
                    "reason": type(exc).__name__,
                }
            )
            continue
        evaluated_rows.append(evaluated)
        stats = evaluated.statistics
        fmask_tested = evaluated.fmask_read.bytes_read_by_client > 0 or evaluated.fmask_read.persistent_cache_hit
        audit.append(
            base
            | {
                "fmask_tested": fmask_tested,
                "comparison_eligible": fmask_tested,
                "fmask_accepted": evaluated.accepted,
                "qa_evidence_level": (
                    "fmask_only" if bool(config["retrieval"].get("population_fmask_only", False)) else "full_chip"
                ),
                "selected_for_t4": False,
                "status": "fmask_accept" if evaluated.accepted else "fmask_reject",
                "reason": evaluated.rejection_reason,
                "valid_fraction": stats.valid_fraction,
                "cloud_fraction": stats.cloud_fraction,
                "cirrus_fraction": stats.cirrus_fraction,
                "cloud_bit_fraction": stats.cloud_bit_fraction,
                "adjacent_fraction": stats.adjacent_fraction,
                "cloud_shadow_fraction": stats.cloud_shadow_fraction,
                "snow_fraction": stats.snow_fraction,
                "fmask_fill_fraction": stats.fmask_fill_fraction,
                "spectral_nodata_fraction": stats.spectral_nodata_fraction,
                "nodata_fraction": stats.operational_nodata_fraction,
                "water_fraction": stats.water_fraction,
                "fmask_read_seconds": evaluated.fmask_read.elapsed_seconds,
                "fmask_bytes_read_by_client": evaluated.fmask_read.bytes_read_by_client,
                "fmask_bytes_returned_to_rasterio": evaluated.fmask_read.bytes_returned_to_rasterio,
                "fmask_range_cache_hits": evaluated.fmask_read.range_cache_hits,
                "fmask_range_cache_misses": evaluated.fmask_read.range_cache_misses,
                "fmask_persistent_cache_hit": evaluated.fmask_read.persistent_cache_hit,
                "fmask_persistent_cache_miss": evaluated.fmask_read.persistent_cache_miss,
                "six_band_read_seconds": evaluated.six_band_read_seconds,
                "six_band_bytes_read_by_client": evaluated.six_band_bytes_read_by_client,
                "six_band_bytes_returned_to_rasterio": evaluated.six_band_bytes_returned_to_rasterio,
                "six_band_range_cache_hits": evaluated.six_band_range_cache_hits,
                "six_band_range_cache_misses": evaluated.six_band_range_cache_misses,
                "qa_seconds": evaluated.qa_seconds,
            }
        )
        if (
            bool(config["retrieval"].get("population_fmask_only", False))
            and bool(config["retrieval"].get("stop_after_deterministic_t4", False))
            and len(select_evaluated_candidates(evaluated_rows, observation.target_date, contract))
            == int(contract["num_frames"])
        ):
            break

    if candidates and asset_errors == len(candidates):
        raise EarthdataAuthenticationUnavailable("Protected HLS assets could not be read")

    selected = select_evaluated_candidates(evaluated_rows, observation.target_date, contract)
    selected_ids = {(item.candidate.collection, item.candidate.product_id) for item in selected}
    for row in audit:
        if (row["collection"], row["product_id"]) in selected_ids:
            row["selected_for_t4"] = True
            row["status"] = "selected_for_t4"

    fmask_accepted_count = sum(item.accepted for item in evaluated_rows)
    selection_success = len(selected) == int(contract["num_frames"])
    if selection_success:
        failure_reason = ""
    elif not candidates:
        failure_reason = "no_catalog_candidates"
    elif fmask_accepted_count == 0:
        failure_reason = "no_fmask_qualified_candidates"
    else:
        failure_reason = "fewer_than_four_spaced_fmask_qualified_frames"
    availability = {
        "source_row_id": observation.source_row_id,
        "target_date": observation.target_date,
        "catalog_candidate_count": len(candidates),
        "fmask_tested_candidate_count": sum(bool(row["fmask_tested"]) for row in audit),
        "candidate_evaluation_stopped_after_t4": len(audit) < len(candidates) and selection_success,
        "fmask_accepted_candidate_count": int(fmask_accepted_count),
        "asset_error_count": asset_errors,
        "selected_frame_count": len(selected),
        "usable_frame_category": "4+" if fmask_accepted_count >= 4 else str(fmask_accepted_count),
        "qa_evidence_level": (
            "fmask_only" if bool(config["retrieval"].get("population_fmask_only", False)) else "full_chip"
        ),
        "t4_available": selection_success,
        "selection_status": "t4_available" if selection_success else "t4_unavailable",
        "failure_reason": failure_reason,
        "selected_product_ids": "|".join(item.candidate.product_id for item in selected),
        "selected_collections": "|".join(item.candidate.collection for item in selected),
        "selected_acquisition_dates": "|".join(item.candidate.acquisition_time.date().isoformat() for item in selected),
        "selected_days_before_target": "|".join(
            str((date.fromisoformat(observation.target_date) - item.candidate.acquisition_time.date()).days)
            for item in selected
        ),
    }
    timing = {
        "catalog_query_seconds": catalog_seconds,
        "asset_discovery_seconds": discovery_seconds,
        "catalog_request_count": request_metrics.request_count,
        "catalog_page_count": request_metrics.page_count,
        "catalog_http_429_count": request_metrics.http_429_count,
        "catalog_retry_count": request_metrics.retry_count,
        "catalog_backoff_seconds": request_metrics.backoff_seconds,
        "catalog_throttle_wait_seconds": throttle_wait,
        "metadata_cache_hit": request_metrics.metadata_cache_hit,
        "metadata_cache_miss": not request_metrics.metadata_cache_hit,
        "fmask_read_seconds": sum(float(row.get("fmask_read_seconds", 0.0)) for row in audit),
        "six_band_read_seconds": sum(float(row.get("six_band_read_seconds", 0.0)) for row in audit),
        "remote_window_read_seconds": sum(
            float(row.get("fmask_read_seconds", 0.0)) + float(row.get("six_band_read_seconds", 0.0)) for row in audit
        ),
        "qa_seconds": sum(float(row.get("qa_seconds", 0.0)) for row in audit),
        "fmask_bytes_read_by_client": sum(int(row.get("fmask_bytes_read_by_client", 0)) for row in audit),
        "six_band_bytes_read_by_client": sum(int(row.get("six_band_bytes_read_by_client", 0)) for row in audit),
        "fmask_range_cache_misses": sum(int(row.get("fmask_range_cache_misses", 0)) for row in audit),
        "fmask_persistent_cache_hits": sum(bool(row.get("fmask_persistent_cache_hit", False)) for row in audit),
        "fmask_persistent_cache_misses": sum(bool(row.get("fmask_persistent_cache_miss", False)) for row in audit),
        "six_band_range_cache_misses": sum(int(row.get("six_band_range_cache_misses", 0)) for row in audit),
        "row_processing_seconds_before_cache": time.perf_counter() - row_started,
    }
    return selected, audit, availability, timing


def cache_selected(
    selected: list[EvaluatedCandidate],
    observation: Observation,
    contract: dict[str, Any],
    step3: dict[str, Any],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], float]:
    eo_config = dict(step3["eo"])
    eo_config["chip_pixels"] = int(contract["chip_height"])
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for frame_index, evaluated in enumerate(selected):
        if evaluated.chip is None:
            raise ValueError("Accepted candidate has no six-band chip")
        cached = write_cached_frame(
            evaluated.chip,
            observation,
            ROOT / config["retrieval"]["cache_directory"],
            eo_config,
            int(contract["contract_version"]),
            archive_provider=contract["archive_provider"],
        )
        stats = evaluated.statistics
        rows.append(
            {
                "source_row_id": observation.source_row_id,
                "target_date": observation.target_date,
                "frame_index": frame_index,
                "product_id": evaluated.candidate.product_id,
                "collection": evaluated.candidate.collection,
                "sensor": "Sentinel-2 MSI" if evaluated.candidate.collection == "HLSS30_2.0" else "Landsat 8/9 OLI",
                "eo_acquisition_time": evaluated.candidate.acquisition_time.isoformat(),
                "eo_acquisition_date": evaluated.candidate.acquisition_time.date().isoformat(),
                "days_before_target": (date.fromisoformat(observation.target_date) - evaluated.candidate.acquisition_time.date()).days,
                "valid_fraction": stats.valid_fraction,
                "cloud_fraction": stats.cloud_fraction,
                "cloud_shadow_fraction": stats.cloud_shadow_fraction,
                "snow_fraction": stats.snow_fraction,
                "nodata_fraction": stats.operational_nodata_fraction,
                "water_fraction": stats.water_fraction,
                **cached,
            }
        )
    return rows, time.perf_counter() - started


def relative_cache_paths(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    for column in ["local_chip", "local_fmask"]:
        frame[column] = frame[column].map(lambda value: str(Path(value).relative_to(ROOT)) if Path(value).is_absolute() else value)
    return frame


def proxy_frame(audit: pd.DataFrame) -> pd.DataFrame:
    if audit.empty:
        return audit
    proxy = audit[audit.comparison_eligible.fillna(False).astype(bool)].copy()
    proxy["comparison_cell"] = np.select(
        [
            proxy.proxy_accepted & proxy.fmask_accepted,
            proxy.proxy_accepted & ~proxy.fmask_accepted,
            ~proxy.proxy_accepted & proxy.fmask_accepted,
        ],
        ["proxy_accept_fmask_accept", "proxy_accept_fmask_reject", "proxy_reject_fmask_accept"],
        default="proxy_reject_fmask_reject",
    )
    return proxy


def checkpoint(
    audit: pd.DataFrame,
    availability: pd.DataFrame,
    frames: pd.DataFrame,
    latency: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    audit = audit.sort_values(["source_row_id", "collection", "eo_acquisition_time", "product_id"]) if not audit.empty else audit
    availability = availability.sort_values("source_row_id") if not availability.empty else availability
    frames = frames.sort_values(["source_row_id", "frame_index"]) if not frames.empty else frames
    latency = latency.sort_values("source_row_id") if not latency.empty else latency
    atomic_csv(ROOT / config["retrieval"]["candidate_audit"], audit)
    atomic_csv(ROOT / config["retrieval"]["availability_output"], availability)
    atomic_csv(ROOT / config["retrieval"]["latency_output"], latency)
    if not frames.empty:
        atomic_csv(ROOT / config["retrieval"]["frame_manifest"], relative_cache_paths(frames.copy()))
    atomic_csv(ROOT / config["retrieval"]["proxy_comparison"], proxy_frame(audit))


def deterministic_embedding_ids(frames: pd.DataFrame, sample: pd.DataFrame, config: dict[str, Any]) -> list[int]:
    successful = sample[sample.source_row_id.isin(frames.source_row_id.unique())].copy()
    compositions = frames.groupby("source_row_id").collection.apply(
        lambda values: "S30_only" if set(values) == {"HLSS30_2.0"} else "L30_only" if set(values) == {"HLSL30_2.0"} else "mixed"
    )
    successful["sensor_composition"] = successful.source_row_id.map(compositions)
    successful["_hash"] = successful.source_row_id.map(
        lambda value: hashlib.sha256(f"step5-embedding:{config['random_seed']}:{int(value)}".encode()).hexdigest()
    )
    strata = ["is_fire", "year", "season", "sensor_composition"]
    successful["_rank"] = successful.sort_values("_hash").groupby(strata, sort=True).cumcount().add(1)
    desired = min(int(config["embedding_pilot"]["desired_rows"]), len(successful))
    selected = successful.sort_values(["_rank", "is_fire", "year", "season", "sensor_composition", "_hash"]).head(desired)
    return [int(value) for value in selected.source_row_id]


def run_embeddings(
    frames: pd.DataFrame,
    sample: pd.DataFrame,
    contract: dict[str, Any],
    step3: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    identifiers = deterministic_embedding_ids(frames, sample, config)
    if len(identifiers) < int(config["embedding_pilot"]["minimum_rows"]):
        return {"status": "insufficient_t4_rows", "available_rows": len(identifiers)}
    prepared: list[tuple[int, Any]] = []
    preprocessing_times: list[float] = []
    provenance: list[dict[str, Any]] = []
    for source_row_id in identifiers:
        started = time.perf_counter()
        items = []
        group = frames[frames.source_row_id == source_row_id].sort_values("frame_index")
        source = sample.loc[sample.source_row_id == source_row_id].iloc[0]
        for row in group.itertuples(index=False):
            items.append(
                load_prithvi_input(
                    ROOT / row.local_chip,
                    ROOT / row.local_fmask,
                    row.eo_acquisition_date,
                    float(source.latitude),
                    float(source.longitude),
                    step3["eo"],
                    step3["model"],
                )
            )
        stacked = stack_inputs(items)
        if tuple(stacked.pixels.shape) != tuple(contract["preprocessing"]["expected_tensor_shape"]):
            raise ValueError("Unexpected Step 5 T4 tensor shape")
        prepared.append((source_row_id, stacked))
        preprocessing_times.append(time.perf_counter() - started)
        provenance.append(
            {
                "product_ids": "|".join(group.product_id.astype(str)),
                "acquisition_dates": "|".join(group.eo_acquisition_date.astype(str)),
                "collections": "|".join(group.collection.astype(str)),
                "chip_sha256s": "|".join(group.chip_sha256.astype(str)),
                "fmask_sha256s": "|".join(group.fmask_sha256.astype(str)),
            }
        )
    model_config = dict(step3["model"]) | {"num_frames": 4, "input_shape": [1, 6, 4, 224, 224]}
    encoder = PrithviEncoder(model_config)
    embeddings: list[np.ndarray] = []
    inference_times: list[float] = []
    for _, item in prepared:
        if encoder.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        embedding, _, _ = encoder.encode(item.pixels, item.temporal_coords, item.location_coords, item.valid_patch_mask)
        if encoder.device.type == "cuda":
            torch.cuda.synchronize()
        inference_times.append(time.perf_counter() - started)
        embeddings.append(embedding.astype(np.float32))
    repeats: list[float] = []
    for _, item in prepared[:8]:
        first, _, _ = encoder.encode(item.pixels, item.temporal_coords, item.location_coords, item.valid_patch_mask)
        second, _, _ = encoder.encode(item.pixels, item.temporal_coords, item.location_coords, item.valid_patch_mask)
        repeats.append(float(np.max(np.abs(first - second))))
    matrix = np.stack(embeddings)
    columns: dict[str, Any] = {
        "source_row_id": pa.array(identifiers, type=pa.int64()),
        "product_ids": pa.array([row["product_ids"] for row in provenance]),
        "acquisition_dates": pa.array([row["acquisition_dates"] for row in provenance]),
        "collections": pa.array([row["collections"] for row in provenance]),
        "chip_sha256s": pa.array([row["chip_sha256s"] for row in provenance]),
        "fmask_sha256s": pa.array([row["fmask_sha256s"] for row in provenance]),
        "t4_embedding": pa.FixedSizeListArray.from_arrays(pa.array(matrix.reshape(-1)), matrix.shape[1]),
    }
    output = ROOT / config["embedding_pilot"]["output"]
    output.parent.mkdir(parents=True, exist_ok=True)
    serialization_started = time.perf_counter()
    pq.write_table(pa.table(columns), output, compression="zstd")
    serialization_seconds = time.perf_counter() - serialization_started
    metrics = {
        "status": "completed",
        "rows": len(identifiers),
        "source_row_ids": identifiers,
        "embedding_dimension": int(matrix.shape[1]),
        "all_finite": bool(np.isfinite(matrix).all()),
        "all_row_variances_positive": bool((np.var(matrix, axis=1) > 0).all()),
        "unique_embedding_count": int(np.unique(matrix, axis=0).shape[0]),
        "repeat_sample_count": len(repeats),
        "repeat_max_abs_difference": max(repeats),
        "preprocessing_seconds": preprocessing_times,
        "prithvi_inference_seconds": inference_times,
        "embedding_serialization_seconds": serialization_seconds,
        "output_bytes": output.stat().st_size,
    }
    atomic_json(ROOT / config["embedding_pilot"]["metrics"], metrics)
    del encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def mark_authentication_success(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["authentication_succeeded"] = True
    payload["status"] = "authenticated_in_memory_nonpersistent"
    payload["contains_credentials"] = False
    atomic_json(path, payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-rows", type=int)
    parser.add_argument("--auth-only", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args()

    config = load_yaml(ROOT / "configs/step5_fmask_pilot.yaml")
    contract = load_yaml(ROOT / config["eo_contract"])
    step3 = load_yaml(ROOT / config["step3_config"])
    if file_sha256(ROOT / config["source_parquet"]) != config["source_sha256"]:
        raise SystemExit("STOP: immutable source SHA-256 mismatch")
    if contract.get("contract_version") != 1 or contract.get("contract_status") != "frozen":
        raise SystemExit("STOP: frozen EO contract integrity failure")
    grouped_validation_path = ROOT / config["catalog"]["grouped_validation_output"]
    if not grouped_validation_path.exists():
        raise SystemExit("STOP: grouped CMR metadata validation is absent")
    grouped_validation = json.loads(grouped_validation_path.read_text(encoding="utf-8"))
    if grouped_validation.get("status") != "validated":
        raise SystemExit("STOP: grouped CMR metadata failed scientific validation")
    sample = pd.read_csv(ROOT / config["sample"]["output"])
    assert_train_only(sample, ROOT / config["primary_split"])
    assert_runtime_secrets_not_persisted()

    state = inspect_authentication()
    auth_path = ROOT / config["authentication"]["status_output"]
    write_authentication_status(auth_path, state)
    if not state.available:
        raise SystemExit("AUTHENTICATION FAILED")
    try:
        auth_started = time.perf_counter()
        filesystem = authenticated_raster_access()
        atexit.register(filesystem.close)
        auth_seconds = time.perf_counter() - auth_started
    except Exception:
        raise SystemExit("AUTHENTICATION FAILED") from None
    mark_authentication_success(auth_path)
    print("Earthdata authentication: SUCCESS", flush=True)
    if args.auth_only:
        return

    audit_path = ROOT / config["retrieval"]["candidate_audit"]
    availability_path = ROOT / config["retrieval"]["availability_output"]
    frame_path = ROOT / config["retrieval"]["frame_manifest"]
    latency_path = ROOT / config["retrieval"]["latency_output"]
    audit = read_csv(audit_path)
    availability = read_csv(availability_path)
    frames = read_csv(frame_path)
    latency = read_csv(latency_path)
    completed = set(availability.source_row_id.astype(int)) if not availability.empty else set()
    remaining = sample[~sample.source_row_id.isin(completed)].copy()
    if args.max_new_rows is not None:
        remaining = remaining.head(args.max_new_rows)
    last_uncached_query_time = [0.0]
    catalog_session = requests.Session()
    new_rows = 0

    for record in remaining.to_dict("records"):
        observation = Observation(
            int(record["source_row_id"]), float(record["latitude"]), float(record["longitude"]), str(record["target_date"])
        )
        try:
            selected, row_audit, row_availability, row_timing = process_observation(
                observation, contract, config, filesystem, last_uncached_query_time, catalog_session
            )
        except PersistentCMRRateLimit as exc:
            blocker = {
                "status": "stopped_persistent_cmr_429",
                "completed_rows": len(completed) + new_rows,
                "request_metrics": asdict(exc.metrics),
            }
            atomic_json(ROOT / "artifacts/step5_rate_limit_blocker.json", blocker)
            checkpoint(audit, availability, frames, latency, config)
            raise SystemExit("NASA CMR RATE LIMIT BLOCKER: partial results saved") from None
        except EarthdataAuthenticationUnavailable:
            checkpoint(audit, availability, frames, latency, config)
            raise SystemExit("AUTHENTICATED PROTECTED-ASSET ACCESS FAILED: partial results saved") from None
        except Exception:
            checkpoint(audit, availability, frames, latency, config)
            raise SystemExit("STEP 5 ROW PROCESSING FAILED: partial results saved") from None

        cache_rows, cache_seconds = ([], 0.0)
        if (
            not bool(config["retrieval"].get("population_fmask_only", False))
            and len(selected) == int(contract["num_frames"])
        ):
            cache_rows, cache_seconds = cache_selected(selected, observation, contract, step3, config)
        row_availability |= {
            "is_fire": int(record["is_fire"]),
            "year": int(record["year"]),
            "season": record["season"],
            "spatial_group": record["spatial_group"],
            "geographic_area": record["geographic_area"],
            "latitude": float(record["latitude"]),
            "longitude": float(record["longitude"]),
            "sensor_era": record["sensor_era"],
            "step4_proxy_group": record["step4_proxy_group"],
            "step4_proxy_status": record["status"],
        }
        row_timing |= {
            "source_row_id": observation.source_row_id,
            "authentication_session_setup_seconds": auth_seconds if new_rows == 0 and not completed else 0.0,
            "cache_write_seconds": cache_seconds,
            "row_total_seconds": row_timing["row_processing_seconds_before_cache"] + cache_seconds,
        }
        audit = pd.concat([audit, pd.DataFrame(row_audit)], ignore_index=True)
        availability = pd.concat([availability, pd.DataFrame([row_availability])], ignore_index=True)
        if cache_rows:
            frames = pd.concat([frames, pd.DataFrame(cache_rows)], ignore_index=True)
        latency = pd.concat([latency, pd.DataFrame([row_timing])], ignore_index=True)
        new_rows += 1
        checkpoint(audit, availability, frames, latency, config)
        assert_runtime_secrets_not_persisted()
        print(
            f"step5_completed={len(completed)+new_rows}/480 source_row_id={observation.source_row_id} "
            f"candidates={row_availability['catalog_candidate_count']} selected={row_availability['selected_frame_count']}",
            flush=True,
        )

    all_complete = len(availability.source_row_id.unique()) == len(sample)
    embedding_metrics: dict[str, Any] = {"status": "not_run_incomplete_availability"}
    if all_complete and not args.skip_embeddings and not frames.empty:
        embedding_metrics = run_embeddings(relative_cache_paths(frames.copy()), sample, contract, step3, config)
    assert_runtime_secrets_not_persisted()
    print(
        json.dumps(
            {
                "completed_rows": int(availability.source_row_id.nunique()) if not availability.empty else 0,
                "t4_available_rows": int(availability.t4_available.fillna(False).sum()) if not availability.empty else 0,
                "embedding_status": embedding_metrics["status"],
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
            os.environ.pop(name, None)
