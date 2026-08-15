#!/usr/bin/env python3
"""Run the bounded full-chip and frozen-encoder portion of Step 5 only."""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from prithvi.authenticated_hls import (  # noqa: E402
    authenticated_raster_access,
    candidate_from_record,
    evaluate_candidate,
    inspect_authentication,
)
from prithvi.eo_retrieval import Observation  # noqa: E402
from run_step5_authenticated_pilot import (  # noqa: E402
    assert_runtime_secrets_not_persisted,
    atomic_csv,
    atomic_json,
    cache_selected,
    metadata_cache_path,
    relative_cache_paths,
    run_embeddings,
)


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def deterministic_pilot_order(sample: pd.DataFrame, availability: pd.DataFrame, seed: int) -> list[int]:
    """Return a label-balanced audit order; labels never enter EO processing."""

    successful = sample.merge(
        availability.loc[availability.t4_available.astype(bool), ["source_row_id", "selected_collections"]],
        on="source_row_id",
        validate="one_to_one",
    )
    successful["sensor_composition"] = successful.selected_collections.map(
        lambda value: (
            "S30_only"
            if set(str(value).split("|")) == {"HLSS30_2.0"}
            else "L30_only"
            if set(str(value).split("|")) == {"HLSL30_2.0"}
            else "mixed"
        )
    )
    successful["_hash"] = successful.source_row_id.map(
        lambda value: hashlib.sha256(f"step5-full-chip:{seed}:{int(value)}".encode()).hexdigest()
    )
    strata = ["is_fire", "year", "season", "sensor_composition"]
    successful["_rank"] = successful.sort_values("_hash").groupby(strata, sort=True).cumcount().add(1)
    ordered = successful.sort_values(
        ["_rank", "is_fire", "year", "season", "sensor_composition", "_hash"]
    )
    return [int(value) for value in ordered.source_row_id]


def main() -> None:
    config = load_yaml(ROOT / "configs/step5_fmask_pilot.yaml")
    contract = load_yaml(ROOT / config["eo_contract"])
    step3 = load_yaml(ROOT / config["step3_config"])
    sample = pd.read_csv(ROOT / config["sample"]["output"])
    availability = pd.read_csv(ROOT / config["retrieval"]["availability_output"])
    if len(availability) != 480 or availability.source_row_id.nunique() != 480:
        raise SystemExit("STOP: the 480-row Fmask availability pass is incomplete")
    if contract.get("contract_version") != 1 or contract.get("contract_status") != "frozen":
        raise SystemExit("STOP: frozen EO contract integrity failure")
    if not inspect_authentication().available:
        raise SystemExit("AUTHENTICATION FAILED")
    assert_runtime_secrets_not_persisted()
    try:
        setup_started = time.perf_counter()
        filesystem = authenticated_raster_access()
        atexit.register(filesystem.close)
        authentication_setup_seconds = time.perf_counter() - setup_started
    except Exception:
        raise SystemExit("AUTHENTICATION FAILED") from None
    print("Earthdata authentication: SUCCESS", flush=True)

    desired = int(config["embedding_pilot"]["desired_rows"])
    minimum = int(config["embedding_pilot"]["minimum_rows"])
    maximum_attempts = int(config["embedding_pilot"]["maximum_rows"])
    order = deterministic_pilot_order(sample, availability, int(config["random_seed"]))
    frame_path = ROOT / config["retrieval"]["frame_manifest"]
    frames = pd.read_csv(frame_path) if frame_path.exists() and frame_path.stat().st_size else pd.DataFrame()
    completed = set(frames.source_row_id.astype(int)) if not frames.empty else set()
    failures_path = ROOT / "artifacts/step5_embedding_full_chip_failures.json"
    failures = json.loads(failures_path.read_text(encoding="utf-8")) if failures_path.exists() else []
    failed_ids = {int(row["source_row_id"]) for row in failures}
    timing_path = ROOT / "artifacts/step5_embedding_retrieval_latency.csv"
    timing = pd.read_csv(timing_path) if timing_path.exists() and timing_path.stat().st_size else pd.DataFrame()
    attempted = len(completed | failed_ids)
    retrieval_config = dict(config["retrieval"])
    retrieval_config["population_fmask_only"] = False

    for source_row_id in order:
        if len(completed) >= desired or attempted >= maximum_attempts:
            break
        if source_row_id in completed or source_row_id in failed_ids:
            continue
        row = sample.loc[sample.source_row_id == source_row_id].iloc[0]
        availability_row = availability.loc[availability.source_row_id == source_row_id].iloc[0]
        observation = Observation(source_row_id, float(row.latitude), float(row.longitude), str(row.target_date))
        cache_payload = json.loads(metadata_cache_path(observation, config).read_text(encoding="utf-8"))
        candidates = {record["product_id"]: candidate_from_record(record) for record in cache_payload["candidates"]}
        product_ids = str(availability_row.selected_product_ids).split("|")
        acquisition_dates = str(availability_row.selected_acquisition_dates).split("|")
        row_started = time.perf_counter()
        evaluated = []
        failure_reason = ""
        try:
            for product_id, expected_date in zip(product_ids, acquisition_dates, strict=True):
                candidate = candidates[product_id]
                if candidate.acquisition_time.date().isoformat() != expected_date:
                    raise ValueError("Selected candidate date no longer matches frozen Fmask selection")
                item = evaluate_candidate(candidate, observation, contract, filesystem, retrieval_config)
                if not item.accepted or item.chip is None:
                    failure_reason = item.rejection_reason or "full_chip_rejected"
                    break
                evaluated.append(item)
        except Exception as exc:
            failure_reason = type(exc).__name__
        attempted += 1
        if len(evaluated) != 4:
            failures.append(
                {
                    "source_row_id": source_row_id,
                    "status": "full_chip_validation_failed",
                    "reason": failure_reason,
                }
            )
            failed_ids.add(source_row_id)
            atomic_json(failures_path, failures)
            print(f"embedding_pilot_attempt={attempted}/{maximum_attempts} full_chip_success={len(completed)}", flush=True)
            continue

        cache_rows, cache_seconds = cache_selected(evaluated, observation, contract, step3, config)
        frames = pd.concat([frames, pd.DataFrame(cache_rows)], ignore_index=True)
        frames = frames.sort_values(["source_row_id", "frame_index"])
        atomic_csv(frame_path, relative_cache_paths(frames.copy()))
        timing_row = {
            "source_row_id": source_row_id,
            "authentication_session_setup_seconds": authentication_setup_seconds if not completed else 0.0,
            "metadata_resolution_seconds": 0.0,
            "fmask_read_seconds": sum(item.fmask_read.elapsed_seconds for item in evaluated),
            "six_band_read_seconds": sum(item.six_band_read_seconds for item in evaluated),
            "preprocessing_deferred_seconds": 0.0,
            "cache_write_seconds": cache_seconds,
            "full_chip_row_seconds": time.perf_counter() - row_started,
            "fmask_bytes_read_by_client": sum(item.fmask_read.bytes_read_by_client for item in evaluated),
            "six_band_bytes_read_by_client": sum(item.six_band_bytes_read_by_client for item in evaluated),
        }
        timing = pd.concat([timing, pd.DataFrame([timing_row])], ignore_index=True)
        atomic_csv(timing_path, timing.sort_values("source_row_id"))
        completed.add(source_row_id)
        assert_runtime_secrets_not_persisted()
        print(f"embedding_pilot_attempt={attempted}/{maximum_attempts} full_chip_success={len(completed)}", flush=True)

    if len(completed) < minimum:
        raise SystemExit("STOP: fewer than 32 bounded rows passed full-chip validation")
    frames = pd.read_csv(frame_path)
    metrics = run_embeddings(frames, sample, contract, step3, config)
    metrics["full_chip_attempt_count"] = attempted
    metrics["full_chip_failure_count"] = len(failures)
    metrics["authentication_session_setup_seconds"] = authentication_setup_seconds
    atomic_json(ROOT / config["embedding_pilot"]["metrics"], metrics)
    assert_runtime_secrets_not_persisted()
    print(json.dumps({"status": metrics["status"], "rows": metrics.get("rows", 0)}, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    finally:
        for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
            os.environ.pop(name, None)
