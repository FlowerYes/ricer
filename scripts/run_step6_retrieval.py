#!/usr/bin/env python3
"""Resumable full-chip eligibility and frozen T4 embedding runner for Step 6.

Target labels are absent from this process. A row is terminally ineligible only when
the frozen scientific rules fail without any transient asset error. Complete rows are
committed atomically to SQLite before their temporary raster chips are evicted.
"""

from __future__ import annotations

import argparse
import atexit
import fcntl
import gc
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from prithvi.authenticated_hls import (  # noqa: E402
    EvaluatedCandidate,
    HLSCandidate,
    authenticated_raster_access,
    evaluate_candidate,
    inspect_authentication,
    planetary_computer_candidate,
    planetary_computer_raster_access,
    select_evaluated_candidates,
)
from prithvi.encoder import PrithviEncoder  # noqa: E402
from prithvi.eo_retrieval import Observation  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.multitemporal import stack_inputs  # noqa: E402
from prithvi.preprocessing import load_prithvi_input  # noqa: E402
from prithvi.step6_state import (  # noqa: E402
    claim_row,
    connect,
    mark_retryable_failure,
    mark_terminal_ineligible,
    recover_interrupted_rows,
    state_counts,
    store_complete_embedding,
    transaction,
    utc_now,
)
from prithvi.step6_progress import write_progress  # noqa: E402
from run_step5_authenticated_pilot import (  # noqa: E402
    assert_runtime_secrets_not_persisted,
    cache_selected,
)


def acquire_single_worker() -> Any:
    lock = Path("/tmp/wildfire-prithvi-step6-retrieval.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise SystemExit("STOP: another Step 6 retrieval worker is already active") from None
    for stale in Path("/tmp").glob("wildfire-earthdata-gdal-*"):
        stale.unlink(missing_ok=True)
    return lock


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_candidates(state: Any, source_row_id: int) -> list[HLSCandidate]:
    rows = state.execute(
        """SELECT p.product_id,p.collection,p.acquisition_time,p.assets_json,
                  p.granule_cloud_percent,p.stable_item_url
           FROM row_candidates c JOIN products p USING(product_id)
           WHERE c.source_row_id=? ORDER BY c.candidate_order""",
        (source_row_id,),
    ).fetchall()
    return [
        HLSCandidate(
            product_id=str(row["product_id"]),
            collection=str(row["collection"]),
            acquisition_time=pd.Timestamp(row["acquisition_time"]).to_pydatetime(),
            assets=json.loads(row["assets_json"]),
            granule_cloud_percent=(
                None if row["granule_cloud_percent"] is None else float(row["granule_cloud_percent"])
            ),
            stable_item_url=str(row["stable_item_url"]),
        )
        for row in rows
    ]


def evaluate_row(
    candidates: list[HLSCandidate],
    observation: Observation,
    contract: dict[str, Any],
    access: Any,
    retrieval: dict[str, Any],
) -> tuple[list[EvaluatedCandidate], list[dict[str, Any]], int]:
    evaluated: list[EvaluatedCandidate] = []
    audit: list[dict[str, Any]] = []
    transient_errors = 0
    for candidate in candidates:
        try:
            item = evaluate_candidate(candidate, observation, contract, access, retrieval)
        except Exception as exc:
            transient_errors += 1
            audit.append({
                "product_id": candidate.product_id,
                "collection": candidate.collection,
                "acquisition_time": candidate.acquisition_time.isoformat(),
                "status": "transient_asset_error",
                "reason_code": type(exc).__name__,
                "selected_for_t4": 0,
            })
            continue
        evaluated.append(item)
        stats = item.statistics
        audit.append({
            "product_id": candidate.product_id,
            "collection": candidate.collection,
            "acquisition_time": candidate.acquisition_time.isoformat(),
            "status": "full_chip_accept" if item.accepted else "full_chip_reject",
            "reason_code": item.rejection_reason,
            "selected_for_t4": 0,
            "valid_fraction": stats.valid_fraction,
            "cloud_fraction": stats.cloud_fraction,
            "cloud_shadow_fraction": stats.cloud_shadow_fraction,
            "snow_fraction": stats.snow_fraction,
            "nodata_fraction": stats.operational_nodata_fraction,
            "water_fraction": stats.water_fraction,
            "fmask_seconds": item.fmask_read.elapsed_seconds,
            "six_band_seconds": item.six_band_read_seconds,
            "bytes_read": item.fmask_read.bytes_read_by_client + item.six_band_bytes_read_by_client,
            "fmask_cache_hit": int(item.fmask_read.persistent_cache_hit),
            "six_band_cache_hit": int(item.six_band_persistent_cache_hit),
            "block_cache_hits": int(item.fmask_read.range_cache_hits)
            + int(item.six_band_range_cache_hits),
            "block_cache_misses": int(item.fmask_read.range_cache_misses)
            + int(item.six_band_range_cache_misses),
            "qa_seconds": item.qa_seconds,
        })
        selected = select_evaluated_candidates(evaluated, observation.target_date, contract)
        if len(selected) == int(contract["num_frames"]):
            selected_ids = {item.candidate.product_id for item in selected}
            for record in audit:
                if record["product_id"] in selected_ids:
                    record["selected_for_t4"] = 1
            return selected, audit, transient_errors
    selected = select_evaluated_candidates(evaluated, observation.target_date, contract)
    selected_ids = {item.candidate.product_id for item in selected}
    for record in audit:
        if record["product_id"] in selected_ids:
            record["selected_for_t4"] = 1
    return selected, audit, transient_errors


def store_candidate_audit(state: Any, source_row_id: int, audit: list[dict[str, Any]]) -> None:
    with transaction(state):
        state.execute(
            "UPDATE candidate_qa SET selected_for_t4=0 WHERE source_row_id=?",
            (source_row_id,),
        )
        for row in audit:
            state.execute(
                """INSERT OR REPLACE INTO candidate_qa(
                     source_row_id,product_id,collection,acquisition_time,status,
                     reason_code,selected_for_t4,valid_fraction,cloud_fraction,
                     cloud_shadow_fraction,snow_fraction,nodata_fraction,water_fraction,
                     fmask_seconds,six_band_seconds,bytes_read,
                     fmask_cache_hit,six_band_cache_hit
                   ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    source_row_id, row["product_id"], row["collection"], row["acquisition_time"],
                    row["status"], row.get("reason_code"), int(row["selected_for_t4"]),
                    row.get("valid_fraction"), row.get("cloud_fraction"),
                    row.get("cloud_shadow_fraction"), row.get("snow_fraction"),
                    row.get("nodata_fraction"), row.get("water_fraction"),
                    float(row.get("fmask_seconds", 0.0)), float(row.get("six_band_seconds", 0.0)),
                    int(row.get("bytes_read", 0)),
                    int(row.get("fmask_cache_hit", 0)), int(row.get("six_band_cache_hit", 0)),
                ),
            )


def store_metrics(
    state: Any,
    source_row_id: int,
    attempt: int,
    outcome: str,
    audit: list[dict[str, Any]],
    *,
    preprocessing: float,
    inference: float,
    cache_write: float,
    total: float,
) -> None:
    with transaction(state):
        state.execute(
            """INSERT OR REPLACE INTO row_metrics(
                 source_row_id,attempt,outcome,fmask_seconds,six_band_seconds,
                 qa_seconds,preprocessing_seconds,inference_seconds,
                 cache_write_seconds,bytes_read,total_seconds
               ) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (
                source_row_id, attempt, outcome,
                sum(float(row.get("fmask_seconds", 0.0)) for row in audit),
                sum(float(row.get("six_band_seconds", 0.0)) for row in audit),
                sum(float(row.get("qa_seconds", 0.0)) for row in audit),
                preprocessing, inference, cache_write,
                sum(int(row.get("bytes_read", 0)) for row in audit), total,
            ),
        )


def frame_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "frame_index": int(row["frame_index"]),
        "product_id": str(row["product_id"]),
        "collection": str(row["collection"]),
        "acquisition_time": str(row["eo_acquisition_time"]),
        "acquisition_date": str(row["eo_acquisition_date"]),
        "days_before_target": int(row["days_before_target"]),
        "valid_fraction": float(row["valid_fraction"]),
        "cloud_fraction": float(row["cloud_fraction"]),
        "cloud_shadow_fraction": float(row["cloud_shadow_fraction"]),
        "snow_fraction": float(row["snow_fraction"]),
        "nodata_fraction": float(row["nodata_fraction"]),
        "water_fraction": float(row["water_fraction"]),
        "chip_sha256": str(row["chip_sha256"]),
        "fmask_sha256": str(row["fmask_sha256"]),
        "preprocessing_version": "eo_contract_v1",
        "eo_contract_version": 1,
    }


def embed_selected(
    selected: list[EvaluatedCandidate],
    observation: Observation,
    contract: dict[str, Any],
    step3: dict[str, Any],
    config: dict[str, Any],
    encoder: PrithviEncoder,
) -> tuple[np.ndarray, list[dict[str, Any]], float, float, float]:
    cache_config = json.loads(json.dumps(config))
    cache_config["retrieval"]["cache_directory"] = config["retrieval"]["bounded_raster_cache_directory"]
    cache_started = time.perf_counter()
    cached, _ = cache_selected(selected, observation, contract, step3, cache_config)
    cache_seconds = time.perf_counter() - cache_started
    preprocessing_started = time.perf_counter()
    inputs = [
        load_prithvi_input(
            row["local_chip"], row["local_fmask"], row["eo_acquisition_date"],
            observation.latitude, observation.longitude, step3["eo"],
            dict(step3["model"]) | {"num_frames": 1, "input_shape": [1, 6, 1, 224, 224]},
        )
        for row in cached
    ]
    stacked = stack_inputs(inputs)
    if tuple(stacked.pixels.shape) != tuple(contract["preprocessing"]["expected_tensor_shape"]):
        raise ValueError("Step 6 T4 tensor shape changed")
    preprocessing_seconds = time.perf_counter() - preprocessing_started
    if encoder.device.type == "cuda":
        torch.cuda.synchronize()
    inference_started = time.perf_counter()
    embedding, _, _ = encoder.encode(
        stacked.pixels, stacked.temporal_coords, stacked.location_coords, stacked.valid_patch_mask
    )
    if encoder.device.type == "cuda":
        torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - inference_started
    return embedding.astype(np.float32), cached, cache_seconds, preprocessing_seconds, inference_seconds


def evict_row_cache(rows: list[dict[str, Any]], cache_root: Path) -> None:
    directories = {Path(row["local_chip"]).resolve().parent for row in rows}
    resolved_root = cache_root.resolve()
    for directory in directories:
        if resolved_root not in directory.parents:
            raise ValueError("Refused to evict raster outside the bounded Step 6 cache")
        shutil.rmtree(directory, ignore_errors=True)


def enforce_cache_bound(root: Path, maximum_bytes: int) -> int:
    if not root.exists():
        return 0
    files = [path for path in root.rglob("*") if path.is_file()]
    total = sum(path.stat().st_size for path in files)
    removed = 0
    for path in sorted(files, key=lambda value: value.stat().st_mtime):
        if total <= maximum_bytes:
            break
        size = path.stat().st_size
        path.unlink(missing_ok=True)
        total -= size
        removed += 1
    return removed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-rows", type=int)
    parser.add_argument("--split", choices=["train", "validation", "test"])
    parser.add_argument("--auth-only", action="store_true")
    parser.add_argument("--backend", choices=["nasa", "planetary_computer"], default="nasa")
    parser.add_argument("--minimum-year", type=int)
    parser.add_argument("--io-workers", type=int, default=1)
    parser.add_argument("--state-database", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--progress-output", type=Path)
    parser.add_argument("--metrics-output", type=Path)
    args = parser.parse_args()
    worker_lock = acquire_single_worker()
    atexit.register(worker_lock.close)
    config = load_yaml(ROOT / "configs/step6_matched_benchmark.yaml")
    if not args.auth_only and (
        args.max_new_rows is None
        or args.max_new_rows < 1
        or args.max_new_rows > int(config["retrieval"]["maximum_rows_per_process"])
    ):
        raise SystemExit(
            "STOP: retrieval requires a positive --max-new-rows no larger than the frozen process bound"
        )
    contract = load_yaml(ROOT / config["eo_contract"])
    step3 = load_yaml(ROOT / config["step3_config"])
    if contract.get("contract_version") != 1 or contract.get("contract_status") != "frozen":
        raise SystemExit("STOP: frozen EO contract integrity failure")
    if not 1 <= int(args.io_workers) <= 8:
        raise SystemExit("STOP: I/O worker count must be between 1 and 8")
    if args.backend == "planetary_computer" and (args.minimum_year is None or args.minimum_year < 2020):
        raise SystemExit("STOP: Planetary Computer production requires --minimum-year 2020 or later")
    if args.backend == "nasa":
        if not inspect_authentication().available:
            raise SystemExit("Earthdata authentication: FAILED")
        try:
            access = authenticated_raster_access()
        except Exception:
            raise SystemExit("Earthdata authentication: FAILED") from None
        print("Earthdata authentication: SUCCESS", flush=True)
    else:
        access = planetary_computer_raster_access()
        print("Planetary Computer access: SUCCESS", flush=True)
    atexit.register(access.close)
    for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
        os.environ.pop(name, None)
    if args.auth_only:
        return
    assert_runtime_secrets_not_persisted()

    state_path = args.state_database or ROOT / config["state"]["database"]
    state = connect(state_path)
    recovered = recover_interrupted_rows(state, minimum_year=args.minimum_year)
    maximum_attempts = int(config["state"]["maximum_total_row_attempts"])
    where = "status IN ('pending_fmask','retryable_failure') AND attempt_count < ?"
    parameters: list[Any] = [maximum_attempts]
    if args.split:
        where += " AND split=?"
        parameters.append(args.split)
    if args.minimum_year is not None:
        where += " AND year>=?"
        parameters.append(int(args.minimum_year))
    query = f"""SELECT * FROM row_state WHERE {where}
                ORDER BY CASE split WHEN 'train' THEN 0 WHEN 'validation' THEN 1 ELSE 2 END,
                spatial_group,target_date,source_row_id"""
    query += " LIMIT ?"
    parameters.append(int(args.max_new_rows))
    rows = state.execute(query, parameters).fetchall()
    retrieval = dict(config["retrieval"])
    if args.cache_root is not None:
        cache_override = args.cache_root.resolve()
        retrieval["bounded_cache_root"] = str(cache_override)
        retrieval["fmask_window_cache_directory"] = str(cache_override / "fmask")
        retrieval["six_band_window_cache_directory"] = str(cache_override / "six_band_windows")
        retrieval["bounded_raster_cache_directory"] = str(cache_override / "selected")
        config["retrieval"]["bounded_raster_cache_directory"] = str(cache_override / "selected")
    retrieval["fmask_window_cache_directory"] = str(Path(retrieval["fmask_window_cache_directory"]))
    if int(args.io_workers) > 1:
        retrieval["asset_read_workers"] = 1
    cache_root = Path(retrieval["bounded_raster_cache_directory"])
    bounded_root = Path(retrieval["bounded_cache_root"])
    enforce_cache_bound(bounded_root, int(retrieval["bounded_cache_max_bytes"]))
    encoder: PrithviEncoder | None = None
    processed = 0
    work: list[tuple[dict[str, Any], list[HLSCandidate], Observation, float, str | None]] = []
    for row in rows:
        source_row_id = int(row["source_row_id"])
        if args.minimum_year is not None and int(row["year"]) < int(args.minimum_year):
            raise RuntimeError("Historical row escaped the retrieval scope")
        if not claim_row(state, source_row_id, minimum_year=args.minimum_year):
            continue
        observation = Observation(
            source_row_id, float(row["latitude"]), float(row["longitude"]), str(row["target_date"])
        )
        started = time.perf_counter()
        setup_error = None
        candidates: list[HLSCandidate] = []
        try:
            candidates = load_candidates(state, source_row_id)
            if args.backend == "planetary_computer":
                candidates = [
                    planetary_computer_candidate(candidate)
                    for candidate in candidates
                    if candidate.acquisition_time.year >= int(args.minimum_year)
                ]
        except Exception as exc:
            setup_error = type(exc).__name__
        work.append((dict(row), candidates, observation, started, setup_error))

    def evaluate_work(
        item: tuple[dict[str, Any], list[HLSCandidate], Observation, float, str | None]
    ) -> tuple[dict[str, Any], list[HLSCandidate], Observation, float, list[EvaluatedCandidate], list[dict[str, Any]], int, str | None]:
        row, candidates, observation, started, setup_error = item
        if setup_error is not None:
            return row, candidates, observation, started, [], [], 1, setup_error
        try:
            selected, audit, transient_errors = evaluate_row(
                candidates, observation, contract, access, retrieval
            )
            return row, candidates, observation, started, selected, audit, transient_errors, None
        except Exception as exc:
            return row, candidates, observation, started, [], [], 1, type(exc).__name__

    if int(args.io_workers) == 1:
        evaluated_rows = [evaluate_work(item) for item in work]
    else:
        with ThreadPoolExecutor(max_workers=int(args.io_workers)) as pool:
            evaluated_rows = list(pool.map(evaluate_work, work))

    for row, candidates, observation, started, selected, audit, transient_errors, row_error in evaluated_rows:
        source_row_id = int(row["source_row_id"])
        attempt = int(row["attempt_count"]) + 1
        audit = list(audit) if row_error is None else []
        preprocessing = inference = cache_write = 0.0
        outcome = "retryable_failure"
        try:
            if row_error is not None:
                raise RuntimeError(row_error)
            store_candidate_audit(state, source_row_id, audit)
            if transient_errors:
                mark_retryable_failure(
                    state, source_row_id, "candidate_asset_error", increment_attempt=False
                )
                outcome = "retryable_failure"
            elif len(selected) != int(contract["num_frames"]):
                accepted = sum(row.get("status") == "full_chip_accept" for row in audit)
                reason = (
                    "no_full_chip_qualified_candidates" if accepted == 0
                    else "fewer_than_four_spaced_full_chip_qualified_frames"
                )
                mark_terminal_ineligible(state, source_row_id, reason, candidate_count=len(candidates))
                outcome = "terminal_ineligible"
            else:
                if encoder is None:
                    model = dict(step3["model"]) | {"num_frames": 4, "input_shape": [1, 6, 4, 224, 224]}
                    encoder = PrithviEncoder(model)
                embedding, cached, cache_write, preprocessing, inference = embed_selected(
                    selected, observation, contract, step3, config, encoder
                )
                store_complete_embedding(
                    state,
                    source_row_id,
                    embedding,
                    [frame_record(item) for item in cached],
                    provenance_source=(
                        "step6_planetary_computer_full_chip"
                        if args.backend == "planetary_computer"
                        else "step6_authenticated_full_chip"
                    ),
                )
                evict_row_cache(cached, cache_root)
                outcome = "embedding_complete"
        except Exception as exc:
            mark_retryable_failure(state, source_row_id, type(exc).__name__, increment_attempt=False)
            outcome = "retryable_failure"
        total = time.perf_counter() - started
        store_metrics(
            state, source_row_id, attempt, outcome, audit,
            preprocessing=preprocessing, inference=inference, cache_write=cache_write, total=total,
        )
        enforce_cache_bound(bounded_root, int(retrieval["bounded_cache_max_bytes"]))
        processed += 1
        counts = state_counts(state)
        metrics_path = args.metrics_output or ROOT / config["outputs"]["retrieval_metrics"]
        if not metrics_path.is_absolute():
            metrics_path = ROOT / metrics_path
        atomic_json(metrics_path, {
            "status": "in_progress",
            "rows_processed_this_run": processed,
            "recovered_interrupted_rows": recovered,
            "state_counts": counts,
            "contains_credentials": False,
        })
        progress_path = args.progress_output
        if progress_path is not None and not progress_path.is_absolute():
            progress_path = ROOT / progress_path
        write_progress(
            state,
            ROOT,
            config,
            "RUNNING",
            minimum_year=args.minimum_year,
            output_path=progress_path,
        )
        print(
            f"step6_row_complete={source_row_id} outcome={outcome} processed_this_run={processed}",
            flush=True,
        )
        assert_runtime_secrets_not_persisted()

    counts = state_counts(state)
    exhausted_query = """SELECT count(*) FROM row_state
                         WHERE status='retryable_failure' AND attempt_count>=?"""
    exhausted_parameters: list[Any] = [maximum_attempts]
    if args.minimum_year is not None:
        exhausted_query += " AND year>=?"
        exhausted_parameters.append(int(args.minimum_year))
    exhausted = state.execute(exhausted_query, exhausted_parameters).fetchone()[0]
    state.close()
    if encoder is not None:
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(json.dumps({
        "processed_this_run": processed,
        "state_counts": counts,
        "transient_failures_exhausted": exhausted,
    }, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    finally:
        for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
            os.environ.pop(name, None)
