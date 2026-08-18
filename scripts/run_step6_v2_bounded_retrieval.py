#!/usr/bin/env python3
"""Crash-safe Fmask-free EO contract v2 retrieval for the frozen bounded cohort."""

from __future__ import annotations

import argparse
import atexit
import fcntl
import gc
import hashlib
import json
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.authenticated_hls import (  # noqa: E402
    _network_received_bytes,
    planetary_computer_candidate,
    planetary_computer_raster_access,
)
from prithvi.encoder import PrithviEncoder  # noqa: E402
from prithvi.eo_retrieval import Observation  # noqa: E402
from prithvi.multitemporal import stack_inputs  # noqa: E402
from prithvi.step6_state import (  # noqa: E402
    claim_row,
    connect,
    mark_retryable_failure,
    mark_terminal_ineligible,
    recover_interrupted_rows,
    store_complete_embedding,
    transaction,
    utc_now,
)
from prithvi.v2_bounded import ensure_counters, write_v2_progress  # noqa: E402
from prithvi.step9_full import write_step9_progress  # noqa: E402
from prithvi.v2_pipeline import (  # noqa: E402
    candidate_from_product_row,
    read_spectral_window,
    spectral_input,
)


DEFAULT_STATE = ROOT / "artifacts/step6/v2_bounded_state.sqlite"
DEFAULT_PROGRESS = ROOT / "artifacts/step6/v2_bounded_progress.json"


def acquire_lock() -> Any:
    lock = Path("/tmp/wildfire-prithvi-step6-v2-bounded.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise SystemExit("STOP: another bounded v2 retrieval worker is active") from None
    return lock


def candidate_rows(state: sqlite3.Connection, source_row_id: int) -> list[Any]:
    return state.execute(
        """SELECT p.* FROM row_candidates rc JOIN products p USING(product_id)
           WHERE rc.source_row_id=? ORDER BY rc.candidate_order""",
        (source_row_id,),
    ).fetchall()


def error_code(exc: BaseException) -> str:
    value = str(exc).lower()
    for code in ("429", "403", "500", "502", "503", "504"):
        if code in value:
            return f"http_{code}"
    return "timeout" if "timeout" in value or "timed out" in value else type(exc).__name__


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-rows", type=int, required=True)
    parser.add_argument("--io-workers", type=int, default=8)
    parser.add_argument("--state-database", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--progress-output", type=Path, default=DEFAULT_PROGRESS)
    parser.add_argument("--source-row-id", type=int)
    parser.add_argument("--step9-mode", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.max_new_rows <= 512:
        raise SystemExit("STOP: bounded v2 child size must be between 1 and 512")
    if not 1 <= args.io_workers <= 8:
        raise SystemExit("STOP: bounded v2 I/O workers must be between 1 and 8")
    lock = acquire_lock()
    atexit.register(lock.close)

    contract = yaml.safe_load((ROOT / "configs/eo_contract_v2.yaml").read_text())
    v1 = yaml.safe_load((ROOT / "configs/eo_contract_v1.yaml").read_text())
    step3 = yaml.safe_load((ROOT / "configs/step3_prithvi.yaml").read_text())
    step6 = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text())
    if contract["contract_version"] != 2 or contract["scene_selection"]["fmask_raster_retrieval"]:
        raise SystemExit("STOP: approved Fmask-free eo_contract_v2 integrity failure")
    state_path = args.state_database if args.state_database.is_absolute() else ROOT / args.state_database
    progress_path = args.progress_output if args.progress_output.is_absolute() else ROOT / args.progress_output
    state = connect(state_path)
    ensure_counters(state)
    progress_writer = write_step9_progress if args.step9_mode else write_v2_progress
    if json.loads(state.execute("SELECT value FROM metadata WHERE key='eo_contract_version'").fetchone()[0]) != 2:
        raise SystemExit("STOP: bounded state is not tied to eo_contract_v2")
    recover_interrupted_rows(state, minimum_year=2020)
    query = """SELECT * FROM row_state WHERE year>=2020
               AND status IN ('pending_fmask','retryable_failure') AND attempt_count<3"""
    parameters: list[Any] = []
    if args.source_row_id is not None:
        query += " AND source_row_id=?"
        parameters.append(args.source_row_id)
    query += """ ORDER BY CASE split WHEN 'train' THEN 0 WHEN 'validation' THEN 1 ELSE 2 END,
                 spatial_group,target_date,source_row_id LIMIT ?"""
    parameters.append(args.max_new_rows)
    rows = state.execute(query, parameters).fetchall()
    access = planetary_computer_raster_access()
    atexit.register(access.close)
    retrieval = dict(step6["retrieval"])
    model = dict(step3["model"]) | {"num_frames": 4, "input_shape": [1, 6, 4, 224, 224]}
    encoder = PrithviEncoder(model) if rows else None
    request_lock = threading.Lock()
    attempted_requests = 0
    retry_rows = 0
    claimed: list[tuple[dict[str, Any], list[Any], Observation]] = []
    for row in rows:
        source_row_id = int(row["source_row_id"])
        if int(row["year"]) < 2020:
            raise RuntimeError("Historical row escaped bounded v2 scope")
        if not claim_row(state, source_row_id, minimum_year=2020):
            continue
        if int(row["attempt_count"]) > 0:
            retry_rows += 1
        products = candidate_rows(state, source_row_id)
        if len(products) != 4:
            mark_terminal_ineligible(
                state, source_row_id, "invalid_frozen_v2_t4", candidate_count=len(products)
            )
            continue
        candidates = [planetary_computer_candidate(candidate_from_product_row(item)) for item in products]
        if any(item.acquisition_time.year < 2020 for item in candidates):
            raise RuntimeError("Historical acquisition escaped Planetary Computer scope")
        observation = Observation(
            source_row_id,
            float(row["latitude"]),
            float(row["longitude"]),
            str(row["target_date"]),
        )
        claimed.append((dict(row), candidates, observation))

    def fetch(item: tuple[dict[str, Any], list[Any], Observation]) -> dict[str, Any]:
        nonlocal attempted_requests
        row, candidates, observation = item
        frames = []
        inputs = []
        try:
            for candidate in candidates:
                with request_lock:
                    attempted_requests += 6
                spectral = read_spectral_window(candidate, observation, v1, access, retrieval)
                frame_input = spectral_input(spectral.data, candidate, observation, v1, model)
                frames.append((candidate, spectral.data, frame_input))
                inputs.append(frame_input)
            return {"row": row, "observation": observation, "frames": frames, "inputs": inputs}
        except ValueError as exc:
            return {"row": row, "observation": observation, "terminal_error": error_code(exc)}
        except Exception as exc:
            return {"row": row, "observation": observation, "retryable_error": error_code(exc)}

    bytes_before = _network_received_bytes()
    started = time.perf_counter()
    if args.io_workers == 1:
        results = [fetch(item) for item in claimed]
    else:
        with ThreadPoolExecutor(max_workers=args.io_workers) as pool:
            results = list(pool.map(fetch, claimed))

    transient_errors = 0
    throttles = 0
    for result in results:
        row = result["row"]
        source_row_id = int(row["source_row_id"])
        attempt = int(row["attempt_count"]) + 1
        row_started = time.perf_counter()
        outcome = "retryable_failure"
        try:
            if "terminal_error" in result:
                mark_terminal_ineligible(
                    state,
                    source_row_id,
                    f"spectral_chip_unusable:{result['terminal_error']}",
                    candidate_count=4,
                )
                outcome = "terminal_ineligible"
            elif "retryable_error" in result:
                code = str(result["retryable_error"])
                transient_errors += 1
                throttles += int(code == "http_429")
                mark_retryable_failure(state, source_row_id, code, increment_attempt=False)
                outcome = "retryable_failure"
            else:
                stacked = stack_inputs(result["inputs"])
                if tuple(stacked.pixels.shape) != (1, 6, 4, 224, 224):
                    raise ValueError("v2 T4 tensor shape changed")
                if encoder is None:
                    raise RuntimeError("encoder unavailable")
                if encoder.device.type == "cuda":
                    torch.cuda.synchronize()
                inference_started = time.perf_counter()
                embedding, _, _ = encoder.encode(
                    stacked.pixels,
                    stacked.temporal_coords,
                    stacked.location_coords,
                    stacked.valid_patch_mask,
                )
                if encoder.device.type == "cuda":
                    torch.cuda.synchronize()
                inference_seconds = time.perf_counter() - inference_started
                target = date.fromisoformat(str(result["observation"].target_date))
                frame_records = []
                for index, (candidate, data, frame_input) in enumerate(result["frames"]):
                    acquisition_date = candidate.acquisition_time.date()
                    frame_records.append(
                        {
                            "frame_index": index,
                            "product_id": candidate.product_id,
                            "collection": candidate.collection,
                            "acquisition_time": candidate.acquisition_time.isoformat(),
                            "acquisition_date": acquisition_date.isoformat(),
                            "days_before_target": (target - acquisition_date).days,
                            "valid_fraction": float(frame_input.valid_fraction),
                            "cloud_fraction": -1.0,
                            "cloud_shadow_fraction": -1.0,
                            "snow_fraction": -1.0,
                            "nodata_fraction": 1.0 - float(frame_input.valid_fraction),
                            "water_fraction": -1.0,
                            "chip_sha256": hashlib.sha256(
                                np.ascontiguousarray(data).tobytes()
                            ).hexdigest(),
                            "fmask_sha256": "not_applicable_eo_contract_v2",
                            "preprocessing_version": "eo_contract_v2_spectral_nodata_only",
                            "eo_contract_version": 2,
                        }
                    )
                store_complete_embedding(
                    state,
                    source_row_id,
                    embedding,
                    frame_records,
                    provenance_source="step6_v2_planetary_computer_metadata_t4",
                )
                outcome = "embedding_complete"
                with transaction(state):
                    state.execute(
                        """INSERT OR REPLACE INTO row_metrics(
                           source_row_id,attempt,outcome,preprocessing_seconds,inference_seconds,
                           bytes_read,total_seconds) VALUES(?,?,?,?,?,?,?)""",
                        (
                            source_row_id,
                            attempt,
                            outcome,
                            max(0.0, time.perf_counter() - row_started - inference_seconds),
                            inference_seconds,
                            0,
                            time.perf_counter() - row_started,
                        ),
                    )
        except ValueError as exc:
            mark_terminal_ineligible(
                state, source_row_id, f"spectral_preprocessing_unusable:{type(exc).__name__}", candidate_count=4
            )
            outcome = "terminal_ineligible"
        except Exception as exc:
            code = error_code(exc)
            transient_errors += 1
            throttles += int(code == "http_429")
            mark_retryable_failure(state, source_row_id, code, increment_attempt=False)
            outcome = "retryable_failure"
        progress_writer(state, progress_path, "RUNNING")

    transferred = max(0, _network_received_bytes() - bytes_before)
    ensure_counters(state)
    with transaction(state):
        state.execute(
            """UPDATE v2_counters SET requests=requests+?,bytes_transferred=bytes_transferred+?,
               errors=errors+?,throttles=throttles+?,retries=retries+?,
               last_error=CASE WHEN ? > 0 THEN 'bounded_child_transient_error' ELSE last_error END
               WHERE singleton=1""",
            (
                attempted_requests,
                transferred,
                transient_errors,
                throttles,
                retry_rows,
                transient_errors,
            ),
        )
    payload = progress_writer(state, progress_path, "RUNNING")
    state.close()
    access.close()
    if encoder is not None:
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(
        json.dumps(
            {
                "rows_claimed": len(claimed),
                "requests": attempted_requests,
                "bytes": transferred,
                "errors": transient_errors,
                "throttles": throttles,
                "rows_assessed": payload.get("rows_assessed_this_run", payload.get("rows_assessed", 0)),
                "elapsed_seconds": time.perf_counter() - started,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
