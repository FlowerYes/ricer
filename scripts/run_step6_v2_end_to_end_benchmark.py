#!/usr/bin/env python3
"""Bounded complete-row Planetary Computer benchmark for candidate EO contract v2."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.multitemporal import stack_inputs  # noqa: E402
from prithvi.v2_pipeline import (  # noqa: E402
    candidate_from_product_row,
    read_spectral_window,
    spectral_input,
)


SAMPLE = ROOT / "artifacts/step6/v2_end_to_end_sample.csv"
SUMMARY = ROOT / "artifacts/step6/v2_end_to_end_benchmark.json"


def monitor(stop: threading.Event, samples: list[dict[str, float]]) -> None:
    try:
        import psutil

        process = psutil.Process()
        process.cpu_percent(None)
    except Exception:
        process = None
    while not stop.wait(0.5):
        item = {"cpu_percent": 0.0, "memory_bytes": 0.0, "gpu_percent": 0.0, "gpu_memory_mb": 0.0}
        if process is not None:
            try:
                item["cpu_percent"] = float(process.cpu_percent(None))
                item["memory_bytes"] = float(process.memory_info().rss)
            except Exception:
                pass
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                gpu, memory = result.stdout.strip().splitlines()[0].split(",")
                item["gpu_percent"] = float(gpu.strip())
                item["gpu_memory_mb"] = float(memory.strip())
        except Exception:
            pass
        samples.append(item)


def build_sample(selection: pd.DataFrame, size: int) -> pd.DataFrame:
    eligible = selection[
        selection.v2_t4_available.astype(bool) & (selection.split == "train")
    ].copy()
    eligible["_hash"] = eligible.source_row_id.map(
        lambda value: hashlib.sha256(f"step6-v2-e2e:20260815:{int(value)}".encode()).hexdigest()
    )
    eligible["_rank"] = eligible.sort_values("_hash").groupby("spatial_group", sort=True).cumcount()
    chosen = eligible.sort_values(["_rank", "_hash", "source_row_id"]).head(size).copy()
    if len(chosen) != size or chosen.source_row_id.nunique() != size:
        raise RuntimeError("Could not build the fixed complete-row benchmark subset")
    columns = [
        "source_row_id", "split", "target_date", "latitude", "longitude", "spatial_group",
        "selected_product_ids", "selected_collections", "selected_acquisition_times",
    ]
    chosen[columns].to_csv(SAMPLE, index=False)
    return chosen[columns]


def classify_error(exc: BaseException) -> str:
    value = str(exc).lower()
    for code in ("429", "403", "500", "502", "503", "504"):
        if code in value:
            return f"http_{code}"
    return "timeout" if "timeout" in value or "timed out" in value else type(exc).__name__


def run(workers: int, sample_size: int) -> dict[str, Any]:
    step6 = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text())
    contract = yaml.safe_load((ROOT / step6["eo_contract"]).read_text())
    step3 = yaml.safe_load((ROOT / step6["step3_config"]).read_text())
    model = dict(step3["model"]) | {"num_frames": 4, "input_shape": [1, 6, 4, 224, 224]}
    selection = pd.read_parquet(ROOT / "artifacts/step6/v2_2020_selection.parquet")
    if SAMPLE.exists():
        sample = pd.read_csv(SAMPLE)
        if len(sample) != sample_size:
            raise RuntimeError("Existing deterministic sample has a different requested size")
    else:
        sample = build_sample(selection, sample_size)
    if not (sample.split == "train").all() or sample.source_row_id.nunique() != sample_size:
        raise RuntimeError("Complete-row benchmark sample integrity failure")

    state = sqlite3.connect(f"file:{ROOT / step6['state']['database']}?mode=ro", uri=True)
    state.row_factory = sqlite3.Row
    product_ids = sorted(
        {product for value in sample.selected_product_ids for product in str(value).split("|")}
    )
    placeholders = ",".join("?" for _ in product_ids)
    products = {
        str(row["product_id"]): planetary_computer_candidate(candidate_from_product_row(row))
        for row in state.execute(
            f"SELECT * FROM products WHERE product_id IN ({placeholders})", product_ids
        )
    }
    state.close()
    if len(products) != len(product_ids):
        raise RuntimeError("One or more selected product records are missing")
    if any(candidate.acquisition_time.year < 2020 for candidate in products.values()):
        raise RuntimeError("Historical product entered the 2020+ v2 benchmark")

    access = planetary_computer_raster_access()
    encoder = PrithviEncoder(model)
    retrieval = dict(step6["retrieval"])

    def fetch(row: Any) -> tuple[int, list[Any], int]:
        observation = Observation(
            int(row.source_row_id), float(row.latitude), float(row.longitude), str(row.target_date)
        )
        inputs = []
        opens = 0
        for product_id in str(row.selected_product_ids).split("|"):
            candidate = products[product_id]
            result = read_spectral_window(candidate, observation, contract, access, retrieval)
            opens += result.logical_asset_opens
            inputs.append(spectral_input(result.data, candidate, observation, contract, model))
        return int(row.source_row_id), inputs, opens

    samples: list[dict[str, float]] = []
    stop = threading.Event()
    sampler = threading.Thread(target=monitor, args=(stop, samples), daemon=True)
    cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    bytes_before = _network_received_bytes()
    started = time.perf_counter()
    sampler.start()
    completed = 0
    requests = 0
    retries = 0
    errors: dict[str, int] = {}
    embedding_hashes: list[str] = []
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fetch, row): row for row in sample.itertuples(index=False)}
            for future in as_completed(futures):
                try:
                    source_row_id, inputs, opens = future.result()
                    requests += opens
                    stacked = stack_inputs(inputs)
                    if tuple(stacked.pixels.shape) != (1, 6, 4, 224, 224):
                        raise ValueError("v2 T4 tensor shape changed")
                    if encoder.device.type == "cuda":
                        torch.cuda.synchronize()
                    embedding, _, _ = encoder.encode(
                        stacked.pixels,
                        stacked.temporal_coords,
                        stacked.location_coords,
                        stacked.valid_patch_mask,
                    )
                    if encoder.device.type == "cuda":
                        torch.cuda.synchronize()
                    if embedding.shape != (192,) or not np.isfinite(embedding).all():
                        raise ValueError("Invalid frozen 192-D embedding")
                    embedding_hashes.append(
                        hashlib.sha256(np.ascontiguousarray(embedding).tobytes()).hexdigest()
                    )
                    completed += 1
                except Exception as exc:
                    key = classify_error(exc)
                    errors[key] = errors.get(key, 0) + 1
    finally:
        elapsed = time.perf_counter() - started
        bytes_after = _network_received_bytes()
        stop.set()
        sampler.join(timeout=3)
        access.close()
    cpu_after = resource.getrusage(resource.RUSAGE_SELF)
    cpu_seconds = (cpu_after.ru_utime + cpu_after.ru_stime) - (cpu_before.ru_utime + cpu_before.ru_stime)
    transferred = max(0, bytes_after - bytes_before)
    result = {
        "implementation": "metadata_t4_then_planetary_computer_six_band_then_frozen_tiny_tl",
        "workers": workers,
        "sample_rows": sample_size,
        "rows_completed": completed,
        "wall_seconds": elapsed,
        "rows_per_hour": 3600 * completed / elapsed,
        "remote_requests": requests,
        "bytes_transferred_approximate": transferred,
        "mb_per_second": transferred / 1e6 / elapsed,
        "cpu_process_percent_of_one_core": 100 * cpu_seconds / elapsed,
        "cpu_sample_mean_percent": float(np.mean([item["cpu_percent"] for item in samples])) if samples else None,
        "memory_peak_bytes": int(max((item["memory_bytes"] for item in samples), default=0)),
        "gpu_mean_percent": float(np.mean([item["gpu_percent"] for item in samples])) if samples else None,
        "gpu_peak_memory_mb": float(max((item["gpu_memory_mb"] for item in samples), default=0)),
        "http_429s": int(errors.get("http_429", 0)),
        "http_403s": int(errors.get("http_403", 0)),
        "http_5xx": int(sum(errors.get(f"http_{code}", 0) for code in (500, 502, 503, 504))),
        "timeouts": int(errors.get("timeout", 0)),
        "other_errors": int(sum(errors.values()) - sum(errors.get(key, 0) for key in ["http_429", "http_403", "http_500", "http_502", "http_503", "http_504", "timeout"])),
        "retries": retries,
        "finite_192d_embeddings": completed,
        "distinct_embedding_hashes": len(set(embedding_hashes)),
        "fmask_remote_requests": 0,
        "population_state_mutated": False,
        "contains_credentials": False,
        "contains_signed_urls": False,
    }
    atomic_json(ROOT / f"artifacts/step6/v2_e2e_workers_{workers}.json", result)
    print(json.dumps(result, sort_keys=True))
    return result


def aggregate() -> None:
    values = [
        json.loads((ROOT / f"artifacts/step6/v2_e2e_workers_{workers}.json").read_text())
        for workers in (1, 2, 4, 8)
        if (ROOT / f"artifacts/step6/v2_e2e_workers_{workers}.json").exists()
    ]
    if not values:
        raise RuntimeError("No bounded v2 benchmark results exist")
    healthy = [
        item for item in values
        if item["rows_completed"] == item["sample_rows"]
        and not any(item[key] for key in ["http_429s", "http_403s", "http_5xx", "timeouts", "other_errors"])
    ]
    best = max(healthy, key=lambda item: item["rows_per_hour"]) if healthy else None
    projection = json.loads((ROOT / "artifacts/step6/v2_population_projection.json").read_text())
    eligible = int(projection["v2_population"]["eligible_rows"])
    summary = {
        "configurations": values,
        "best_healthy_workers": None if best is None else int(best["workers"]),
        "best_complete_row_rows_per_hour": None if best is None else float(best["rows_per_hour"]),
        "projected_eligible_row_runtime_hours": None if best is None else eligible / float(best["rows_per_hour"]),
        "projected_total_2020_cohort_wall_hours_at_observed_complete_row_rate": None if best is None else eligible / float(best["rows_per_hour"]),
        "contains_credentials": False,
        "contains_signed_urls": False,
    }
    atomic_json(SUMMARY, summary)
    print(json.dumps(summary, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=[1, 2, 4, 8])
    parser.add_argument("--sample-size", type=int, default=24)
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        aggregate()
    elif args.workers:
        run(args.workers, args.sample_size)
    else:
        parser.error("choose --workers or --aggregate")


if __name__ == "__main__":
    main()
