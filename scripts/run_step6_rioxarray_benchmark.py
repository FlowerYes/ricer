#!/usr/bin/env python3
"""One bounded current-vs-rioxarray COG access benchmark pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import dask
import numpy as np
import pandas as pd
import rasterio
import rioxarray
import yaml
from rasterio.transform import Affine
from rasterio.windows import Window
from rasterio.warp import transform as transform_coordinates


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import prithvi.authenticated_hls as hls  # noqa: E402
from prithvi.authenticated_hls import AssetReadMetrics, authenticated_raster_access  # noqa: E402
from prithvi.encoder import PrithviEncoder  # noqa: E402
from prithvi.eo_retrieval import Observation  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from run_step6_retrieval import embed_selected, evaluate_row, load_candidates  # noqa: E402


def sampler(
    stop: threading.Event,
    cpu_gpu: list[float],
    memory: list[float],
    rss: list[int],
    file_handles: list[int],
) -> None:
    total_memory_kib = int(
        next(
            line.split()[1]
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
            if line.startswith("MemTotal:")
        )
    )
    while not stop.wait(0.5):
        status = Path("/proc/self/status").read_text(encoding="utf-8").splitlines()
        rss_kib = int(next(line.split()[1] for line in status if line.startswith("VmRSS:")))
        memory.append(100.0 * rss_kib / total_memory_kib)
        rss.append(rss_kib * 1024)
        file_handles.append(len(list(Path("/proc/self/fd").iterdir())))
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3, check=False,
            )
            if result.returncode == 0:
                cpu_gpu.extend(float(value) for value in result.stdout.split() if value.isdigit())
        except (OSError, subprocess.SubprocessError, ValueError):
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--implementation", choices=["rasterio", "rioxarray_lock_false"], required=True)
    parser.add_argument("--threads", type=int, choices=[1, 2, 4, 8], required=True)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args()
    if args.cache_root.exists():
        raise SystemExit("STOP: benchmark cache root already exists")
    config: dict[str, Any] = yaml.safe_load(
        (ROOT / "configs/step6_matched_benchmark.yaml").read_text(encoding="utf-8")
    )
    contract = yaml.safe_load((ROOT / config["eo_contract"]).read_text(encoding="utf-8"))
    step3 = yaml.safe_load((ROOT / config["step3_config"]).read_text(encoding="utf-8"))
    subset = pd.read_csv(args.subset)
    ids = subset.source_row_id.astype(int).tolist()
    state = sqlite3.connect(f"file:{ROOT / config['state']['database']}?mode=ro", uri=True)
    state.row_factory = sqlite3.Row
    placeholders = ",".join("?" for _ in ids)
    found = state.execute(
        f"SELECT * FROM row_state WHERE source_row_id IN ({placeholders})", ids
    ).fetchall()
    by_id = {int(row["source_row_id"]): row for row in found}
    work = []
    for source_row_id in ids:
        row = by_id[source_row_id]
        if str(row["split"]) != "train" or str(row["status"]) not in {"pending_fmask", "retryable_failure"}:
            raise RuntimeError("Benchmark subset is no longer unresolved TRAIN-only")
        observation = Observation(
            source_row_id, float(row["latitude"]), float(row["longitude"]), str(row["target_date"])
        )
        work.append((source_row_id, load_candidates(state, source_row_id), observation))
    state.close()
    retrieval = dict(config["retrieval"])
    retrieval["fmask_window_cache_directory"] = str(args.cache_root / "exact_fmask")
    retrieval["six_band_window_cache_directory"] = str(args.cache_root / "exact_six_band")
    config["retrieval"]["bounded_raster_cache_directory"] = str(args.cache_root / "selected")
    access = authenticated_raster_access()
    for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
        os.environ.pop(name, None)

    semaphore = threading.BoundedSemaphore(args.threads)
    hashes: dict[str, dict[str, Any]] = {}
    hashes_lock = threading.Lock()
    original_read = hls.read_remote_window

    def record(href: str, observation: Observation, array: np.ndarray, transform: Affine) -> None:
        identity = hashlib.sha256(
            f"{observation.source_row_id}|{href}".encode("utf-8")
        ).hexdigest()
        with hashes_lock:
            hashes[identity] = {
                "array_sha256": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "transform": [round(float(value), 8) for value in tuple(transform)[:6]],
            }

    def rasterio_read(
        filesystem: Any, href: str, observation: Observation, size: int, fill_value: int,
        **kwargs: Any,
    ) -> tuple[np.ndarray, Affine, Any, AssetReadMetrics]:
        with semaphore:
            result = original_read(filesystem, href, observation, size, fill_value, **kwargs)
        record(href, observation, result[0], result[1])
        return result

    def rioxarray_read(
        filesystem: Any, href: str, observation: Observation, size: int, fill_value: int,
        *, block_size: int, cache_type: str, expected_crs: Any | None = None,
        expected_transform: Affine | None = None, **_: Any,
    ) -> tuple[np.ndarray, Affine, Any, AssetReadMetrics]:
        del block_size, cache_type
        with semaphore:
            started = time.perf_counter()
            network_before = hls._network_received_bytes()
            with rasterio.Env(**filesystem.gdal_options):
                data = rioxarray.open_rasterio(
                    href,
                    lock=False,
                    chunks={"band": 1, "x": 256, "y": 256},
                    cache=False,
                    masked=False,
                    mask_and_scale=False,
                )
                try:
                    transform = data.rio.transform(recalc=False)
                    crs = data.rio.crs
                    xs, ys = transform_coordinates(
                        "EPSG:4326", crs, [observation.longitude], [observation.latitude]
                    )
                    row, col = rasterio.transform.rowcol(transform, xs[0], ys[0])
                    half = size // 2
                    row_start, col_start = int(row) - half, int(col) - half
                    row_stop, col_stop = row_start + size, col_start + size
                    clipped = data.isel(
                        band=0,
                        y=slice(max(0, row_start), min(data.sizes["y"], row_stop)),
                        x=slice(max(0, col_start), min(data.sizes["x"], col_stop)),
                    )
                    with dask.config.set(scheduler="synchronous"):
                        values = np.asarray(clipped.data.compute())
                    array = np.full((size, size), fill_value, dtype=values.dtype)
                    output_row = max(0, -row_start)
                    output_col = max(0, -col_start)
                    array[output_row:output_row + values.shape[0], output_col:output_col + values.shape[1]] = values
                    chip_transform = rasterio.windows.transform(
                        Window(col_start, row_start, size, size), transform
                    )
                finally:
                    data.close()
            if expected_crs is not None and crs != expected_crs:
                raise ValueError(f"Asset CRS mismatch: {crs} != {expected_crs}")
            if expected_transform is not None and not chip_transform.almost_equals(expected_transform):
                raise ValueError("Required HLS assets do not share the same native pixel grid")
            metrics = AssetReadMetrics(
                time.perf_counter() - started,
                max(0, hls._network_received_bytes() - network_before),
                size,
                size,
                bytes_returned_to_rasterio=int(array.nbytes),
            )
        record(href, observation, array, chip_transform)
        return array, chip_transform, crs, metrics

    hls.read_remote_window = rasterio_read if args.implementation == "rasterio" else rioxarray_read
    stop = threading.Event()
    gpu: list[float] = []
    memory: list[float] = []
    rss: list[int] = []
    handles: list[int] = []
    monitor = threading.Thread(target=sampler, args=(stop, gpu, memory, rss, handles), daemon=True)
    monitor.start()
    cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    network_before = hls._network_received_bytes()
    started = time.perf_counter()

    def evaluate(item: tuple[int, list[Any], Observation]) -> tuple[int, list[Any], list[dict[str, Any]], int, Observation]:
        source_row_id, candidates, observation = item
        selected, audit, transient = evaluate_row(
            candidates, observation, contract, access, retrieval
        )
        return source_row_id, selected, audit, transient, observation

    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        evaluated = list(pool.map(evaluate, work))
    encoder: PrithviEncoder | None = None
    outcomes: dict[int, dict[str, Any]] = {}
    audits: list[dict[str, Any]] = []
    transient = 0
    for source_row_id, selected, audit, row_transient, observation in evaluated:
        audits.extend(audit)
        transient += row_transient
        decisions = [
            [str(row["product_id"]), str(row["status"]), str(row.get("reason_code", ""))]
            for row in audit
        ]
        if row_transient:
            outcomes[source_row_id] = {"status": "retryable_failure", "decisions": decisions}
        elif len(selected) != int(contract["num_frames"]):
            outcomes[source_row_id] = {"status": "terminal_ineligible", "decisions": decisions}
        else:
            if encoder is None:
                model = dict(step3["model"]) | {"num_frames": 4, "input_shape": [1, 6, 4, 224, 224]}
                encoder = PrithviEncoder(model)
            embedding, _, _, _, _ = embed_selected(
                selected, observation, contract, step3, config, encoder
            )
            outcomes[source_row_id] = {
                "status": "embedding_complete",
                "decisions": decisions,
                "selected_products": [item.candidate.product_id for item in selected],
                "embedding_sha256": hashlib.sha256(embedding.astype("<f4").tobytes()).hexdigest(),
            }
    wall = time.perf_counter() - started
    network_after = hls._network_received_bytes()
    cpu_after = resource.getrusage(resource.RUSAGE_SELF)
    stop.set()
    monitor.join(timeout=5)
    access.close()
    hls.read_remote_window = original_read
    cpu_seconds = cpu_after.ru_utime + cpu_after.ru_stime - cpu_before.ru_utime - cpu_before.ru_stime
    fmask_seconds = sum(float(row.get("fmask_seconds", 0)) for row in audits)
    band_seconds = sum(float(row.get("six_band_seconds", 0)) for row in audits)
    band_bundles = sum(float(row.get("six_band_seconds", 0)) > 0 for row in audits)
    logical_windows = len(audits) + 6 * band_bundles
    reasons = [str(row.get("reason_code", "")).lower() for row in audits]
    errors = {
        "HTTP_429s": sum("429" in value for value in reasons),
        "HTTP_403s": sum("403" in value for value in reasons),
        "HTTP_5xx": sum(any(code in value for code in ["500", "502", "503", "504"]) for value in reasons),
        "timeouts": sum("timeout" in value for value in reasons),
        "retries": 0,
        "transient_asset_errors": transient,
    }
    result = {
        "implementation": args.implementation,
        "thread_count": args.threads,
        "native_chunk_shape": [256, 256],
        "rioxarray_lock": False if args.implementation == "rioxarray_lock_false" else None,
        "rows": len(ids),
        "wall_seconds": wall,
        "rows_per_hour": 3600 * len(ids) / wall,
        "Fmask_windows_per_second": len(audits) / fmask_seconds if fmask_seconds else None,
        "six_band_bundles_per_second": band_bundles / band_seconds if band_seconds else None,
        "remote_bytes_transferred_approximate": max(0, network_after - network_before),
        "logical_asset_window_opens": logical_windows,
        "HTTP_range_request_count_observable": False,
        "inferred_native_block_references": logical_windows * 3.4313024557040723,
        **errors,
        "CPU_utilization_percent_one_core_equivalent": 100 * cpu_seconds / wall,
        "memory_utilization_percent_mean": float(np.mean(memory)) if memory else None,
        "memory_utilization_percent_peak": float(np.max(memory)) if memory else None,
        "RSS_bytes_mean": float(np.mean(rss)) if rss else None,
        "RSS_bytes_peak": max(rss, default=None),
        "open_file_handles_mean": float(np.mean(handles)) if handles else None,
        "open_file_handles_peak": max(handles, default=None),
        "GPU_utilization_percent_mean": float(np.mean(gpu)) if gpu else None,
        "GPU_utilization_percent_peak": float(np.max(gpu)) if gpu else None,
        "outcomes": outcomes,
        "array_hashes": hashes,
        "contains_credentials": False,
    }
    atomic_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key not in {"outcomes", "array_hashes"}}, sort_keys=True))


if __name__ == "__main__":
    main()
