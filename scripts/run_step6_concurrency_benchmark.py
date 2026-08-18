#!/usr/bin/env python3
"""Bounded read-only row-concurrency benchmark for the Step 6 raster path."""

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

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from prithvi.authenticated_hls import authenticated_raster_access, _network_received_bytes  # noqa: E402
from prithvi.encoder import PrithviEncoder  # noqa: E402
from prithvi.eo_retrieval import Observation  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from run_step6_retrieval import embed_selected, evaluate_row, load_candidates  # noqa: E402


def established_https_connections() -> int:
    sockets = set()
    try:
        for descriptor in Path("/proc/self/fd").iterdir():
            try:
                target = os.readlink(descriptor)
            except OSError:
                continue
            if target.startswith("socket:["):
                sockets.add(target[8:-1])
        count = 0
        for table in [Path("/proc/net/tcp"), Path("/proc/net/tcp6")]:
            if not table.exists():
                continue
            for line in table.read_text(encoding="utf-8").splitlines()[1:]:
                fields = line.split()
                remote_port = int(fields[2].split(":")[1], 16)
                if fields[3] == "01" and remote_port == 443 and fields[9] in sockets:
                    count += 1
        return count
    except (OSError, ValueError, IndexError):
        return 0


def resource_sampler(stop: threading.Event, gpu: list[float], connections: list[int]) -> None:
    while not stop.wait(1):
        connections.append(established_https_connections())
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if result.returncode == 0:
                gpu.extend(float(value) for value in result.stdout.split() if value.isdigit())
        except (OSError, subprocess.SubprocessError, ValueError):
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, choices=[1, 2, 4, 8], required=True)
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
    rows_found = state.execute(
        f"SELECT * FROM row_state WHERE source_row_id IN ({placeholders})", ids
    ).fetchall()
    rows_by_id = {int(row["source_row_id"]): row for row in rows_found}
    work: list[tuple[sqlite3.Row, list[Any], Observation]] = []
    for source_row_id in ids:
        row = rows_by_id[source_row_id]
        work.append((
            row,
            load_candidates(state, source_row_id),
            Observation(source_row_id, float(row["latitude"]), float(row["longitude"]), str(row["target_date"])),
        ))
    state.close()
    retrieval = dict(config["retrieval"])
    retrieval["fmask_window_cache_directory"] = str(args.cache_root / "exact_fmask")
    retrieval["six_band_window_cache_directory"] = str(args.cache_root / "exact_six_band")
    config["retrieval"]["bounded_raster_cache_directory"] = str(args.cache_root / "selected")
    access = authenticated_raster_access()
    for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
        os.environ.pop(name, None)
    stop = threading.Event()
    gpu_values: list[float] = []
    connection_values: list[int] = []
    monitor = threading.Thread(
        target=resource_sampler, args=(stop, gpu_values, connection_values), daemon=True
    )
    monitor.start()
    cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    network_before = _network_received_bytes()
    started = time.perf_counter()

    def evaluate(work_item: tuple[sqlite3.Row, list[Any], Observation]) -> tuple[int, list[Any], list[dict[str, Any]], int, Observation]:
        row, candidates, observation = work_item
        selected, audit, transient = evaluate_row(
            candidates, observation, contract, access, retrieval
        )
        return int(row["source_row_id"]), selected, audit, transient, observation

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        evaluated = list(pool.map(evaluate, work))
    encoder: PrithviEncoder | None = None
    outcomes: dict[int, dict[str, Any]] = {}
    audits: list[dict[str, Any]] = []
    transient_total = 0
    for source_row_id, selected, audit, transient, observation in evaluated:
        audits.extend(audit)
        transient_total += transient
        if transient:
            outcomes[source_row_id] = {"status": "retryable_failure", "selected_products": []}
        elif len(selected) != int(contract["num_frames"]):
            outcomes[source_row_id] = {"status": "terminal_ineligible", "selected_products": []}
        else:
            if encoder is None:
                model = dict(step3["model"]) | {"num_frames": 4, "input_shape": [1, 6, 4, 224, 224]}
                encoder = PrithviEncoder(model)
            embedding, _, _, _, _ = embed_selected(
                selected, observation, contract, step3, config, encoder
            )
            outcomes[source_row_id] = {
                "status": "embedding_complete",
                "selected_products": [item.candidate.product_id for item in selected],
                "embedding_sha256": hashlib.sha256(embedding.astype("<f4").tobytes()).hexdigest(),
            }
    wall = time.perf_counter() - started
    network_after = _network_received_bytes()
    cpu_after = resource.getrusage(resource.RUSAGE_SELF)
    stop.set()
    monitor.join(timeout=5)
    access.close()
    cpu_seconds = cpu_after.ru_utime + cpu_after.ru_stime - cpu_before.ru_utime - cpu_before.ru_stime
    fmask_seconds = sum(float(row.get("fmask_seconds", 0)) for row in audits)
    band_seconds = sum(float(row.get("six_band_seconds", 0)) for row in audits)
    band_bundles = sum(float(row.get("six_band_seconds", 0)) > 0 for row in audits)
    logical_asset_windows = len(audits) + 6 * band_bundles
    reason_codes = [str(row.get("reason_code", "")).lower() for row in audits]
    http_429 = sum("429" in value for value in reason_codes)
    http_5xx_timeout = sum(
        any(token in value for token in ["500", "502", "503", "504", "timeout"])
        for value in reason_codes
    )
    result = {
        "concurrency": args.concurrency,
        "effective_max_asset_workers": args.concurrency * int(retrieval["asset_read_workers"]),
        "rows": len(ids),
        "row_ids": ids,
        "wall_seconds": wall,
        "rows_per_hour": 3600 * len(ids) / wall,
        "logical_remote_asset_windows": logical_asset_windows,
        "logical_remote_asset_windows_per_second": logical_asset_windows / wall,
        "inferred_native_block_references": logical_asset_windows * 3.4313024557040723,
        "inferred_native_block_references_per_second": logical_asset_windows * 3.4313024557040723 / wall,
        "MB_transferred_approximate": max(0, network_after - network_before) / 1_000_000,
        "MB_per_second": max(0, network_after - network_before) / 1_000_000 / wall,
        "fmask_reads_per_second": len(audits) / fmask_seconds if fmask_seconds else None,
        "six_band_reads_per_second": 6 * band_bundles / band_seconds if band_seconds else None,
        "HTTP_429s": http_429,
        "HTTP_5xx_or_timeouts": http_5xx_timeout,
        "transient_asset_errors": transient_total,
        "retries": 0,
        "CPU_utilization_percent_one_core_equivalent": 100 * cpu_seconds / wall,
        "GPU_utilization_percent_mean": float(np.mean(gpu_values)) if gpu_values else None,
        "GPU_utilization_percent_peak": float(np.max(gpu_values)) if gpu_values else None,
        "established_HTTPS_connections_mean": float(np.mean(connection_values)) if connection_values else 0.0,
        "established_HTTPS_connections_peak": max(connection_values, default=0),
        "outcomes": outcomes,
        "contains_credentials": False,
    }
    atomic_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "outcomes"}, sort_keys=True))


if __name__ == "__main__":
    main()
