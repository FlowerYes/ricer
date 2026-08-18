#!/usr/bin/env python3
"""Bounded, read-only A/B benchmark for Step 6 cache locality."""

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
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from prithvi.authenticated_hls import authenticated_raster_access  # noqa: E402
from prithvi.encoder import PrithviEncoder  # noqa: E402
from prithvi.eo_retrieval import Observation  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from run_step6_retrieval import embed_selected, evaluate_row, load_candidates  # noqa: E402


def gpu_sampler(stop: threading.Event, values: list[float]) -> None:
    while not stop.wait(1):
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if result.returncode == 0:
                values.extend(float(value) for value in result.stdout.split() if value.strip().isdigit())
        except (OSError, subprocess.SubprocessError, ValueError):
            return


def locality_order(rows: list[sqlite3.Row], state: sqlite3.Connection) -> list[sqlite3.Row]:
    products = {
        int(row["source_row_id"]): {
            str(value[0]) for value in state.execute(
                "SELECT product_id FROM row_candidates WHERE source_row_id=?",
                (int(row["source_row_id"]),),
            )
        }
        for row in rows
    }
    remaining = list(rows)
    ordered = [remaining.pop(0)]
    while remaining:
        previous = ordered[-1]
        previous_products = products[int(previous["source_row_id"])]
        remaining.sort(key=lambda row: (
            -len(previous_products & products[int(row["source_row_id"])]),
            (float(row["latitude"]) - float(previous["latitude"])) ** 2
            + (float(row["longitude"]) - float(previous["longitude"])) ** 2,
            str(row["target_date"]),
            int(row["source_row_id"]),
        ))
        ordered.append(remaining.pop(0))
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["current", "ordered", "corrected"], required=True)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(
        (ROOT / "configs/step6_matched_benchmark.yaml").read_text(encoding="utf-8")
    )
    contract = yaml.safe_load((ROOT / config["eo_contract"]).read_text(encoding="utf-8"))
    step3 = yaml.safe_load((ROOT / config["step3_config"]).read_text(encoding="utf-8"))
    state = sqlite3.connect(f"file:{ROOT / config['state']['database']}?mode=ro", uri=True)
    state.row_factory = sqlite3.Row
    subset = pd.read_csv(args.subset)
    ids = [int(value) for value in subset.source_row_id]
    placeholders = ",".join("?" for _ in ids)
    found = state.execute(
        f"SELECT * FROM row_state WHERE source_row_id IN ({placeholders})", ids
    ).fetchall()
    by_id = {int(row["source_row_id"]): row for row in found}
    rows = [by_id[value] for value in ids]
    if args.mode in {"ordered", "corrected"}:
        rows = locality_order(rows, state)
    retrieval = dict(config["retrieval"])
    retrieval["fmask_window_cache_directory"] = str(args.cache_root / "exact_fmask")
    retrieval["six_band_window_cache_directory"] = str(args.cache_root / "exact_six_band")
    config["retrieval"]["bounded_raster_cache_directory"] = str(args.cache_root / "selected")
    if args.mode == "corrected":
        retrieval["persistent_cog_block_cache_directory"] = str(args.cache_root / "cog_blocks")
    access = authenticated_raster_access()
    for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
        os.environ.pop(name, None)
    stop = threading.Event()
    gpu_values: list[float] = []
    monitor = threading.Thread(target=gpu_sampler, args=(stop, gpu_values), daemon=True)
    monitor.start()
    cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.perf_counter()
    encoder: PrithviEncoder | None = None
    audits: list[dict[str, Any]] = []
    outcomes: dict[int, dict[str, Any]] = {}
    errors = {"HTTP_429s": 0, "HTTP_5xx_or_timeouts": 0, "retries": 0}
    try:
        for row in rows:
            source_row_id = int(row["source_row_id"])
            observation = Observation(
                source_row_id, float(row["latitude"]), float(row["longitude"]), str(row["target_date"])
            )
            candidates = load_candidates(state, source_row_id)
            selected, audit, transient = evaluate_row(candidates, observation, contract, access, retrieval)
            audits.extend(audit)
            if transient:
                errors["HTTP_5xx_or_timeouts"] += transient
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
    finally:
        access.close()
        stop.set()
        monitor.join(timeout=5)
        state.close()
    wall = time.perf_counter() - started
    cpu_after = resource.getrusage(resource.RUSAGE_SELF)
    cpu_seconds = (
        cpu_after.ru_utime + cpu_after.ru_stime - cpu_before.ru_utime - cpu_before.ru_stime
    )
    fmask_seconds = sum(float(row.get("fmask_seconds", 0)) for row in audits)
    band_seconds = sum(float(row.get("six_band_seconds", 0)) for row in audits)
    exact_hits = sum(int(row.get("fmask_cache_hit", 0)) + int(row.get("six_band_cache_hit", 0)) for row in audits)
    exact_lookups = len(audits) + sum(
        int(float(row.get("six_band_seconds", 0)) > 0 or row.get("six_band_cache_hit", 0)) for row in audits
    )
    block_hits = sum(int(row.get("block_cache_hits", 0)) for row in audits)
    block_misses = sum(int(row.get("block_cache_misses", 0)) for row in audits)
    if args.mode == "corrected":
        cache_hits, cache_lookups = block_hits, block_hits + block_misses
        unique_remote_reads = block_misses
    else:
        cache_hits, cache_lookups = exact_hits, exact_lookups
        unique_remote_reads = sum(
            1 + 6 * int(float(row.get("six_band_seconds", 0)) > 0) for row in audits
        )
    result = {
        "mode": args.mode,
        "subset_rows": ids,
        "execution_order": [int(row["source_row_id"]) for row in rows],
        "rows": len(rows),
        "wall_seconds": wall,
        "rows_per_hour": 3600 * len(rows) / wall,
        "cache_hits": cache_hits,
        "cache_lookups": cache_lookups,
        "cache_hit_rate": cache_hits / cache_lookups if cache_lookups else 0.0,
        "exact_chip_cache_hit_rate": exact_hits / exact_lookups if exact_lookups else 0.0,
        "cog_block_hits": block_hits,
        "cog_block_misses": block_misses,
        "unique_remote_reads": unique_remote_reads,
        "MB_transferred_approximate": sum(int(row.get("bytes_read", 0)) for row in audits) / 1_000_000,
        "fmask_reads_per_second": len(audits) / fmask_seconds if fmask_seconds else None,
        "six_band_reads_per_second": 6 * sum(float(row.get("six_band_seconds", 0)) > 0 for row in audits) / band_seconds if band_seconds else None,
        "CPU_utilization_percent_one_core_equivalent": 100 * cpu_seconds / wall,
        "GPU_utilization_percent_mean": float(np.mean(gpu_values)) if gpu_values else None,
        "GPU_utilization_percent_peak": float(np.max(gpu_values)) if gpu_values else None,
        **errors,
        "outcomes": outcomes,
        "contains_credentials": False,
    }
    atomic_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "outcomes"}, sort_keys=True))


if __name__ == "__main__":
    main()
