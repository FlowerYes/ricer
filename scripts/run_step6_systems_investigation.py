#!/usr/bin/env python3
"""Bounded, state-read-only Step 6 native COG and scheduler investigation."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.warp import transform as transform_coordinates


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.authenticated_hls import (  # noqa: E402
    authenticated_raster_access,
    _network_received_bytes,
)
from prithvi.grouped_cmr import atomic_json  # noqa: E402


def percentiles(values: list[int]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p90": None, "p95": None, "max": None}
    array = np.asarray(values)
    return {
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "max": int(array.max()),
    }


def frequency_buckets(counter: Counter[Any]) -> dict[str, int]:
    values = list(counter.values())
    return {
        "1": sum(value == 1 for value in values),
        "2": sum(value == 2 for value in values),
        "3-5": sum(3 <= value <= 5 for value in values),
        "6-10": sum(6 <= value <= 10 for value in values),
        ">10": sum(value > 10 for value in values),
    }


def reuse_distances(sequence: Iterable[Any]) -> dict[str, Any]:
    last: dict[Any, int] = {}
    gaps: list[int] = []
    for position, key in enumerate(sequence):
        if key in last:
            gaps.append(position - last[key])
        last[key] = position
    return {"reuse_events": len(gaps), **percentiles(gaps)}


def spaced_count(dates: list[str], minimum_days: int) -> int:
    selected: list[pd.Timestamp] = []
    for value in sorted({pd.Timestamp(item) for item in dates}, reverse=True):
        if all(abs((value - prior).days) >= minimum_days for prior in selected):
            selected.append(value)
    return len(selected)


def tile(product_id: str) -> str:
    match = re.search(r"\.T([0-9A-Z]{5})\.", product_id)
    if not match:
        raise ValueError(f"No HLS tile in {product_id}")
    return match.group(1)


def window_blocks(meta: dict[str, Any], latitude: float, longitude: float) -> list[tuple[int, int]]:
    transform = rasterio.Affine(*meta["transform"])
    crs = rasterio.crs.CRS.from_string(meta["crs"])
    xs, ys = transform_coordinates("EPSG:4326", crs, [longitude], [latitude])
    row, col = rasterio.transform.rowcol(transform, xs[0], ys[0])
    half = 112
    row_start = max(0, int(row) - half)
    col_start = max(0, int(col) - half)
    row_stop = min(int(meta["height"]), int(row) + half)
    col_stop = min(int(meta["width"]), int(col) + half)
    if row_start >= row_stop or col_start >= col_stop:
        return []
    block_height = int(meta["block_height"])
    block_width = int(meta["block_width"])
    return [
        (block_row, block_col)
        for block_row in range(row_start // block_height, (row_stop - 1) // block_height + 1)
        for block_col in range(col_start // block_width, (col_stop - 1) // block_width + 1)
    ]


def inspect_asset(source: Any) -> dict[str, Any]:
    block_height, block_width = source.block_shapes[0]
    block_rows = math.ceil(source.height / block_height)
    block_cols = math.ceil(source.width / block_width)
    sample_positions = sorted({
        (0, 0),
        (block_rows // 2, block_cols // 2),
        (block_rows - 1, block_cols - 1),
    })
    compressed_sizes = []
    for block_row, block_col in sample_positions:
        try:
            compressed_sizes.append(int(source.block_size(1, block_row, block_col)))
        except (AttributeError, rasterio.errors.RasterioError):
            pass
    dtype = np.dtype(source.dtypes[0])
    return {
        "width": int(source.width),
        "height": int(source.height),
        "dtype": str(dtype),
        "block_width": int(block_width),
        "block_height": int(block_height),
        "block_rows": block_rows,
        "block_cols": block_cols,
        "compression": None if source.compression is None else str(source.compression.value),
        "interleave": source.profile.get("interleave"),
        "overviews": source.overviews(1),
        "uncompressed_full_block_bytes": int(block_width * block_height * dtype.itemsize),
        "sample_compressed_block_bytes": compressed_sizes,
        "transform": list(tuple(source.transform)[:6]),
        "crs": source.crs.to_string(),
    }


def choose_subset(state: sqlite3.Connection, per_group_era: int = 10) -> pd.DataFrame:
    return pd.read_sql_query(
        """WITH ranked AS (
             SELECT source_row_id,split,target_date,latitude,longitude,spatial_group,sensor_era,
                    row_number() OVER (
                      PARTITION BY sensor_era,spatial_group
                      ORDER BY target_date,source_row_id
                    ) AS rank_in_group
             FROM row_state WHERE split='train'
             AND status IN ('pending_fmask','retryable_failure')
           ) SELECT * FROM ranked WHERE rank_in_group<=?
           ORDER BY sensor_era,spatial_group,target_date,source_row_id""",
        state,
        params=(per_group_era,),
    )


def metadata_impossibility(state: sqlite3.Connection, minimum_days: int) -> dict[str, int | float]:
    cursor = state.execute(
        """SELECT r.source_row_id,c.product_id,p.collection,p.acquisition_time
           FROM row_state r JOIN row_candidates c USING(source_row_id)
           JOIN products p USING(product_id)
           WHERE r.status IN ('pending_fmask','retryable_failure')
           ORDER BY r.source_row_id,c.candidate_order"""
    )
    current = None
    dates: dict[str, list[str]] = defaultdict(list)
    rows = impossible = associations = impossible_associations = 0

    def finish() -> None:
        nonlocal rows, impossible, impossible_associations, dates
        if current is None:
            return
        rows += 1
        possible = any(spaced_count(values, minimum_days) >= 4 for values in dates.values())
        count = sum(len(values) for values in dates.values())
        if not possible:
            impossible += 1
            impossible_associations += count
        dates = defaultdict(list)

    for source_row_id, _, collection, acquisition_time in cursor:
        if current is not None and int(source_row_id) != current:
            finish()
        current = int(source_row_id)
        dates[str(collection)].append(str(acquisition_time))
        associations += 1
    finish()
    return {
        "rows_scanned": rows,
        "candidate_associations": associations,
        "metadata_provably_impossible_rows": impossible,
        "avoidable_fmask_associations_upper_bound": impossible_associations,
        "row_fraction": impossible / rows if rows else 0.0,
        "association_fraction_upper_bound": impossible_associations / associations if associations else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--credential-fifo", type=Path, required=True)
    args = parser.parse_args()
    with args.credential_fifo.open("r", encoding="utf-8") as stream:
        username = stream.readline().rstrip("\n")
        password = stream.readline().rstrip("\n")
    args.credential_fifo.unlink(missing_ok=True)
    try:
        args.credential_fifo.parent.rmdir()
    except OSError:
        pass
    if not username or not password:
        raise RuntimeError("Earthdata credentials were not supplied")
    os.environ["EARTHDATA_USERNAME"] = username
    os.environ["EARTHDATA_PASSWORD"] = password
    config: dict[str, Any] = yaml.safe_load(
        (ROOT / "configs/step6_matched_benchmark.yaml").read_text(encoding="utf-8")
    )
    contract = yaml.safe_load((ROOT / config["eo_contract"]).read_text(encoding="utf-8"))
    state = sqlite3.connect(f"file:{ROOT / config['state']['database']}?mode=ro", uri=True)
    state.row_factory = sqlite3.Row
    subset = choose_subset(state)
    subset_path = ROOT / "artifacts/step6/systems_reuse_subset.csv"
    subset.to_csv(subset_path, index=False)
    ids = subset.source_row_id.astype(int).tolist()
    placeholders = ",".join("?" for _ in ids)
    associations = state.execute(
        f"""SELECT r.source_row_id,r.latitude,r.longitude,r.sensor_era,c.candidate_order,
                   p.product_id,p.collection,p.acquisition_time,p.assets_json
            FROM row_state r JOIN row_candidates c USING(source_row_id)
            JOIN products p USING(product_id)
            WHERE r.source_row_id IN ({placeholders})
            ORDER BY CASE r.sensor_era
              WHEN 'l30_dominant' THEN 0 WHEN 'transition' THEN 1 ELSE 2 END,
              r.spatial_group,r.target_date,r.source_row_id,c.candidate_order""",
        ids,
    ).fetchall()
    pair_product: dict[tuple[str, str], sqlite3.Row] = {}
    for row in associations:
        pair_product.setdefault((str(row["collection"]), tile(str(row["product_id"]))), row)
    representative: dict[str, sqlite3.Row] = {}
    for row in associations:
        representative.setdefault(str(row["collection"]), row)

    access = authenticated_raster_access()
    for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
        os.environ.pop(name, None)
    username = password = ""
    grid_meta: dict[tuple[str, str], dict[str, Any]] = {}
    representative_assets: dict[str, dict[str, Any]] = {}
    header_network_bytes = 0
    header_seconds = 0.0
    with rasterio.Env(**access.gdal_options):
        for pair, row in sorted(pair_product.items()):
            href = json.loads(row["assets_json"])["Fmask"]
            before = _network_received_bytes()
            started = time.perf_counter()
            with rasterio.open(href) as source:
                meta = inspect_asset(source)
            header_seconds += time.perf_counter() - started
            header_network_bytes += max(0, _network_received_bytes() - before)
            grid_meta[pair] = meta
        for collection, row in sorted(representative.items()):
            assets = json.loads(row["assets_json"])
            representative_assets[collection] = {}
            for asset, href in sorted(assets.items()):
                before = _network_received_bytes()
                started = time.perf_counter()
                with rasterio.open(href) as source:
                    meta = inspect_asset(source)
                meta["header_open_seconds"] = time.perf_counter() - started
                meta["header_network_bytes_approximate"] = max(
                    0, _network_received_bytes() - before
                )
                representative_assets[collection][asset] = meta
    access.close()

    counters: dict[tuple[str, str], Counter[tuple[Any, ...]]] = defaultdict(Counter)
    logical: Counter[tuple[str, str]] = Counter()
    product_sequence: list[str] = []
    product_asset_sequence: list[tuple[str, str]] = []
    block_sequence: list[tuple[str, str, int, int]] = []
    consumers: dict[tuple[str, str, int, int], set[int]] = defaultdict(set)
    for row in associations:
        collection = str(row["collection"])
        product = str(row["product_id"])
        era = str(row["sensor_era"])
        blocks = window_blocks(
            grid_meta[(collection, tile(product))], float(row["latitude"]), float(row["longitude"])
        )
        product_sequence.append(product)
        for asset_group, assets in [("Fmask", ["Fmask"]), ("spectral", list(json.loads(row["assets_json"]).keys() - {"Fmask"}))]:
            logical[(era, asset_group)] += len(assets)
            for asset in sorted(assets):
                product_asset_sequence.append((product, asset))
                for block_row, block_col in blocks:
                    key = (product, asset, block_row, block_col)
                    counters[(era, asset_group)][key] += 1
                    block_sequence.append(key)
                    consumers[key].add(int(row["source_row_id"]))

    reuse: dict[str, Any] = {}
    for era in ["l30_dominant", "transition", "s30_available"]:
        reuse[era] = {}
        for group in ["Fmask", "spectral"]:
            counter = counters[(era, group)]
            refs = sum(counter.values())
            unique = len(counter)
            dtype_bytes = 1 if group == "Fmask" else 2
            block_width = int(next(iter(grid_meta.values()))["block_width"])
            block_height = int(next(iter(grid_meta.values()))["block_height"])
            block_bytes = block_width * block_height * dtype_bytes
            reuse[era][group] = {
                "logical_asset_window_requests": int(logical[(era, group)]),
                "native_block_references": refs,
                "unique_product_asset_blocks": unique,
                "native_block_reuse_factor": refs / unique if unique else 0.0,
                "reference_frequency_buckets": frequency_buckets(counter),
                "independent_uncompressed_block_bytes": refs * block_bytes,
                "fetch_once_uncompressed_block_bytes": unique * block_bytes,
                "theoretical_byte_reduction_fraction": 1 - unique / refs if refs else 0.0,
                "theoretical_request_reduction_fraction": 1 - unique / refs if refs else 0.0,
            }

    plan_rows = [
        {
            "product_id": key[0],
            "asset": key[1],
            "block_row": key[2],
            "block_col": key[3],
            "consumer_count": len(values),
            "source_row_ids": json.dumps(sorted(values), separators=(",", ":")),
        }
        for key, values in sorted(consumers.items())
    ]
    plan_path = ROOT / "artifacts/step6/product_block_dry_run.parquet"
    pd.DataFrame(plan_rows).to_parquet(plan_path, index=False)
    product_working: Counter[str] = Counter()
    for key in consumers:
        meta = grid_meta[(
            "HLSS30_2.0" if key[0].startswith("HLS.S30") else "HLSL30_2.0",
            tile(key[0]),
        )]
        product_working[key[0]] += int(meta["block_width"]) * int(meta["block_height"]) * (
            1 if key[1] == "Fmask" else 2
        )
    short_circuit = metadata_impossibility(
        state, int(contract["minimum_frame_separation_days"])
    )
    state.close()
    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "population_state_mutated": False,
        "subset": {
            "rows": len(subset),
            "candidate_associations": len(associations),
            "sensor_era_rows": subset.sensor_era.value_counts().sort_index().to_dict(),
            "collection_tile_pairs": len(grid_meta),
            "path": str(subset_path),
        },
        "native_cog": {
            "representative_assets": representative_assets,
            "grid_samples": len(grid_meta),
            "header_open_total_seconds": header_seconds,
            "header_network_bytes_approximate": header_network_bytes,
        },
        "theoretical_block_reuse": reuse,
        "reuse_distance_current_order": {
            "product_association_distance": reuse_distances(product_sequence),
            "product_asset_distance": reuse_distances(product_asset_sequence),
            "native_block_reference_distance": reuse_distances(block_sequence),
        },
        "dry_run_scheduler": {
            "plan_path": str(plan_path),
            "logical_row_product_requests": len(associations),
            "unique_remote_block_reads": len(consumers),
            "total_native_block_references": sum(len(value) for value in counters.values() for _ in [0]),
            "maximum_one_product_uncompressed_working_set_bytes": max(product_working.values(), default=0),
            "bounded_cache_bytes": int(config["retrieval"]["bounded_cache_max_bytes"]),
            "one_product_at_a_time_fits": max(product_working.values(), default=0) <= int(config["retrieval"]["bounded_cache_max_bytes"]),
            "deterministic_sort": ["product_id", "asset", "block_row", "block_col"],
        },
        "short_circuit": short_circuit,
        "contains_credentials": False,
    }
    output["dry_run_scheduler"]["total_native_block_references"] = sum(
        item["native_block_references"]
        for era in reuse.values() for item in era.values()
    )
    path = ROOT / "artifacts/step6/systems_investigation.json"
    atomic_json(path, output)
    print(json.dumps({
        "subset": output["subset"],
        "reuse": reuse,
        "reuse_distance": output["reuse_distance_current_order"],
        "scheduler": output["dry_run_scheduler"],
        "short_circuit": short_circuit,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
