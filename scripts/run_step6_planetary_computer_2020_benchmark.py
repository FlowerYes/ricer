#!/usr/bin/env python3
"""Bounded, read-only NASA versus Planetary Computer HLS2 benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import planetary_computer
import rasterio
import requests
import yaml
from rasterio.windows import Window
from rasterio.warp import transform as transform_coordinates


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.authenticated_hls import (  # noqa: E402
    authenticated_raster_access,
    fmask_statistics,
    frame_is_acceptable,
)
from prithvi.grouped_cmr import atomic_json  # noqa: E402


STAC_ROOT = "https://planetarycomputer.microsoft.com/api/stac/v1"
MANIFEST = ROOT / "artifacts/step6/planetary_computer_2020_manifest.csv"
MAPPING = ROOT / "artifacts/step6/planetary_computer_2020_mapping.json"
EQUIVALENCE = ROOT / "artifacts/step6/planetary_computer_2020_equivalence.json"
SUMMARY = ROOT / "artifacts/step6/planetary_computer_2020_benchmark.json"
REPORT = ROOT / "reports/step6_planetary_computer_benchmark.md"
NASA_RESULT = ROOT / "artifacts/step6/planetary_computer_2020_nasa_1.json"

BANDS = {
    "HLSS30_2.0": ["B02", "B03", "B04", "B8A", "B11", "B12", "Fmask"],
    "HLSL30_2.0": ["B02", "B03", "B04", "B05", "B06", "B07", "Fmask"],
}
PC_COLLECTION = {"HLSS30_2.0": "hls2-s30", "HLSL30_2.0": "hls2-l30"}


def load_config() -> tuple[dict[str, Any], dict[str, Any]]:
    config = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text())
    contract = yaml.safe_load((ROOT / config["eo_contract"]).read_text())
    return config, contract


def state_connection(config: dict[str, Any]) -> sqlite3.Connection:
    database = ROOT / config["state"]["database"]
    state = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    state.row_factory = sqlite3.Row
    return state


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def tile_from_product(product_id: str) -> str:
    match = re.search(r"\.T([0-9A-Z]{5})\.", product_id)
    if not match:
        raise ValueError(f"No MGRS tile in {product_id}")
    return match.group(1)


def exact_item(product_id: str, collection: str) -> tuple[dict[str, Any] | None, int]:
    url = f"{STAC_ROOT}/collections/{PC_COLLECTION[collection]}/items/{product_id}"
    response = requests.get(url, timeout=60)
    if not response.ok:
        return None, int(response.status_code)
    return response.json(), int(response.status_code)


def identity_valid(row: dict[str, Any], item: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    properties = item.get("properties", {})
    nasa_time = parse_time(row["acquisition_time"])
    pc_time = parse_time(str(properties["datetime"]))
    delta = abs((nasa_time - pc_time).total_seconds())
    point_in_bbox = True
    bbox = item.get("bbox")
    if bbox and len(bbox) >= 4:
        point_in_bbox = (
            float(bbox[0]) <= float(row["longitude"]) <= float(bbox[2])
            and float(bbox[1]) <= float(row["latitude"]) <= float(bbox[3])
        )
    checks = {
        "exact_item_id": item.get("id") == row["product_id"],
        "collection_family": item.get("collection") == PC_COLLECTION[row["collection"]],
        "product_version": row["product_id"].endswith(".v2.0") and str(item.get("id", "")).endswith(".v2.0"),
        "acquisition_timestamp_within_one_second": delta <= 1.0,
        "mgrs_tile": tile_from_product(str(item.get("id", ""))) == row["tile"],
        "footprint_contains_requested_center": point_in_bbox,
        "geometry_present": item.get("geometry") is not None,
        "required_assets": all(key in item.get("assets", {}) for key in BANDS[row["collection"]]),
    }
    checks["timestamp_difference_seconds"] = delta
    return all(value for key, value in checks.items() if key != "timestamp_difference_seconds"), checks


def select_manifest() -> None:
    config, _ = load_config()
    state = state_connection(config)
    try:
        completed = state.execute(
            """SELECT rs.source_row_id,rs.target_date,rs.latitude,rs.longitude,
                      rs.spatial_group,sf.product_id,sf.collection,sf.acquisition_time,
                      p.assets_json
               FROM row_state rs
               JOIN selected_frames sf USING(source_row_id)
               JOIN products p USING(product_id)
               WHERE rs.split='train' AND rs.year>=2020
                 AND rs.status='embedding_complete' AND sf.frame_index=0
               ORDER BY rs.spatial_group,rs.target_date,rs.source_row_id"""
        ).fetchall()
        chosen = [dict(row) | {"selection_source": "validated_selected_frame"} for row in completed]
        used_rows = {int(row["source_row_id"]) for row in chosen}
        used_groups = {str(row["spatial_group"]) for row in chosen}
        groups = [
            str(row[0])
            for row in state.execute(
                """SELECT DISTINCT spatial_group FROM row_state
                   WHERE split='train' AND year>=2020 AND status='pending_fmask'
                     AND target_date>='2020-04-01' AND candidate_count>0
                   ORDER BY spatial_group"""
            )
            if str(row[0]) not in used_groups
        ]
        for index, group in enumerate(groups):
            if len(chosen) >= 12:
                break
            row = state.execute(
                """SELECT source_row_id,target_date,latitude,longitude,spatial_group
                   FROM row_state WHERE split='train' AND year>=2020
                     AND status='pending_fmask' AND target_date>='2020-04-01'
                     AND candidate_count>0 AND spatial_group=?
                   ORDER BY target_date,source_row_id LIMIT 1""",
                (group,),
            ).fetchone()
            if row is None or int(row["source_row_id"]) in used_rows:
                continue
            desired = "HLSL30_2.0" if index % 2 == 0 else "HLSS30_2.0"
            product = state.execute(
                """SELECT p.product_id,p.collection,p.acquisition_time,p.assets_json
                   FROM row_candidates rc JOIN products p USING(product_id)
                   WHERE rc.source_row_id=? AND p.collection=?
                     AND p.acquisition_time>='2020-01-01T00:00:00'
                   ORDER BY rc.candidate_order LIMIT 1""",
                (int(row["source_row_id"]), desired),
            ).fetchone()
            if product is None:
                continue
            chosen.append(dict(row) | dict(product) | {"selection_source": "deterministic_unresolved"})
            used_rows.add(int(row["source_row_id"]))
            used_groups.add(group)
        if len(chosen) != 12 or len({int(row["source_row_id"]) for row in chosen}) != 12:
            raise RuntimeError("Could not construct the fixed 12-row unique TRAIN subset")

        mapping: list[dict[str, Any]] = []
        matched: list[dict[str, Any]] = []
        for row in chosen:
            row["tile"] = tile_from_product(row["product_id"])
            item, status = exact_item(row["product_id"], row["collection"])
            valid = False
            checks: dict[str, Any] = {}
            if item is not None:
                valid, checks = identity_valid(row, item)
            mapping.append(
                {
                    "source_row_id": int(row["source_row_id"]),
                    "nasa_product_id": row["product_id"],
                    "planetary_computer_item_id": item.get("id") if item else None,
                    "collection": row["collection"],
                    "planetary_computer_collection": PC_COLLECTION[row["collection"]],
                    "http_status": status,
                    "identity_valid": valid,
                    "checks": checks,
                }
            )
            if valid:
                matched.append(row)
        if len(matched) < 12:
            raise RuntimeError(f"Only {len(matched)} of 12 exact products resolved")

        manifest_rows: list[dict[str, Any]] = []
        for row in matched:
            for order, asset in enumerate(BANDS[row["collection"]]):
                manifest_rows.append(
                    {
                        "source_row_id": int(row["source_row_id"]),
                        "split": "train",
                        "target_date": row["target_date"],
                        "latitude": float(row["latitude"]),
                        "longitude": float(row["longitude"]),
                        "spatial_group": row["spatial_group"],
                        "nasa_product_id": row["product_id"],
                        "collection": row["collection"],
                        "acquisition_time": row["acquisition_time"],
                        "tile": row["tile"],
                        "window_height": 224,
                        "window_width": 224,
                        "asset_order": order,
                        "asset": asset,
                        "selection_source": row["selection_source"],
                    }
                )
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(manifest_rows).to_csv(MANIFEST, index=False)
        atomic_json(
            MAPPING,
            {
                "stac_root": STAC_ROOT,
                "rows_considered": len(chosen),
                "exact_products_matched": len(matched),
                "mapping": mapping,
                "band_crosswalk": {
                    "frozen_semantic_order": ["blue", "green", "red", "narrow_nir", "swir1", "swir2", "Fmask"],
                    "HLSS30_2.0": BANDS["HLSS30_2.0"],
                    "HLSL30_2.0": BANDS["HLSL30_2.0"],
                    "narrow_nir_rule": {"HLSS30_2.0": "B8A", "HLSL30_2.0": "B05"},
                },
                "contains_signed_urls": False,
                "contains_credentials": False,
            },
        )
        print(json.dumps({"manifest_rows": len(matched), "assets": len(manifest_rows)}))
    finally:
        state.close()


def bundle_rows() -> list[dict[str, Any]]:
    manifest = pd.read_csv(MANIFEST)
    rows: list[dict[str, Any]] = []
    for _, group in manifest.groupby("source_row_id", sort=False):
        first = group.iloc[0]
        rows.append(
            {
                "source_row_id": int(first.source_row_id),
                "target_date": str(first.target_date),
                "latitude": float(first.latitude),
                "longitude": float(first.longitude),
                "spatial_group": str(first.spatial_group),
                "product_id": str(first.nasa_product_id),
                "collection": str(first.collection),
                "acquisition_time": str(first.acquisition_time),
                "tile": str(first.tile),
                "assets": group.sort_values("asset_order").asset.astype(str).tolist(),
            }
        )
    return rows


def nasa_asset_map(state: sqlite3.Connection, row: dict[str, Any]) -> dict[str, str]:
    value = state.execute("SELECT assets_json FROM products WHERE product_id=?", (row["product_id"],)).fetchone()
    if value is None:
        raise KeyError(row["product_id"])
    assets = json.loads(value[0])
    return {key: str(assets[key]) for key in row["assets"]}


def pc_asset_map(row: dict[str, Any]) -> dict[str, str]:
    item, status = exact_item(row["product_id"], row["collection"])
    if item is None or status != 200:
        raise RuntimeError(f"Exact Planetary Computer item unavailable: HTTP {status}")
    signed = planetary_computer.sign(item)
    return {key: str(signed["assets"][key]["href"]) for key in row["assets"]}


def network_bytes() -> int:
    total = 0
    try:
        for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
            total += int(line.split(":", 1)[1].split()[0])
    except (OSError, ValueError, IndexError):
        pass
    return total


def classify_error(exc: BaseException) -> dict[str, Any]:
    text = str(exc).lower()
    code = next((value for value in ["429", "403", "500", "502", "503", "504"] if value in text), None)
    return {
        "error_class": type(exc).__name__,
        "http_code": int(code) if code else None,
        "timeout": "timeout" in text or "timed out" in text,
    }


def center_window(src: Any, longitude: float, latitude: float) -> Window:
    xs, ys = transform_coordinates("EPSG:4326", src.crs, [longitude], [latitude])
    row, col = src.index(xs[0], ys[0])
    return Window(int(col) - 112, int(row) - 112, 224, 224)


def read_asset(href: str, row: dict[str, Any], asset: str) -> dict[str, Any]:
    fill = 255 if asset == "Fmask" else -9999
    started = time.perf_counter()
    with rasterio.open(href) as src:
        opened = time.perf_counter()
        window = center_window(src, row["longitude"], row["latitude"])
        array = src.read(1, window=window, boundless=True, fill_value=fill)
        finished = time.perf_counter()
        transform = src.window_transform(window)
        result = {
            "asset": asset,
            "array": array,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "nodata": None if src.nodata is None else float(src.nodata),
            "crs": src.crs.to_string(),
            "transform": [round(float(value), 10) for value in tuple(transform)[:6]],
            "checksum": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
            "open_seconds": opened - started,
            "window_seconds": finished - opened,
            "total_seconds": finished - started,
        }
    return result


def read_bundle(row: dict[str, Any], assets: dict[str, str]) -> dict[str, Any]:
    results = [read_asset(assets[asset], row, asset) for asset in row["assets"]]
    return {"source_row_id": row["source_row_id"], "product_id": row["product_id"], "reads": results}


def env_options(backend: str, access: Any | None) -> dict[str, Any]:
    if backend == "nasa":
        assert access is not None
        return dict(access.gdal_options)
    return {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "GDAL_HTTP_MULTIRANGE": "YES",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "CPL_VSIL_CURL_CACHE_SIZE": 256 * 1024 * 1024,
    }


def run_equivalence() -> None:
    config, contract = load_config()
    state = state_connection(config)
    access = authenticated_raster_access()
    failures: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    try:
        for row in bundle_rows():
            nasa_assets = nasa_asset_map(state, row)
            pc_assets = pc_asset_map(row)
            with rasterio.Env(**env_options("nasa", access)):
                nasa = read_bundle(row, nasa_assets)
            with rasterio.Env(**env_options("pc", None)):
                pc = read_bundle(row, pc_assets)
            per_asset = []
            for nasa_read, pc_read in zip(nasa["reads"], pc["reads"], strict=True):
                left = nasa_read.pop("array")
                right = pc_read.pop("array")
                exact = np.array_equal(left, right)
                max_abs = float(np.max(np.abs(left.astype(np.int64) - right.astype(np.int64))))
                metadata_equal = all(
                    nasa_read[key] == pc_read[key]
                    for key in ["asset", "shape", "dtype", "nodata", "crs", "transform", "checksum"]
                )
                qa_equal = None
                qa_nasa = None
                qa_pc = None
                if nasa_read["asset"] == "Fmask":
                    stats_left, _ = fmask_statistics(left, fill_value=int(contract["qa_policy"]["fill_value"]))
                    stats_right, _ = fmask_statistics(right, fill_value=int(contract["qa_policy"]["fill_value"]))
                    qa_nasa = frame_is_acceptable(stats_left, contract)
                    qa_pc = frame_is_acceptable(stats_right, contract)
                    qa_equal = qa_nasa == qa_pc
                valid = exact and metadata_equal and (qa_equal is not False)
                record = {
                    "source_row_id": row["source_row_id"],
                    "product_id": row["product_id"],
                    "asset": nasa_read["asset"],
                    "exact_pixel_equality": exact,
                    "metadata_equality": metadata_equal,
                    "max_absolute_difference": max_abs,
                    "nasa_checksum": nasa_read["checksum"],
                    "planetary_computer_checksum": pc_read["checksum"],
                    "fmask_qa_equality": qa_equal,
                    "fmask_nasa_decision": qa_nasa,
                    "fmask_planetary_computer_decision": qa_pc,
                    "valid": valid,
                }
                per_asset.append(record)
                if not valid:
                    failures.append(record)
            comparisons.extend(per_asset)
        atomic_json(
            EQUIVALENCE,
            {
                "status": "PASS" if not failures else "FAIL",
                "products": len(bundle_rows()),
                "windows": len(comparisons),
                "failures": failures,
                "comparisons": comparisons,
                "contains_signed_urls": False,
                "contains_credentials": False,
            },
        )
        print(json.dumps({"equivalence": "PASS" if not failures else "FAIL", "windows": len(comparisons)}))
        if failures:
            raise SystemExit(2)
    finally:
        access.close()
        state.close()


def run_benchmark(backend: str, workers: int, output: Path) -> None:
    config, _ = load_config()
    state = state_connection(config)
    access = authenticated_raster_access() if backend == "nasa" else None
    rows = bundle_rows()
    prepared: list[tuple[dict[str, Any], dict[str, str]]] = []
    try:
        for row in rows:
            assets = nasa_asset_map(state, row) if backend == "nasa" else pc_asset_map(row)
            prepared.append((row, assets))
        cpu_before = resource.getrusage(resource.RUSAGE_SELF)
        bytes_before = network_bytes()
        started = time.perf_counter()
        results: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []

        def task(entry: tuple[dict[str, Any], dict[str, str]]) -> dict[str, Any] | None:
            row, assets = entry
            try:
                return read_bundle(row, assets)
            except BaseException as exc:  # error output is deliberately sanitized
                errors.append({"source_row_id": row["source_row_id"], "product_id": row["product_id"]} | classify_error(exc))
                return None

        with rasterio.Env(**env_options(backend, access)):
            if workers == 1:
                results = [value for entry in prepared if (value := task(entry)) is not None]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    results = [value for value in pool.map(task, prepared) if value is not None]
        wall = time.perf_counter() - started
        transferred = max(0, network_bytes() - bytes_before)
        cpu_after = resource.getrusage(resource.RUSAGE_SELF)
        cpu_seconds = cpu_after.ru_utime + cpu_after.ru_stime - cpu_before.ru_utime - cpu_before.ru_stime
        reads = [read for bundle in results for read in bundle["reads"]]
        fmask = [read for read in reads if read["asset"] == "Fmask"]
        spectral_by_row = [
            sum(read["total_seconds"] for read in bundle["reads"] if read["asset"] != "Fmask")
            for bundle in results
        ]
        status_counts: dict[str, int] = {}
        for error in errors:
            key = str(error["http_code"]) if error["http_code"] is not None else error["error_class"]
            status_counts[key] = status_counts.get(key, 0) + 1
        payload = {
            "backend": backend,
            "workers": workers,
            "cache_state": "cold_process_local",
            "rows_requested": len(rows),
            "rows_complete": len(results),
            "fmask_windows": len(fmask),
            "spectral_windows": len(reads) - len(fmask),
            "asset_opens": len(reads),
            "wall_seconds": wall,
            "rows_per_hour": 3600.0 * len(results) / wall if wall else None,
            "window_reads_per_second": len(reads) / wall if wall else None,
            "median_asset_open_seconds": float(np.median([read["open_seconds"] for read in reads])) if reads else None,
            "median_fmask_seconds": float(np.median([read["total_seconds"] for read in fmask])) if fmask else None,
            "p90_fmask_seconds": float(np.percentile([read["total_seconds"] for read in fmask], 90)) if fmask else None,
            "median_six_band_bundle_seconds": float(np.median(spectral_by_row)) if spectral_by_row else None,
            "p90_six_band_bundle_seconds": float(np.percentile(spectral_by_row, 90)) if spectral_by_row else None,
            "bytes_transferred_approximate": transferred,
            "MB_transferred_approximate": transferred / 1_000_000,
            "effective_MB_per_second": transferred / 1_000_000 / wall if wall else None,
            "CPU_percent_one_core_equivalent": 100.0 * cpu_seconds / wall if wall else None,
            "peak_RSS_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
            "errors": errors,
            "http_error_counts": status_counts,
            "http_429s": sum(error["http_code"] == 429 for error in errors),
            "http_403s": sum(error["http_code"] == 403 for error in errors),
            "http_5xx": sum(error["http_code"] in {500, 502, 503, 504} for error in errors),
            "timeouts": sum(bool(error["timeout"]) for error in errors),
            "retries": 0,
            "contains_signed_urls": False,
            "contains_credentials": False,
        }
        atomic_json(output, payload)
        print(json.dumps({key: payload[key] for key in ["backend", "workers", "rows_per_hour", "wall_seconds", "http_error_counts"]}))
    finally:
        if access is not None:
            access.close()
        state.close()


def population_counts() -> dict[str, Any]:
    config, _ = load_config()
    state = state_connection(config)
    try:
        total = state.execute("SELECT COUNT(*) FROM row_state WHERE year>=2020").fetchone()[0]
        pending = state.execute(
            "SELECT COUNT(*) FROM row_state WHERE year>=2020 AND status IN ('pending_fmask','retryable_failure')"
        ).fetchone()[0]
        associations = state.execute(
            """SELECT COUNT(*) FROM row_candidates rc JOIN row_state rs USING(source_row_id)
               WHERE rs.year>=2020"""
        ).fetchone()[0]
        sensors = {
            str(row[0]): int(row[1])
            for row in state.execute(
                """SELECT p.collection,COUNT(*) FROM row_candidates rc
                   JOIN row_state rs USING(source_row_id) JOIN products p USING(product_id)
                   WHERE rs.year>=2020 GROUP BY p.collection"""
            )
        }
        return {"primary_rows_2020_plus": total, "pending_rows_2020_plus": pending, "row_product_associations_2020_plus": associations, "associations_by_sensor": sensors}
    finally:
        state.close()


def write_summary(pc_results: list[dict[str, Any]]) -> None:
    nasa = json.loads(NASA_RESULT.read_text())
    safe = [result for result in pc_results if result["rows_complete"] == result["rows_requested"] and not result["errors"]]
    if not safe:
        raise RuntimeError("No healthy Planetary Computer benchmark configuration")
    best = max(safe, key=lambda result: float(result["rows_per_hour"]))
    counts = population_counts()
    pending = int(counts["pending_rows_2020_plus"])
    nasa_rate = float(nasa["rows_per_hour"])
    pc_rate = float(best["rows_per_hour"])
    speedup = pc_rate / nasa_rate
    category = "A. Not useful" if speedup < 1.5 else "B. Modest improvement" if speedup < 2 else "C. Strong improvement" if speedup <= 5 else "D. Major improvement"
    summary = {
        "equivalence": "PASS",
        "exact_matched_products_tested": len(bundle_rows()),
        "nasa_single_worker_rows_per_hour": nasa_rate,
        "planetary_computer_single_worker_rows_per_hour": float(pc_results[0]["rows_per_hour"]),
        "planetary_computer_best_safe_workers": int(best["workers"]),
        "planetary_computer_best_safe_rows_per_hour": pc_rate,
        "speedup_over_nasa": speedup,
        "classification": category,
        "recommend_planetary_computer_for_2020_plus": speedup >= 2.0,
        "population": counts,
        "projected_nasa_pending_2020_plus_hours": pending / nasa_rate,
        "projected_planetary_computer_pending_2020_plus_hours": pending / pc_rate,
        "projected_planetary_computer_20000_hours": 20000 / pc_rate,
        "projected_planetary_computer_50000_hours": 50000 / pc_rate,
        "nasa": nasa,
        "planetary_computer": pc_results,
        "contains_credentials": False,
        "population_state_mutated": False,
        "population_job_resumed": False,
    }
    atomic_json(SUMMARY, summary)
    REPORT.write_text(
        "# Step 6 Planetary Computer 2020+ bounded benchmark\n\n"
        f"Scientific equivalence: **PASS** across {len(bundle_rows())} exact products and {len(bundle_rows()) * 7} asset windows.\n\n"
        f"NASA single-worker: {nasa_rate:.2f} rows/hour. Planetary Computer single-worker: {float(pc_results[0]['rows_per_hour']):.2f} rows/hour. "
        f"Best healthy Planetary Computer configuration: {best['workers']} workers at {pc_rate:.2f} rows/hour ({speedup:.2f}x; {category}).\n\n"
        f"The 2020+ primary population contains {counts['primary_rows_2020_plus']:,} rows, of which {pending:,} remain pending, with "
        f"{counts['row_product_associations_2020_plus']:,} row-product associations. Projected pending-cohort time is "
        f"{pending / nasa_rate:.2f} hours on the NASA benchmark path and {pending / pc_rate:.2f} hours at the best healthy Planetary Computer rate.\n\n"
        f"Recommendation for 2020+: **{'use Planetary Computer' if speedup >= 2 else 'retain NASA HTTPS'}**. No recommendation is made for pre-2020 data.\n\n"
        "The population job remained paused; SQLite was opened read-only and no population rows were claimed or processed.\n",
        encoding="utf-8",
    )


def supervise() -> None:
    username = sys.stdin.readline().rstrip("\n")
    password = sys.stdin.readline().rstrip("\n")
    if not username or not password:
        raise RuntimeError("Earthdata credentials were not supplied")
    base_env = os.environ.copy()
    base_env.pop("EARTHDATA_USERNAME", None)
    base_env.pop("EARTHDATA_PASSWORD", None)
    base_env.pop("EARTHDATA_TOKEN", None)
    auth_env = base_env | {"EARTHDATA_USERNAME": username, "EARTHDATA_PASSWORD": password}
    username = ""
    password = ""
    script = str(Path(__file__).resolve())
    try:
        subprocess.run([sys.executable, script, "--phase", "select"], cwd=ROOT, env=base_env, check=True)
        subprocess.run([sys.executable, script, "--phase", "equivalence"], cwd=ROOT, env=auth_env, check=True)
        subprocess.run(
            [sys.executable, script, "--phase", "benchmark", "--backend", "nasa", "--workers", "1", "--output", str(NASA_RESULT)],
            cwd=ROOT, env=auth_env, check=True,
        )
        pc_results: list[dict[str, Any]] = []
        previous_rate: float | None = None
        for workers in [1, 2, 4, 8]:
            output = ROOT / f"artifacts/step6/planetary_computer_2020_pc_{workers}.json"
            subprocess.run(
                [sys.executable, script, "--phase", "benchmark", "--backend", "pc", "--workers", str(workers), "--output", str(output)],
                cwd=ROOT, env=base_env, check=True,
            )
            result = json.loads(output.read_text())
            pc_results.append(result)
            healthy = result["rows_complete"] == result["rows_requested"] and not result["errors"]
            if not healthy:
                break
            rate = float(result["rows_per_hour"])
            if previous_rate is not None and rate < previous_rate * 1.05:
                break
            previous_rate = rate
        write_summary(pc_results)
        print(json.dumps({"status": "COMPLETE", "summary": str(SUMMARY)}))
    finally:
        auth_env.pop("EARTHDATA_USERNAME", None)
        auth_env.pop("EARTHDATA_PASSWORD", None)
        for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
            os.environ.pop(name, None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["select", "equivalence", "benchmark", "supervise"], required=True)
    parser.add_argument("--backend", choices=["nasa", "pc"])
    parser.add_argument("--workers", type=int, choices=[1, 2, 4, 8], default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.phase == "select":
        select_manifest()
    elif args.phase == "equivalence":
        run_equivalence()
    elif args.phase == "benchmark":
        if not args.backend or args.output is None:
            parser.error("benchmark requires --backend and --output")
        run_benchmark(args.backend, args.workers, args.output)
    else:
        supervise()


if __name__ == "__main__":
    main()
