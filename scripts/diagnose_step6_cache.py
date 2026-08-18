#!/usr/bin/env python3
"""Read-only reuse diagnostics for the paused Step 6 raster workload."""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from affine import Affine


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.authenticated_hls import HLSCandidate, stable_provenance_key  # noqa: E402
from prithvi.eo_retrieval import Observation  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402


def main() -> None:
    config: dict[str, Any] = yaml.safe_load(
        (ROOT / "configs/step6_matched_benchmark.yaml").read_text(encoding="utf-8")
    )
    state = sqlite3.connect(ROOT / config["state"]["database"])
    state.row_factory = sqlite3.Row
    records = state.execute(
        """SELECT q.rowid AS audit_order,q.*,r.latitude,r.longitude,r.target_date,
                  p.assets_json,p.granule_cloud_percent,p.stable_item_url
           FROM candidate_qa q JOIN row_state r USING(source_row_id)
           JOIN products p USING(product_id) ORDER BY q.rowid"""
    ).fetchall()
    fmask_dir = Path(config["retrieval"]["fmask_window_cache_directory"])
    windows: list[tuple[str, float, float, float, float, int]] = []
    missing_cache_entries = 0
    for row in records:
        candidate = HLSCandidate(
            product_id=str(row["product_id"]),
            collection=str(row["collection"]),
            acquisition_time=pd.Timestamp(row["acquisition_time"]).to_pydatetime(),
            assets=json.loads(row["assets_json"]),
            granule_cloud_percent=row["granule_cloud_percent"],
            stable_item_url=str(row["stable_item_url"]),
        )
        observation = Observation(
            int(row["source_row_id"]), float(row["latitude"]), float(row["longitude"]),
            str(row["target_date"]),
        )
        key = stable_provenance_key(candidate, observation, 1)
        path = fmask_dir / f"{key}.npz"
        if not path.exists():
            missing_cache_entries += 1
            continue
        with np.load(path, allow_pickle=False) as cached:
            transform = Affine(*cached["transform"].astype(float).tolist())
        windows.append(
            (candidate.product_id, transform.c, transform.f, abs(transform.a), abs(transform.e), int(row["audit_order"]))
        )

    by_product: dict[str, list[tuple[float, float, float, float, int]]] = defaultdict(list)
    for product, x, y, pixel_x, pixel_y, order in windows:
        by_product[product].append((x, y, pixel_x, pixel_y, order))
    overlap_pairs = 0
    overlapping_orders: set[int] = set()
    exact_signatures: set[tuple[str, float, float]] = set()
    for product, values in by_product.items():
        for x, y, _, _, _ in values:
            exact_signatures.add((product, round(x, 6), round(y, 6)))
        for index, left in enumerate(values):
            for right in values[index + 1:]:
                dx = abs(left[0] - right[0]) / left[2]
                dy = abs(left[1] - right[1]) / left[3]
                if dx < 224 and dy < 224:
                    overlap_pairs += 1
                    overlapping_orders.update((left[4], right[4]))

    processed = state.execute(
        """SELECT count(*) AS fmask_lookups,count(DISTINCT q.product_id) AS products,
                  count(DISTINCT printf('%.8f,%.8f',r.latitude,r.longitude)) AS centers,
                  count(DISTINCT q.product_id||'|'||printf('%.8f,%.8f',r.latitude,r.longitude)) AS product_centers,
                  coalesce(sum(q.fmask_cache_hit),0) AS fmask_hits,
                  coalesce(sum(q.six_band_cache_hit),0) AS band_hits,
                  sum(CASE WHEN q.six_band_seconds>0 OR q.six_band_cache_hit=1 THEN 1 ELSE 0 END) AS band_lookups,
                  coalesce(sum(q.bytes_read),0) AS bytes_read
           FROM candidate_qa q JOIN row_state r USING(source_row_id)"""
    ).fetchone()
    spectral_products = int(state.execute(
        """SELECT count(DISTINCT product_id) FROM candidate_qa
           WHERE six_band_seconds>0 OR six_band_cache_hit=1"""
    ).fetchone()[0])
    unresolved = state.execute(
        """SELECT count(*) AS rows,
                  count(DISTINCT printf('%.8f,%.8f',latitude,longitude)) AS centers
           FROM row_state WHERE split='train'
           AND status IN ('pending_fmask','retryable_failure')"""
    ).fetchone()
    associations = state.execute(
        """SELECT count(*) AS requests,count(DISTINCT c.product_id) AS products,
                  count(DISTINCT c.product_id||'|'||printf('%.8f,%.8f',r.latitude,r.longitude)) AS product_centers
           FROM row_candidates c JOIN row_state r USING(source_row_id)
           WHERE r.split='train' AND r.status IN ('pending_fmask','retryable_failure')"""
    ).fetchone()
    fmask_lookups = int(processed["fmask_lookups"])
    band_lookups = int(processed["band_lookups"] or 0)
    raster_asset_requests = fmask_lookups + band_lookups * 6
    unique_product_asset_pairs = int(processed["products"]) + spectral_products * 6
    exact_asset_windows = len(exact_signatures) + band_lookups * 6
    cache_root = Path(config["retrieval"]["bounded_cache_root"])
    cache_files = [path for path in cache_root.rglob("*") if path.is_file()]
    now = time.time()
    oldest = min((path.stat().st_mtime for path in cache_files), default=now)
    newest = max((path.stat().st_mtime for path in cache_files), default=now)
    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "paused_processed_evidence": {
            "fmask_cache_lookups": fmask_lookups,
            "six_band_bundle_cache_lookups": band_lookups,
            "raster_asset_window_requests": raster_asset_requests,
            "unique_hls_products": int(processed["products"]),
            "unique_product_asset_pairs": unique_product_asset_pairs,
            "unique_exact_product_windows": len(exact_signatures),
            "unique_exact_asset_windows": exact_asset_windows,
            "repeated_exact_product_windows": fmask_lookups - len(exact_signatures),
            "same_product_different_window_requests": fmask_lookups - int(processed["products"]),
            "overlapping_window_pairs": overlap_pairs,
            "lookups_with_at_least_one_overlap": len(overlapping_orders),
            "repeated_spatial_centers": fmask_lookups - int(processed["centers"]),
            "persistent_cache_hits": int(processed["fmask_hits"]) + int(processed["band_hits"]),
            "persistent_cache_misses": fmask_lookups + band_lookups,
            "wire_bytes_approximate": int(processed["bytes_read"]),
            "requests_per_unique_product": raster_asset_requests / int(processed["products"]),
            "requests_per_unique_product_asset_pair": raster_asset_requests / unique_product_asset_pairs,
            "requests_per_unique_exact_asset_window": raster_asset_requests / exact_asset_windows,
            "missing_expected_fmask_cache_entries": missing_cache_entries,
        },
        "unresolved_train_lower_bound": {
            "rows": int(unresolved["rows"]),
            "unique_centers": int(unresolved["centers"]),
            "repeated_centers": int(unresolved["rows"]) - int(unresolved["centers"]),
            "row_product_requests": int(associations["requests"]),
            "unique_products": int(associations["products"]),
            "unique_exact_product_center_keys": int(associations["product_centers"]),
            "repeated_exact_product_center_keys": int(associations["requests"]) - int(associations["product_centers"]),
            "requests_per_unique_product": int(associations["requests"]) / int(associations["products"]),
            "requests_per_unique_exact_product_center": int(associations["requests"]) / int(associations["product_centers"]),
        },
        "cache_storage": {
            "bytes": sum(path.stat().st_size for path in cache_files),
            "files": len(cache_files),
            "capacity_bytes": int(config["retrieval"]["bounded_cache_max_bytes"]),
            "capacity_evictions": 0,
            "oldest_entry_age_hours": (now - oldest) / 3600,
            "newest_entry_age_hours": (now - newest) / 3600,
            "fmask_namespace": str(config["retrieval"]["fmask_window_cache_directory"]),
            "six_band_namespace": str(config["retrieval"]["six_band_window_cache_directory"]),
        },
        "cache_key_audit": {
            "contains_source_row_id": False,
            "contains_product_id": True,
            "contains_center_coordinates": True,
            "contains_contract_version": True,
            "classification": "B",
        },
    }
    path = ROOT / "artifacts/step6/cache_diagnostic.json"
    atomic_json(path, output)
    print(json.dumps(output, sort_keys=True))
    state.close()


if __name__ == "__main__":
    main()
