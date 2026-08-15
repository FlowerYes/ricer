#!/usr/bin/env python3
"""Build train-only HLS archive coverage and bounded CMR metadata study."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import requests
import yaml


ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def source_views(con: duckdb.DuckDBPyConnection, config: dict[str, Any]) -> None:
    source = str((ROOT / config["source_parquet"]).resolve()).replace("'", "''")
    split = str((ROOT / config["primary_split"]).resolve()).replace("'", "''")
    con.execute(f"CREATE VIEW source AS SELECT * FROM read_parquet('{source}',file_row_number=true)")
    con.execute(f"CREATE VIEW primary_split AS SELECT * FROM read_csv_auto('{split}',header=true)")


def build_coverage_by_year(config: dict[str, Any]) -> pd.DataFrame:
    con = duckdb.connect()
    source_views(con, config)
    frame = con.execute(
        """
        SELECT m.year,
               count(*)::BIGINT AS train_rows,
               count(*) FILTER (WHERE m.target=1)::BIGINT AS positive_rows,
               count(*) FILTER (WHERE m.target=0)::BIGINT AS negative_rows,
               count(*) FILTER (WHERE CAST(s.acq_date AS DATE)>DATE '2015-11-28')::BIGINT AS s30_temporally_eligible_rows,
               count(*) FILTER (WHERE CAST(s.acq_date AS DATE)>DATE '2013-04-11')::BIGINT AS l30_temporally_eligible_rows,
               min(CAST(s.acq_date AS DATE)) AS first_target_date,
               max(CAST(s.acq_date AS DATE)) AS last_target_date
        FROM primary_split m JOIN source s ON m.source_row_id=s.file_row_number
        WHERE m.split='train'
        GROUP BY m.year ORDER BY m.year
        """
    ).fetchdf()
    con.close()
    s30_start = date.fromisoformat(config["catalog"]["s30_start"])
    l30_start = date.fromisoformat(config["catalog"]["l30_start"])

    def coverage(first: Any, last: Any, start: date) -> str:
        first_date, last_date = pd.Timestamp(first).date(), pd.Timestamp(last).date()
        if last_date <= start:
            return "none"
        if first_date <= start:
            return "partial"
        return "full"

    frame["s30_possible"] = [coverage(a, b, s30_start) for a, b in zip(frame.first_target_date, frame.last_target_date)]
    frame["l30_possible"] = [coverage(a, b, l30_start) for a, b in zip(frame.first_target_date, frame.last_target_date)]
    frame["both_possible"] = [
        "none" if s == "none" or l == "none" else "partial" if "partial" in (s, l) else "full"
        for s, l in zip(frame.s30_possible, frame.l30_possible)
    ]
    frame["neither_possible"] = (frame.s30_possible == "none") & (frame.l30_possible == "none")
    frame["notes"] = frame.apply(
        lambda row: (
            "L30 begins 2013-04-11; early-year targets predate HLS v2 coverage"
            if row.year == 2013
            else "S30 begins 2015-11-28; only late-2015 targets can use Sentinel-derived HLS"
            if row.year == 2015
            else "L30 possible; S30 predates this year"
            if row.year < 2015
            else "Both NASA HLS v2 collections temporally possible"
        ),
        axis=1,
    )
    output = ROOT / config["availability_sample"]["coverage_by_year_output"]
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


def deterministic_sample(config: dict[str, Any]) -> pd.DataFrame:
    con = duckdb.connect()
    source_views(con, config)
    seed = int(config["random_seed"])
    frame = con.execute(
        f"""
        WITH ranked AS (
          SELECT m.source_row_id,m.target AS is_fire,m.year,
                 m.station_or_spatial_group AS spatial_group,
                 CAST(s.acq_date AS DATE) AS target_date,s.latitude,s.longitude,s.season,
                 row_number() OVER (
                   PARTITION BY m.year,m.target,s.season,m.station_or_spatial_group
                   ORDER BY hash(m.source_row_id,{seed})
                 ) AS rank_in_stratum
          FROM primary_split m JOIN source s ON m.source_row_id=s.file_row_number
          WHERE m.split='train'
        )
        SELECT * FROM ranked WHERE rank_in_stratum=1 ORDER BY year,is_fire,season,spatial_group
        """
    ).fetchdf()
    con.close()
    low, high = config["availability_sample"]["target_size_range"]
    if not (int(low) <= len(frame) <= int(high)):
        raise ValueError(f"Deterministic availability sample has {len(frame)} rows outside [{low},{high}]")
    frame["target_date"] = frame["target_date"].astype(str)
    frame["geographic_area"] = [
        f"lat_{math.floor(lat / 2) * 2:+03d}_{math.floor(lat / 2) * 2 + 2:+03d}__lon_{math.floor(lon / 2) * 2:+03d}_{math.floor(lon / 2) * 2 + 2:+03d}"
        for lat, lon in zip(frame.latitude, frame.longitude)
    ]
    return frame


def _request_stac(payload: dict[str, Any], catalog: dict[str, Any]) -> dict[str, Any]:
    url = catalog["stac_endpoint"].rstrip("/") + "/search"
    headers = {"Client-Id": catalog["client_id"], "User-Agent": "wildfire-prithvi-step4/1"}
    for attempt in range(int(catalog["max_retries"])):
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=int(catalog["request_timeout_seconds"]))
            if response.status_code == 429:
                time.sleep(float(response.headers.get("retry-after", 2 ** attempt)))
                continue
            if response.status_code >= 500:
                time.sleep(min(30, 2 ** attempt))
                continue
            response.raise_for_status()
            result = response.json()
            while True:
                next_links = [link["href"] for link in result.get("links", []) if link.get("rel") == "next"]
                if not next_links:
                    return result
                next_response = requests.get(
                    next_links[0], headers=headers, timeout=int(catalog["request_timeout_seconds"])
                )
                if next_response.status_code == 429:
                    time.sleep(float(next_response.headers.get("retry-after", 2)))
                    continue
                next_response.raise_for_status()
                page = next_response.json()
                result["features"].extend(page.get("features", []))
                result["links"] = page.get("links", [])
        except requests.RequestException:
            if attempt + 1 == int(catalog["max_retries"]):
                raise
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError("CMR STAC retry loop exhausted")


def _spaced_selection(candidates: list[dict[str, Any]], desired: int, separation_days: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for candidate in candidates:
        day = candidate["datetime"].date()
        if all(abs((day - other["datetime"].date()).days) >= separation_days for other in selected):
            selected.append(candidate)
            if len(selected) == desired:
                break
    return selected


def query_row(record: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    catalog = config["catalog"]
    target = datetime.combine(date.fromisoformat(record["target_date"]), dt_time.min, timezone.utc)
    start = target - timedelta(days=int(catalog["lookback_days"]))
    payload = {
        "collections": catalog["collections"],
        "intersects": {"type": "Point", "coordinates": [float(record["longitude"]), float(record["latitude"])]},
        "datetime": f"{start.isoformat()}/{target.isoformat()}",
        "limit": 100,
    }
    result = dict(record)
    try:
        response = _request_stac(payload, catalog)
        features = response.get("features", [])
        parsed: list[dict[str, Any]] = []
        required = {
            "HLSS30_2.0": {"B02", "B03", "B04", "B8A", "B11", "B12", "Fmask"},
            "HLSL30_2.0": {"B02", "B03", "B04", "B05", "B06", "B07", "Fmask"},
        }
        for feature in features:
            acquisition = datetime.fromisoformat(feature["properties"]["datetime"].replace("Z", "+00:00"))
            if not (start <= acquisition < target):
                continue
            collection = feature["collection"]
            assets_ok = required[collection].issubset(feature.get("assets", {}))
            cloud = feature["properties"].get("eo:cloud_cover")
            cloud_value = float(cloud) if cloud is not None and math.isfinite(float(cloud)) else math.nan
            parsed.append(
                {
                    "id": feature["id"],
                    "collection": collection,
                    "datetime": acquisition,
                    "cloud": cloud_value,
                    "assets_ok": assets_ok,
                }
            )
        parsed.sort(key=lambda item: (-item["datetime"].timestamp(), item["id"]))
        s30 = [item for item in parsed if item["collection"] == "HLSS30_2.0"]
        l30 = [item for item in parsed if item["collection"] == "HLSL30_2.0"]
        clear_proxy = [
            item
            for item in parsed
            if item["assets_ok"] and math.isfinite(item["cloud"])
            and item["cloud"] <= float(catalog["granule_cloud_proxy_max_percent"])
        ]
        s30_clear = [item for item in clear_proxy if item["collection"] == "HLSS30_2.0"]
        l30_clear = [item for item in clear_proxy if item["collection"] == "HLSL30_2.0"]
        selected = _spaced_selection(s30_clear, 4, 5)
        if len(selected) < 4:
            remaining = [
                item
                for item in l30_clear
                if all(abs((item["datetime"].date() - other["datetime"].date()).days) >= 5 for other in selected)
            ]
            selected.extend(_spaced_selection(remaining, 4 - len(selected), 5))
        selected_sources = {item["collection"] for item in selected}
        unique_clear_dates = {item["datetime"].date() for item in clear_proxy}
        if len(selected) == 4:
            status, reason = "proxy_t4_available", "four spaced candidates pass required-assets and granule-cloud proxy"
        elif not parsed:
            archive_starts = min(date.fromisoformat(catalog["l30_start"]), date.fromisoformat(catalog["s30_start"]))
            status = "archive_unavailable" if target.date() <= archive_starts else "no_catalog_imagery"
            reason = "target/lookback predates HLS v2 archive" if status == "archive_unavailable" else "no CMR STAC candidates"
        elif not clear_proxy:
            status, reason = "proxy_no_clear_candidates", "candidates exist but none pass assets plus granule-cloud proxy"
        else:
            status, reason = "proxy_insufficient_frames", f"only {len(selected)} spaced proxy frames for T4"
        nearest = min(((target.date() - item["datetime"].date()).days for item in clear_proxy), default=None)
        result |= {
            "s30_candidates": len(s30),
            "l30_candidates": len(l30),
            "valid_candidates": len(clear_proxy),
            "selected_source": "+".join(sorted(source.replace("HLS", "").replace("_2.0", "") for source in selected_sources)),
            "num_usable_timestamps": len(unique_clear_dates),
            "selected_frame_count": len(selected),
            "nearest_days_before_target": nearest,
            "status": status,
            "reason": reason,
            "qa_evaluation": "CMR granule eo:cloud_cover<=10 proxy; sample-local Fmask not read without Earthdata auth",
            "catalog_query_count": 1,
            "catalog_error": "",
        }
    except Exception as exc:
        result |= {
            "s30_candidates": 0,
            "l30_candidates": 0,
            "valid_candidates": 0,
            "selected_source": "",
            "num_usable_timestamps": 0,
            "selected_frame_count": 0,
            "nearest_days_before_target": None,
            "status": "catalog_error",
            "reason": f"{type(exc).__name__}: {exc}",
            "qa_evaluation": "not evaluated",
            "catalog_query_count": 1,
            "catalog_error": str(exc),
        }
    return result


def run(config: dict[str, Any], retry_errors: bool = False) -> None:
    source = ROOT / config["source_parquet"]
    if file_sha256(source) != config["source_sha256"]:
        raise SystemExit("STOP: immutable source SHA-256 mismatch")
    coverage = build_coverage_by_year(config)
    sample = deterministic_sample(config)
    output_path = ROOT / config["availability_sample"]["output"]
    prior = None
    if retry_errors and output_path.exists():
        prior = pd.read_csv(output_path)
        error_ids = set(prior.loc[prior.status == "catalog_error", "source_row_id"].astype(int))
        sample = sample[sample.source_row_id.isin(error_ids)].copy()
        if sample.empty:
            print("no_catalog_errors_to_retry", flush=True)
            return
    print(f"coverage_years={len(coverage)} availability_sample={len(sample)}", flush=True)
    rows = sample.to_dict("records")
    completed: list[dict[str, Any]] = []
    workers = int(config["catalog"]["request_workers"])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(query_row, row, config): row["source_row_id"] for row in rows}
        for index, future in enumerate(as_completed(future_map), start=1):
            completed.append(future.result())
            if index % 100 == 0 or index == len(rows):
                print(f"catalog_progress={index}/{len(rows)}", flush=True)
    output = pd.DataFrame(completed).sort_values("source_row_id")
    if prior is not None:
        prior = prior[~prior.source_row_id.isin(output.source_row_id)]
        output = pd.concat([prior, output], ignore_index=True).sort_values("source_row_id")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print("status_counts", json.dumps(output.status.value_counts().to_dict(), sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/step4_study.yaml")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    run(load_config(args.config), retry_errors=args.retry_errors)


if __name__ == "__main__":
    main()
