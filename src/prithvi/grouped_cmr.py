"""Grouped, resumable CMR STAC discovery for the bounded Step 5 sample.

The catalog cache stores only stable public metadata. Scientific eligibility remains
row-local: exact point intersection and the frozen ``[D-90, D)`` interval are applied
before any candidate reaches the unchanged temporal selector.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from pyproj import Transformer
from shapely.geometry import Point, shape

from .authenticated_hls import (
    CatalogRequestMetrics,
    HLSCandidate,
    PersistentCMRRateLimit,
    candidate_from_record,
    candidate_to_record,
    parse_cmr_feature,
)
from .eo_retrieval import Observation


GROUP_CACHE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class GroupedCatalogMetrics:
    request_count: int = 0
    successful_request_count: int = 0
    page_count: int = 0
    http_429_count: int = 0
    retry_count: int = 0
    backoff_seconds: float = 0.0
    throttle_wait_seconds: float = 0.0
    cache_hit_groups: int = 0
    cache_miss_groups: int = 0

    def plus(self, other: "GroupedCatalogMetrics") -> "GroupedCatalogMetrics":
        return GroupedCatalogMetrics(
            **{field: getattr(self, field) + getattr(other, field) for field in self.__dataclass_fields__}
        )


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def mgrs_tile_id(latitude: float, longitude: float) -> str:
    """Return the five-character MGRS grid-zone/100-km tile containing a point."""

    if not (-80.0 <= latitude <= 84.0 and -180.0 <= longitude <= 180.0):
        raise ValueError("Point is outside the MGRS domain")
    zone = min(60, int((longitude + 180.0) // 6.0) + 1)
    # Standard MGRS zone exceptions (not exercised by Morocco, retained for identity correctness).
    if 56.0 <= latitude < 64.0 and 3.0 <= longitude < 12.0:
        zone = 32
    if 72.0 <= latitude < 84.0:
        if 0.0 <= longitude < 9.0:
            zone = 31
        elif longitude < 21.0:
            zone = 33
        elif longitude < 33.0:
            zone = 35
        elif longitude < 42.0:
            zone = 37
    bands = "CDEFGHJKLMNPQRSTUVWX"
    band_index = min(19, int((latitude + 80.0) // 8.0))
    band = bands[band_index]
    transformer = Transformer.from_crs(
        "EPSG:4326", f"EPSG:{32600 + zone if latitude >= 0 else 32700 + zone}", always_xy=True
    )
    easting, northing = transformer.transform(longitude, latitude)
    column_sets = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")
    column_index = int(easting // 100_000) - 1
    if not 0 <= column_index < 8:
        raise ValueError("Projected point has invalid MGRS 100-km easting")
    column = column_sets[(zone - 1) % 3][column_index]
    rows = "ABCDEFGHJKLMNPQRSTUV" if zone % 2 else "FGHJKLMNPQRSTUVABCDE"
    row = rows[int(northing // 100_000) % 20]
    return f"T{zone:02d}{band}{column}{row}"


def hls_tile_from_product_id(product_id: str) -> str:
    parts = product_id.split(".")
    if len(parts) < 3 or not parts[2].startswith("T") or len(parts[2]) != 6:
        raise ValueError("Unexpected HLS product identity")
    return parts[2]


def row_cache_path(observation: Observation, metadata_cache_directory: Path) -> Path:
    identity = hashlib.sha256(
        f"{observation.source_row_id}:{observation.latitude:.8f}:{observation.longitude:.8f}:{observation.target_date}".encode()
    ).hexdigest()[:16]
    return metadata_cache_directory / f"{observation.source_row_id}_{identity}.json"


def _merged_interval_days(rows: pd.DataFrame, lookback_days: int) -> int:
    intervals = sorted(
        (pd.Timestamp(value).date() - timedelta(days=lookback_days), pd.Timestamp(value).date())
        for value in rows.target_date
    )
    merged: list[tuple[date, date]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return sum((end - start).days for start, end in merged)


def _group_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_discovery_plan(sample: pd.DataFrame, contract: dict[str, Any], catalog: dict[str, Any]) -> dict[str, Any]:
    """Build an offline-only annual MultiPoint request plan and conservative page estimate."""

    required = {"source_row_id", "year", "target_date", "latitude", "longitude", "s30_candidates", "l30_candidates"}
    if not required.issubset(sample.columns):
        raise ValueError(f"Step 5 sample lacks planning fields: {sorted(required - set(sample.columns))}")
    work = sample.copy()
    work["hls_tile"] = [mgrs_tile_id(float(lat), float(lon)) for lat, lon in zip(work.latitude, work.longitude)]
    lookback = int(contract["lookback_window_days"])
    page_size = int(catalog["grouped_page_size"])
    groups: list[dict[str, Any]] = []
    for year, rows in work.groupby("year", sort=True):
        points = sorted({(round(float(lon), 8), round(float(lat), 8)) for lat, lon in zip(rows.latitude, rows.longitude)})
        start = min(pd.Timestamp(value).date() - timedelta(days=lookback) for value in rows.target_date)
        end = max(pd.Timestamp(value).date() for value in rows.target_date)
        estimated_items = 0
        for _, tile_rows in rows.groupby("hls_tile", sort=True):
            covered_days = _merged_interval_days(tile_rows, lookback)
            for column in ["s30_candidates", "l30_candidates"]:
                maximum_90_day_count = int(tile_rows[column].max())
                estimated_items += math.ceil(maximum_90_day_count * covered_days / lookback)
        query = {
            "collections": list(catalog["collections"]),
            "intersects": {"type": "MultiPoint", "coordinates": [list(point) for point in points]},
            "datetime": (
                f"{datetime.combine(start, dt_time.min, timezone.utc).isoformat()}/"
                f"{datetime.combine(end, dt_time.min, timezone.utc).isoformat()}"
            ),
            "limit": page_size,
        }
        groups.append(
            {
                "group_id": f"target_year_{int(year)}",
                "target_year": int(year),
                "source_row_count": int(len(rows)),
                "unique_point_count": len(points),
                "hls_tiles": sorted(rows.hls_tile.unique().tolist()),
                "hls_tile_count": int(rows.hls_tile.nunique()),
                "query_start": start.isoformat(),
                "query_end_exclusive": end.isoformat(),
                "estimated_catalog_items": int(estimated_items),
                "estimated_requests": max(1, math.ceil(estimated_items / page_size)),
                "query": query,
                "query_hash": _group_hash(query),
            }
        )
    old_requests = int(len(sample))
    new_requests = int(sum(group["estimated_requests"] for group in groups))
    return {
        "schema_version": GROUP_CACHE_SCHEMA_VERSION,
        "strategy": "annual MultiPoint union with exact local point and row-window filtering",
        "scientific_selector_changed": False,
        "sample_rows": int(len(sample)),
        "unique_source_rows": int(sample.source_row_id.nunique()),
        "old_per_row_expected_requests": old_requests,
        "new_grouped_expected_requests": new_requests,
        "root_group_count": len(groups),
        "estimated_request_reduction_count": old_requests - new_requests,
        "estimated_request_reduction_fraction": 1.0 - new_requests / old_requests,
        "page_size": page_size,
        "groups": groups,
    }


def build_bbox_discovery_plan(
    sample: pd.DataFrame, contract: dict[str, Any], catalog: dict[str, Any]
) -> dict[str, Any]:
    """Build supported BBox groups while retaining exact row-local predicates.

    CMR-STAC's observed MultiPoint behavior requires every separated point to
    intersect one granule. A bounding box is deliberately only a discovery
    superset; :func:`records_for_observation` restores exact Point and time
    semantics before candidates can reach scientific selection.
    """

    required = {
        "source_row_id",
        "year",
        "spatial_group",
        "target_date",
        "latitude",
        "longitude",
        "s30_candidates",
        "l30_candidates",
    }
    if not required.issubset(sample.columns):
        raise ValueError(f"Step 5 sample lacks BBox planning fields: {sorted(required - set(sample.columns))}")
    lookback = int(contract["lookback_window_days"])
    page_size = int(catalog["grouped_page_size"])
    padding = float(catalog.get("bbox_padding_degrees", 0.0001))
    groups: list[dict[str, Any]] = []
    for (year, spatial_group), rows in sample.groupby(["year", "spatial_group"], sort=True):
        coordinates = [(float(row.longitude), float(row.latitude)) for row in rows.itertuples()]
        if any(not (-180 <= lon <= 180 and -90 <= lat <= 90) for lon, lat in coordinates):
            raise ValueError(f"Invalid longitude/latitude in {spatial_group}")
        west = min(lon for lon, _ in coordinates) - padding
        east = max(lon for lon, _ in coordinates) + padding
        south = min(lat for _, lat in coordinates) - padding
        north = max(lat for _, lat in coordinates) + padding
        start = min(pd.Timestamp(value).date() - timedelta(days=lookback) for value in rows.target_date)
        end = max(pd.Timestamp(value).date() for value in rows.target_date)
        query = {
            "collections": list(catalog["collections"]),
            "bbox": [west, south, east, north],
            "datetime": (
                f"{datetime.combine(start, dt_time.min, timezone.utc).isoformat()}/"
                f"{datetime.combine(end, dt_time.min, timezone.utc).isoformat()}"
            ),
            "limit": page_size,
        }
        estimated_items = int(rows["s30_candidates"].sum() + rows["l30_candidates"].sum())
        safe_group = "".join(char if char.isalnum() or char in "-_" else "_" for char in str(spatial_group))
        groups.append(
            {
                "group_id": f"year_{int(year)}_spatial_{safe_group}",
                "target_year": int(year),
                "spatial_group": str(spatial_group),
                "source_row_count": int(len(rows)),
                "source_row_ids": sorted(int(value) for value in rows.source_row_id.unique()),
                "unique_point_count": len(set(coordinates)),
                "longitude_min": min(lon for lon, _ in coordinates),
                "longitude_max": max(lon for lon, _ in coordinates),
                "latitude_min": min(lat for _, lat in coordinates),
                "latitude_max": max(lat for _, lat in coordinates),
                "geometry_type": "BBox",
                "query_start": start.isoformat(),
                "query_end_exclusive": end.isoformat(),
                "estimated_catalog_items": estimated_items,
                "estimated_requests": max(1, math.ceil(estimated_items / page_size)),
                "query": query,
                "query_hash": _group_hash(query),
            }
        )
    old_requests = int(len(sample))
    estimated_requests = int(sum(group["estimated_requests"] for group in groups))
    return {
        "schema_version": GROUP_CACHE_SCHEMA_VERSION,
        "strategy": "year-by-spatial-group BBox discovery superset with exact local point and row-window filtering",
        "scientific_selector_changed": False,
        "sample_rows": int(len(sample)),
        "unique_source_rows": int(sample.source_row_id.nunique()),
        "old_per_row_expected_requests": old_requests,
        "new_grouped_expected_requests": estimated_requests,
        "root_group_count": len(groups),
        "estimated_request_reduction_count": old_requests - estimated_requests,
        "estimated_request_reduction_fraction": 1.0 - estimated_requests / old_requests,
        "page_size": page_size,
        "groups": groups,
    }


def _sanitize_feature(feature: dict[str, Any], endpoint: str, contract: dict[str, Any]) -> dict[str, Any]:
    candidate = parse_cmr_feature(feature, endpoint, contract)
    record = candidate_to_record(candidate)
    values = list(record["assets"].values()) + [record["stable_item_url"]]
    if any("?" in value or "authorization" in value.lower() or "token" in value.lower() for value in values):
        raise ValueError("Grouped metadata cache refused a temporary or sensitive URL")
    geometry = feature.get("geometry")
    if not geometry:
        raise ValueError("CMR STAC feature has no footprint geometry")
    record.update(
        {
            "hls_tile": hls_tile_from_product_id(candidate.product_id),
            "geometry": geometry,
            "bbox": feature.get("bbox"),
        }
    )
    return record


def records_for_observation(
    records: list[dict[str, Any]], observation: Observation, contract: dict[str, Any]
) -> list[HLSCandidate]:
    """Apply the same point and interval predicates as an independent row query."""

    target = datetime.combine(date.fromisoformat(observation.target_date), dt_time.min, timezone.utc)
    start = target - timedelta(days=int(contract["lookback_window_days"]))
    point = Point(observation.longitude, observation.latitude)
    selected: dict[tuple[str, str], HLSCandidate] = {}
    for record in records:
        acquisition = datetime.fromisoformat(str(record["acquisition_time"]).replace("Z", "+00:00"))
        if not (start <= acquisition < target):
            continue
        if not shape(record["geometry"]).intersects(point):
            continue
        candidate = candidate_from_record(record)
        selected[(candidate.collection, candidate.product_id)] = candidate
    return sorted(selected.values(), key=lambda item: (-item.acquisition_time.timestamp(), item.product_id))


def _request_page(
    session: requests.Session,
    url: str,
    payload: dict[str, Any] | None,
    catalog: dict[str, Any],
    last_request_at: list[float],
) -> tuple[dict[str, Any], GroupedCatalogMetrics]:
    minimum_interval = float(catalog["minimum_seconds_between_grouped_requests"])
    elapsed = time.monotonic() - last_request_at[0]
    throttle = max(0.0, minimum_interval - elapsed) if last_request_at[0] else 0.0
    if throttle:
        time.sleep(throttle)
    headers = {"Client-Id": catalog["client_id"], "User-Agent": "wildfire-prithvi-step5-grouped/1"}
    request_count = successful = count_429 = retries = 0
    backoff = 0.0
    for attempt in range(int(catalog["max_retries"])):
        try:
            response = (
                session.post(url, json=payload, headers=headers, timeout=int(catalog["request_timeout_seconds"]))
                if payload is not None
                else session.get(url, headers=headers, timeout=int(catalog["request_timeout_seconds"]))
            )
            last_request_at[0] = time.monotonic()
            request_count += 1
        except requests.RequestException:
            request_count += 1
            retries += 1
            if attempt + 1 == int(catalog["max_retries"]):
                raise
            delay = min(30.0, float(2 ** attempt) + random.SystemRandom().uniform(0.0, 0.75))
            backoff += delay
            time.sleep(delay)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            count_429 += int(response.status_code == 429)
            retries += 1
            if attempt + 1 == int(catalog["max_retries"]):
                if response.status_code == 429:
                    raise PersistentCMRRateLimit(
                        CatalogRequestMetrics(request_count, 0, count_429, retries, backoff)
                    )
                response.raise_for_status()
            retry_after = response.headers.get("retry-after")
            delay = (
                min(60.0, float(retry_after))
                if retry_after is not None
                else min(60.0, float(min(30, 2 ** attempt)) + random.SystemRandom().uniform(0.0, 0.75))
            )
            backoff += delay
            time.sleep(delay)
            continue
        response.raise_for_status()
        successful += 1
        return response.json(), GroupedCatalogMetrics(
            request_count=request_count,
            successful_request_count=successful,
            page_count=1,
            http_429_count=count_429,
            retry_count=retries,
            backoff_seconds=backoff,
            throttle_wait_seconds=throttle,
        )
    raise RuntimeError("Grouped CMR retry loop exhausted")


def query_group(
    group: dict[str, Any], contract: dict[str, Any], catalog: dict[str, Any], cache_root: Path,
    session: requests.Session, last_request_at: list[float]
) -> tuple[list[dict[str, Any]], GroupedCatalogMetrics]:
    directory = cache_root / group["group_id"]
    manifest = directory / "manifest.json"
    if manifest.exists():
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if payload["query_hash"] != group["query_hash"] or not payload.get("complete"):
            raise ValueError("Grouped CMR cache identity mismatch")
        return payload["records"], GroupedCatalogMetrics(cache_hit_groups=1)

    state_path = directory / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
    if state and state["query_hash"] != group["query_hash"]:
        raise ValueError("Grouped CMR resume state identity mismatch")
    page_index = int(state["next_page_index"]) if state else 0
    next_url = str(state["next_url"]) if state else catalog["endpoint"].rstrip("/") + "/search"
    next_payload: dict[str, Any] | None = None if state else group["query"]
    metrics = GroupedCatalogMetrics(cache_miss_groups=1)
    directory.mkdir(parents=True, exist_ok=True)
    while next_url:
        page, page_metrics = _request_page(session, next_url, next_payload, catalog, last_request_at)
        metrics = metrics.plus(page_metrics)
        records = [_sanitize_feature(feature, catalog["endpoint"], contract) for feature in page.get("features", [])]
        links = [str(link.get("href")) for link in page.get("links", []) if link.get("rel") == "next"]
        following = links[0] if links else ""
        if following and not following.startswith(catalog["endpoint"].split("/stac/")[0]):
            raise ValueError("CMR pagination escaped the configured service host")
        atomic_json(
            directory / f"page_{page_index:04d}.json",
            {
                "schema_version": GROUP_CACHE_SCHEMA_VERSION,
                "query_hash": group["query_hash"],
                "page_index": page_index,
                "records": records,
            },
        )
        page_index += 1
        atomic_json(
            state_path,
            {
                "schema_version": GROUP_CACHE_SCHEMA_VERSION,
                "query_hash": group["query_hash"],
                "next_page_index": page_index,
                "next_url": following,
            },
        )
        next_url, next_payload = following, None

    combined: dict[tuple[str, str], dict[str, Any]] = {}
    for page_path in sorted(directory.glob("page_*.json")):
        page = json.loads(page_path.read_text(encoding="utf-8"))
        if page["query_hash"] != group["query_hash"]:
            raise ValueError("Grouped CMR page identity mismatch")
        for record in page["records"]:
            combined[(record["collection"], record["product_id"])] = record
    ordered = sorted(combined.values(), key=lambda value: (value["collection"], value["acquisition_time"], value["product_id"]))
    atomic_json(
        manifest,
        {
            "schema_version": GROUP_CACHE_SCHEMA_VERSION,
            "complete": True,
            "group_id": group["group_id"],
            "query_hash": group["query_hash"],
            "record_count": len(ordered),
            "records": ordered,
        },
    )
    return ordered, metrics


def materialize_row_caches(
    sample: pd.DataFrame,
    plan: dict[str, Any],
    group_cache_root: Path,
    row_cache_root: Path,
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Build deterministic per-row caches consumed by the existing raster runner."""

    group_records: dict[int, list[dict[str, Any]]] = {}
    row_group_records: dict[int, list[dict[str, Any]]] = {}
    for group in plan["groups"]:
        manifest_path = group_cache_root / group["group_id"] / "manifest.json"
        if not manifest_path.exists():
            raise ValueError(f"Grouped CMR manifest is incomplete: {group['group_id']}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["query_hash"] != group["query_hash"] or not manifest.get("complete"):
            raise ValueError("Grouped CMR manifest failed identity validation")
        if "source_row_ids" in group:
            for source_row_id in group["source_row_ids"]:
                row_group_records[int(source_row_id)] = manifest["records"]
        else:
            group_records[int(group["target_year"])] = manifest["records"]
    counts: list[int] = []
    for row in sample.sort_values("source_row_id").to_dict("records"):
        observation = Observation(
            int(row["source_row_id"]), float(row["latitude"]), float(row["longitude"]), str(row["target_date"])
        )
        records_for_group = (
            row_group_records[observation.source_row_id]
            if row_group_records
            else group_records[int(row["year"])]
        )
        candidates = records_for_observation(records_for_group, observation, contract)
        records = [candidate_to_record(candidate) for candidate in candidates]
        path = row_cache_path(observation, row_cache_root)
        atomic_json(
            path,
            {
                "source_row_id": observation.source_row_id,
                "target_date": observation.target_date,
                "latitude": observation.latitude,
                "longitude": observation.longitude,
                "contract_version": int(contract["contract_version"]),
                "discovery_strategy": str(plan["strategy"]),
                "candidates": records,
            },
        )
        counts.append(len(records))
    return {
        "row_cache_count": len(counts),
        "rows_with_candidates": sum(value > 0 for value in counts),
        "candidate_count_total_with_row_reuse": sum(counts),
        "candidate_count_median": float(pd.Series(counts).median()),
        "candidate_count_max": max(counts, default=0),
    }


def metrics_to_dict(metrics: GroupedCatalogMetrics) -> dict[str, Any]:
    return asdict(metrics)
