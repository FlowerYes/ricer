#!/usr/bin/env python3
"""Step 5C catalog-only correctness diagnostic; never reads raster assets."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.eo_retrieval import Observation  # noqa: E402
from prithvi.grouped_cmr import (  # noqa: E402
    GroupedCatalogMetrics,
    atomic_json,
    build_bbox_discovery_plan,
    metrics_to_dict,
    query_group,
    records_for_observation,
)


FIXTURE_SOURCE_ROWS = [107566, 607273, 727932]
PRIOR_REQUESTS = {
    "total": 141,
    "status_200": 138,
    "status_400": 3,
    "status_429": 0,
    "stages": {
        "initial_identity_ladder_and_spatial_diagnostics": 19,
        "stopped_all_year_bbox_fixture_and_page_requests": 66,
        "first_year_spatial_run_with_product_id_time_fixture_bug": 56,
    },
}


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_rank(seed: str, source_row_id: int) -> str:
    return hashlib.sha256(f"{seed}:{source_row_id}".encode()).hexdigest()


def observation(row: dict[str, Any]) -> Observation:
    return Observation(int(row["source_row_id"]), float(row["latitude"]), float(row["longitude"]), str(row["target_date"]))


def product_time(product_id: str) -> datetime:
    match = re.search(r"\.(\d{7}T\d{6})\.v\d+\.\d+$", product_id)
    if not match:
        raise ValueError(f"Cannot parse HLS acquisition from {product_id}")
    return datetime.strptime(match.group(1), "%Y%jT%H%M%S").replace(tzinfo=timezone.utc)


def exact_point_group(row: dict[str, Any], contract: dict[str, Any], catalog: dict[str, Any], group_id: str) -> dict[str, Any]:
    target = datetime.combine(pd.Timestamp(row["target_date"]).date(), dt_time.min, timezone.utc)
    start = target - timedelta(days=int(contract["lookback_window_days"]))
    query = {
        "collections": list(catalog["collections"]),
        "intersects": {"type": "Point", "coordinates": [float(row["longitude"]), float(row["latitude"])]},
        "datetime": f"{start.isoformat()}/{target.isoformat()}",
        "limit": int(catalog["grouped_page_size"]),
    }
    return {
        "group_id": group_id,
        "query": query,
        "query_hash": hashlib.sha256(json.dumps(query, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }


def fixture_group(row: dict[str, Any], catalog: dict[str, Any]) -> dict[str, Any]:
    acquisition = datetime.fromisoformat(str(row["eo_acquisition_time"]).replace("Z", "+00:00"))
    query = {
        "collections": ["HLSS30_2.0"],
        "intersects": {"type": "Point", "coordinates": [float(row["longitude"]), float(row["latitude"])]},
        "datetime": f"{(acquisition - timedelta(seconds=2)).isoformat()}/{(acquisition + timedelta(seconds=2)).isoformat()}",
        "limit": int(catalog["grouped_page_size"]),
    }
    return {
        "group_id": f"known_good_{int(row['source_row_id'])}_sensing_time",
        "query": query,
        "query_hash": hashlib.sha256(json.dumps(query, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }


def add_metrics(total: GroupedCatalogMetrics, value: GroupedCatalogMetrics) -> GroupedCatalogMetrics:
    return total.plus(value)


def main() -> None:
    config = load_yaml(ROOT / "configs/step5c_cmr_diagnostic.yaml")
    contract = load_yaml(ROOT / config["eo_contract"])
    catalog = config["catalog"]
    if file_sha256(ROOT / config["source_parquet"]) != config["source_sha256"]:
        raise SystemExit("STOP: immutable source SHA-256 mismatch")
    if contract.get("contract_version") != 1 or contract.get("contract_status") != "frozen":
        raise SystemExit("STOP: frozen EO contract integrity failure")

    sample = pd.read_csv(ROOT / config["step5_sample"])
    split = pd.read_csv(ROOT / config["primary_split"])
    train_ids = set(split.loc[split["split"].str.lower() == "train", "source_row_id"].astype(int))
    if not set(sample.source_row_id.astype(int)).issubset(train_ids):
        raise SystemExit("STOP: Step 5 sample is not TRAIN-only")

    initial = json.loads((ROOT / config["inputs"]["initial_query_probe"]).read_text(encoding="utf-8"))
    spatial_probe = json.loads((ROOT / config["inputs"]["spatial_probe"]).read_text(encoding="utf-8"))
    acquisitions = pd.read_csv(ROOT / config["inputs"]["step3_acquisitions"])
    fixtures = acquisitions[acquisitions.source_row_id.isin(FIXTURE_SOURCE_ROWS)].copy()
    if len(fixtures) != len(FIXTURE_SOURCE_ROWS) or not (fixtures.status == "usable").all():
        raise SystemExit("STOP: known-good Step 3 fixture integrity failure")
    fixtures["collection"] = "HLSS30_2.0"
    fixtures["product_version"] = fixtures.product_id.str.extract(r"\.v(\d+\.\d+)$")[0]
    fixtures["stable_cmr_stac_identifier"] = fixtures.product_id

    identity: dict[str, Any] = {"interfaces": {}}
    for short_name, values in initial["collection_payloads"].items():
        native = values["native"]["items"][0]
        stac = values["stac"]
        identity[short_name] = {
            "short_name": native["umm"]["ShortName"],
            "version": native["umm"]["Version"],
            "collection_concept_id": native["meta"]["concept-id"],
            "cmr_native_id": native["meta"]["native-id"],
            "cmr_entry_title": native["umm"]["EntryTitle"],
            "cmr_stac_collection_id": stac["id"],
            "provider": native["meta"]["provider-id"],
        }
    identity["interfaces"] = {
        "native_cmr": "short_name + version + provider, or collection concept_id",
        "cmr_stac": "provider path LPCLOUD plus STAC collection id HLSS30_2.0/HLSL30_2.0",
        "note": "CMR native-id, concept-id, and STAC collection id are distinct identifiers.",
    }
    atomic_json(ROOT / config["outputs"]["collection_identity"], identity)

    session = requests.Session()
    last_request_at = [0.0]
    runtime_metrics = GroupedCatalogMetrics()
    cache_fixture = ROOT / catalog["fixture_cache_directory"]

    fixture_rows = []
    for row in fixtures.to_dict("records"):
        group = fixture_group(row, catalog)
        records, metrics = query_group(group, contract, catalog, cache_fixture, session, last_request_at)
        runtime_metrics = add_metrics(runtime_metrics, metrics)
        ids = {record["product_id"] for record in records}
        fixture_rows.append(row | {"rediscovered_by_cmr_stac_point": row["product_id"] in ids})
    fixture_output = pd.DataFrame(fixture_rows)[
        [
            "source_row_id", "product_id", "collection", "eo_acquisition_time", "latitude", "longitude",
            "product_version", "stable_cmr_stac_identifier", "rediscovered_by_cmr_stac_point",
        ]
    ]
    fixture_output.to_csv(ROOT / config["outputs"]["known_good_granules"], index=False)

    primary_fixture = next(row for row in fixture_rows if int(row["source_row_id"]) == 107566)
    acquisition = datetime.fromisoformat(str(primary_fixture["eo_acquisition_time"]).replace("Z", "+00:00"))
    no_spatial_query = {
        "collections": ["HLSS30_2.0"],
        "datetime": f"{(acquisition - timedelta(seconds=2)).isoformat()}/{(acquisition + timedelta(seconds=2)).isoformat()}",
        "limit": int(catalog["grouped_page_size"]),
    }
    no_spatial_group = {
        "group_id": "query_ladder_B_sensing_time",
        "query": no_spatial_query,
        "query_hash": hashlib.sha256(json.dumps(no_spatial_query, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }
    no_spatial_records, metrics = query_group(no_spatial_group, contract, catalog, cache_fixture, session, last_request_at)
    runtime_metrics = add_metrics(runtime_metrics, metrics)
    no_spatial_ids = {record["product_id"] for record in no_spatial_records}

    initial_by_name = {row["query"]: row for row in initial["rows"]}
    ladder_rows = []
    for letter, name in [("A", "A_exact_item"), ("C", "C_point"), ("D", "D_bbox"), ("E", "E_multipoint")]:
        row = initial_by_name[name]
        ladder_rows.append(
            {
                "query": letter,
                "representation": name,
                "interface": "CMR-STAC",
                "http_status": row["status_code"],
                "latency_seconds": row["latency_seconds"],
                "result_count": row["result_count"] if letter != "A" else 1,
                "known_product_present": row["known_product_present"],
            }
        )
    ladder_rows.insert(
        1,
        {
            "query": "B",
            "representation": "collection plus exact acquisition interval, no spatial filter",
            "interface": "CMR-STAC",
            "http_status": 200,
            "latency_seconds": "recorded_in_group_cache_run",
            "result_count": len(no_spatial_records),
            "known_product_present": primary_fixture["product_id"] in no_spatial_ids,
        },
    )
    native_row = initial_by_name["native_cmr_point_temporal"]
    ladder_rows.append(
        {
            "query": "crosscheck",
            "representation": "short_name/version/provider + temporal + point",
            "interface": "native CMR granule search",
            "http_status": native_row["status_code"],
            "latency_seconds": native_row["latency_seconds"],
            "result_count": native_row["result_count"],
            "known_product_present": native_row["known_product_present"],
        }
    )
    pd.DataFrame(ladder_rows).to_csv(ROOT / config["outputs"]["query_ladder"], index=False)

    pilot_parts = []
    seed = str(config["pilot"]["deterministic_seed"])
    step4_frames = pd.read_csv(ROOT / config["inputs"]["step4_frames"])
    chosen_groups = list(config["pilot"]["spatial_groups"])
    regression_frames = step4_frames[step4_frames.spatial_group.isin(chosen_groups)].copy()
    regression_rows = regression_frames.drop_duplicates("source_row_id").copy()
    mandatory_by_group = {
        group: set(regression_rows.loc[regression_rows.spatial_group == group, "source_row_id"].astype(int)) & set(sample.source_row_id.astype(int))
        for group in chosen_groups
    }
    for group in chosen_groups:
        candidates = sample[(sample.spatial_group == group) & ((sample.s30_candidates + sample.l30_candidates) > 0)].copy()
        candidates["_rank"] = [stable_rank(seed, int(value)) for value in candidates.source_row_id]
        mandatory = candidates[candidates.source_row_id.isin(mandatory_by_group[group])]
        remaining = candidates[~candidates.source_row_id.isin(mandatory_by_group[group])].sort_values("_rank")
        selected = pd.concat([mandatory, remaining], ignore_index=True).drop_duplicates("source_row_id").head(
            int(config["pilot"]["rows_per_spatial_group"])
        )
        if len(selected) != int(config["pilot"]["rows_per_spatial_group"]):
            raise SystemExit(f"STOP: insufficient pilot rows in {group}")
        pilot_parts.append(selected.drop(columns="_rank", errors="ignore"))
    pilot = pd.concat(pilot_parts, ignore_index=True)
    if not set(pilot.source_row_id.astype(int)).issubset(train_ids):
        raise SystemExit("STOP: Step 5C pilot is not TRAIN-only")

    regression_for_plan = regression_rows.copy()
    regression_for_plan["s30_candidates"] = 4
    regression_for_plan["l30_candidates"] = 0
    plan_rows = pd.concat([pilot, regression_for_plan], ignore_index=True).drop_duplicates("source_row_id")
    plan = build_bbox_discovery_plan(plan_rows, contract, catalog)
    atomic_json(ROOT / config["outputs"]["repaired_plan"], plan)
    group_records_by_source: dict[int, list[dict[str, Any]]] = {}
    group_timings = []
    repaired_root = ROOT / catalog["repaired_cache_directory"]
    for group in plan["groups"]:
        started = time.perf_counter()
        records, metrics = query_group(group, contract, catalog, repaired_root, session, last_request_at)
        group_timings.append({"group_id": group["group_id"], "elapsed_seconds": time.perf_counter() - started, "record_count": len(records)})
        runtime_metrics = add_metrics(runtime_metrics, metrics)
        for source_row_id in group["source_row_ids"]:
            group_records_by_source[int(source_row_id)] = records

    pilot_rows = []
    grouped_ids_by_source: dict[int, list[str]] = {}
    for row in pilot.sort_values("source_row_id").to_dict("records"):
        obs = observation(row)
        first = records_for_observation(group_records_by_source[obs.source_row_id], obs, contract)
        second = records_for_observation(group_records_by_source[obs.source_row_id], obs, contract)
        ids = [candidate.product_id for candidate in first]
        grouped_ids_by_source[obs.source_row_id] = ids
        pilot_rows.append(
            {
                "source_row_id": obs.source_row_id,
                "spatial_group": row["spatial_group"],
                "target_date": obs.target_date,
                "candidate_count": len(ids),
                "s30_count": sum(candidate.collection == "HLSS30_2.0" for candidate in first),
                "l30_count": sum(candidate.collection == "HLSL30_2.0" for candidate in first),
                "product_ids": "|".join(ids),
                "all_inside_frozen_window": all(
                    datetime.combine(pd.Timestamp(obs.target_date).date(), dt_time.min, timezone.utc) - timedelta(days=int(contract["lookback_window_days"]))
                    <= candidate.acquisition_time
                    < datetime.combine(pd.Timestamp(obs.target_date).date(), dt_time.min, timezone.utc)
                    for candidate in first
                ),
                "deterministic_repeated_result": ids == [candidate.product_id for candidate in second],
            }
        )
    pilot_output = pd.DataFrame(pilot_rows)
    pilot_output.to_csv(ROOT / config["outputs"]["tiny_pilot"], index=False)

    reference_rows = []
    reference_root = ROOT / catalog["reference_cache_directory"]
    for group in chosen_groups:
        rows = pilot[pilot.spatial_group == group].copy()
        rows["_rank"] = [stable_rank(seed + ":reference", int(value)) for value in rows.source_row_id]
        for row in rows.sort_values("_rank").head(int(config["pilot"]["reference_rows_per_spatial_group"])).to_dict("records"):
            obs = observation(row)
            point_group = exact_point_group(row, contract, catalog, f"reference_{obs.source_row_id}")
            point_records, metrics = query_group(point_group, contract, catalog, reference_root, session, last_request_at)
            runtime_metrics = add_metrics(runtime_metrics, metrics)
            reference = records_for_observation(point_records, obs, contract)
            reference_ids = {candidate.product_id for candidate in reference}
            grouped_ids = set(grouped_ids_by_source[obs.source_row_id])
            intersection = reference_ids & grouped_ids
            precision = len(intersection) / len(grouped_ids) if grouped_ids else float(not reference_ids)
            recall = len(intersection) / len(reference_ids) if reference_ids else float(not grouped_ids)
            reference_rows.append(
                {
                    "source_row_id": obs.source_row_id,
                    "spatial_group": row["spatial_group"],
                    "reference_candidate_count": len(reference_ids),
                    "grouped_candidate_count": len(grouped_ids),
                    "precision": precision,
                    "recall": recall,
                    "missing_ids": "|".join(sorted(reference_ids - grouped_ids)),
                    "extra_ids": "|".join(sorted(grouped_ids - reference_ids)),
                }
            )
    equivalence = pd.DataFrame(reference_rows)
    equivalence.to_csv(ROOT / config["outputs"]["equivalence"], index=False)

    regression_output_rows = []
    for row in regression_frames.sort_values(["source_row_id", "frame_index"]).to_dict("records"):
        obs = observation(row)
        ids = {candidate.product_id for candidate in records_for_observation(group_records_by_source[obs.source_row_id], obs, contract)}
        returned = str(row["product_id"]) in ids
        regression_output_rows.append(
            {
                "source_row_id": obs.source_row_id,
                "product_id": row["product_id"],
                "collection": row["collection"],
                "acquisition_time": row["eo_acquisition_time"],
                "expected_group": next(group["group_id"] for group in plan["groups"] if obs.source_row_id in group["source_row_ids"]),
                "expected_to_match": True,
                "actually_returned": returned,
                "failure_stage": "" if returned else "repaired_group_or_exact_local_filter",
            }
        )
    regression_output = pd.DataFrame(regression_output_rows)
    regression_output.to_csv(ROOT / config["outputs"]["step4_regression"], index=False)

    invalid_plan = json.loads((ROOT / config["inputs"]["invalid_group_plan"]).read_text(encoding="utf-8"))
    invalid_groups = []
    for group in invalid_plan["groups"]:
        points = group["query"]["intersects"]["coordinates"]
        invalid_groups.append(
            {
                "group_id": group["group_id"],
                "point_count": len(points),
                "longitude_min": min(point[0] for point in points),
                "longitude_max": max(point[0] for point in points),
                "latitude_min": min(point[1] for point in points),
                "latitude_max": max(point[1] for point in points),
                "geometry_type": group["query"]["intersects"]["type"],
                "serialized_geometry": group["query"]["intersects"],
                "serialized_datetime": group["query"]["datetime"],
                "coordinate_order": "longitude,latitude",
                "valid_ranges": all(-180 <= point[0] <= 180 and -90 <= point[1] <= 90 for point in points),
            }
        )
    geometry_audit = {
        "crs": "GeoJSON WGS84 longitude/latitude (OGC:CRS84 semantics)",
        "antimeridian_relevant": False,
        "invalid_multipoint_groups": invalid_groups,
        "repaired_bbox_groups": [
            {
                key: group[key]
                for key in [
                    "group_id", "unique_point_count", "longitude_min", "longitude_max", "latitude_min",
                    "latitude_max", "geometry_type", "query_start", "query_end_exclusive", "query",
                ]
            }
            for group in plan["groups"]
        ],
        "multipoint_two_point_observation": next(row for row in spatial_probe["rows"] if row["query"] == "multipoint_two"),
        "bbox_two_point_observation": next(row for row in spatial_probe["rows"] if row["query"] == "bbox_two"),
    }
    atomic_json(ROOT / config["outputs"]["geometry_temporal_audit"], geometry_audit)

    fixture_ok = bool(fixture_output.rediscovered_by_cmr_stac_point.all())
    regression_ok = bool(regression_output.actually_returned.all()) and 20 <= len(regression_output) <= 50
    equivalence_ok = bool((equivalence.precision == 1.0).all() and (equivalence.recall == 1.0).all())
    pilot_ok = bool(
        (pilot_output.candidate_count > 0).all()
        and pilot_output.all_inside_frozen_window.all()
        and pilot_output.deterministic_repeated_result.all()
    )
    validation = {
        "status": "VALIDATED_EQUIVALENT" if fixture_ok and regression_ok and equivalence_ok and pilot_ok else "FAILED_EQUIVALENCE",
        "transport": "CMR-STAC BBox by target-year/spatial_group with exact local Point/[D-90,D) filtering",
        "scientific_selector_changed": False,
        "known_good_fixture_count": len(fixture_output),
        "known_good_rediscovered_count": int(fixture_output.rediscovered_by_cmr_stac_point.sum()),
        "step4_regression_count": len(regression_output),
        "step4_regression_rediscovered_count": int(regression_output.actually_returned.sum()),
        "equivalence_row_count": len(equivalence),
        "exact_equivalence_row_count": int(((equivalence.precision == 1) & (equivalence.recall == 1)).sum()),
        "tiny_pilot_row_count": len(pilot_output),
        "tiny_pilot_rows_with_candidates": int((pilot_output.candidate_count > 0).sum()),
        "invalid_cache_status_required": "INVALID_QUERY_SEMANTICS",
    }
    atomic_json(ROOT / config["outputs"]["validation"], validation)
    current = metrics_to_dict(runtime_metrics)
    request_metrics = {
        "prior_diagnostic_requests": PRIOR_REQUESTS,
        "current_run": current,
        "total_request_count": PRIOR_REQUESTS["total"] + int(current["request_count"]),
        "http_status_summary": {
            "200": PRIOR_REQUESTS["status_200"] + int(current["successful_request_count"]),
            "400": PRIOR_REQUESTS["status_400"],
            "429": PRIOR_REQUESTS["status_429"] + int(current["http_429_count"]),
        },
        "group_timings": group_timings,
    }
    atomic_json(ROOT / config["outputs"]["request_metrics"], request_metrics)
    print(json.dumps(validation, sort_keys=True), flush=True)
    if validation["status"] != "VALIDATED_EQUIVALENT":
        raise SystemExit("STOP: repaired discovery failed Step 5C equivalence")


if __name__ == "__main__":
    main()
