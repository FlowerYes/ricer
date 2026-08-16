#!/usr/bin/env python3
"""Build and materialize the full Step 6 public CMR cache, resumably."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml
from shapely import STRtree
from shapely.geometry import Point, shape


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.authenticated_hls import PersistentCMRRateLimit  # noqa: E402
from prithvi.grouped_cmr import (  # noqa: E402
    GroupedCatalogMetrics,
    atomic_json,
    metrics_to_dict,
    query_group,
)
from prithvi.step6_state import connect, state_counts, transaction, utc_now  # noqa: E402


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def group_candidates(
    rows: pd.DataFrame,
    records: list[dict[str, Any]],
    lookback_days: int,
    collection_order: list[str],
) -> dict[int, list[dict[str, Any]]]:
    """Apply exact Point-footprint and [D-90,D) predicates in a vectorized group."""

    result: dict[int, list[dict[str, Any]]] = {
        int(value): [] for value in rows.source_row_id
    }
    if not records or rows.empty:
        return result
    geometries = np.asarray([shape(record["geometry"]) for record in records], dtype=object)
    tree = STRtree(geometries)
    points = np.asarray(
        [Point(float(row.longitude), float(row.latitude)) for row in rows.itertuples()],
        dtype=object,
    )
    pairs = tree.query(points, predicate="intersects")
    acquisitions = [
        datetime.fromisoformat(str(record["acquisition_time"]).replace("Z", "+00:00"))
        for record in records
    ]
    for row_index, record_index in zip(pairs[0].tolist(), pairs[1].tolist(), strict=True):
        row = rows.iloc[int(row_index)]
        target = datetime.combine(date.fromisoformat(str(row.target_date)), dt_time.min, timezone.utc)
        acquisition = acquisitions[int(record_index)]
        if target - timedelta(days=lookback_days) <= acquisition < target:
            result[int(row.source_row_id)].append(records[int(record_index)])
    ranks = {name: index for index, name in enumerate(collection_order)}
    for source_row_id, values in result.items():
        deduplicated = {
            (str(value["collection"]), str(value["product_id"])): value for value in values
        }
        result[source_row_id] = sorted(
            deduplicated.values(),
            key=lambda value: (
                ranks[str(value["collection"])],
                -datetime.fromisoformat(str(value["acquisition_time"]).replace("Z", "+00:00")).timestamp(),
                str(value["product_id"]),
            ),
        )
    return result


def materialize_group(
    state: Any,
    group: dict[str, Any],
    rows: pd.DataFrame,
    records: list[dict[str, Any]],
    contract: dict[str, Any],
) -> tuple[int, int]:
    existing = state.execute(
        "SELECT query_hash,row_count,association_count FROM materialized_groups WHERE group_id=?",
        (group["group_id"],),
    ).fetchone()
    if existing:
        if str(existing["query_hash"]) != str(group["query_hash"]):
            raise ValueError("Step 6 materialized group query identity changed")
        return int(existing["row_count"]), int(existing["association_count"])

    candidates = group_candidates(
        rows,
        records,
        int(contract["lookback_window_days"]),
        list(contract["temporal_selection_rule"]["collection_order"]),
    )
    association_count = sum(len(values) for values in candidates.values())
    unique_products = {
        str(record["product_id"]): record
        for values in candidates.values()
        for record in values
    }
    with transaction(state):
        state.executemany(
            """INSERT OR IGNORE INTO products(
                 product_id,collection,acquisition_time,assets_json,
                 granule_cloud_percent,stable_item_url
               ) VALUES(?,?,?,?,?,?)""",
            [
                (
                    product_id,
                    str(record["collection"]),
                    str(record["acquisition_time"]),
                    json.dumps(record["assets"], sort_keys=True, separators=(",", ":")),
                    record.get("granule_cloud_percent"),
                    str(record["stable_item_url"]),
                )
                for product_id, record in unique_products.items()
            ],
        )
        for source_row_id, values in candidates.items():
            state.execute("DELETE FROM row_candidates WHERE source_row_id=?", (source_row_id,))
            state.executemany(
                "INSERT INTO row_candidates(source_row_id,product_id,candidate_order) VALUES(?,?,?)",
                [
                    (source_row_id, str(record["product_id"]), index)
                    for index, record in enumerate(values)
                ],
            )
            if values:
                state.execute(
                    """UPDATE row_state SET status=CASE
                         WHEN status='pending_discovery' THEN 'pending_fmask' ELSE status END,
                         candidate_count=?,terminal_reason=CASE
                         WHEN status='pending_discovery' THEN NULL ELSE terminal_reason END,
                         updated_at=?
                       WHERE source_row_id=?""",
                    (len(values), utc_now(), source_row_id),
                )
            else:
                state.execute(
                    """UPDATE row_state SET status=CASE
                         WHEN status='pending_discovery' THEN 'terminal_ineligible' ELSE status END,
                         candidate_count=0,terminal_reason=CASE
                         WHEN status='pending_discovery' THEN 'no_catalog_candidates' ELSE terminal_reason END,
                         updated_at=? WHERE source_row_id=?""",
                    (utc_now(), source_row_id),
                )
        state.execute(
            """INSERT INTO materialized_groups(
                 group_id,query_hash,row_count,association_count,completed_at
               ) VALUES(?,?,?,?,?)""",
            (group["group_id"], group["query_hash"], len(rows), association_count, utc_now()),
        )
    return len(rows), association_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-groups", type=int)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--preserve-current-metrics", action="store_true")
    args = parser.parse_args()
    config = load_yaml(ROOT / "configs/step6_matched_benchmark.yaml")
    access_metrics_path = ROOT / config["catalog"]["grouped_access_metrics_output"]
    if args.preserve_current_metrics:
        current = json.loads(
            (ROOT / config["catalog"]["grouped_metrics_output"]).read_text(encoding="utf-8")
        )
        atomic_json(access_metrics_path, {
            "status": current.get("status"),
            "completed_groups": current.get("completed_groups"),
            "total_groups": current.get("total_groups"),
            "cumulative_metrics": current.get("run_metrics", {}),
        })
        print(json.dumps({"status": "catalog_access_metrics_preserved"}, sort_keys=True))
        return
    contract = load_yaml(ROOT / config["eo_contract"])
    validation = json.loads(
        (ROOT / config["catalog"]["repaired_equivalence_validation"]).read_text(encoding="utf-8")
    )
    if validation.get("status") != "VALIDATED_EQUIVALENT" or validation.get("scientific_selector_changed") is not False:
        raise SystemExit("STOP: validated Step 5C grouped-query equivalence is absent")
    population = pd.read_parquet(ROOT / config["population"]["output"])
    if "is_fire" in population.columns or "target" in population.columns:
        raise SystemExit("STOP: target label entered Step 6 metadata discovery")
    plan = json.loads((ROOT / config["catalog"]["grouped_plan_output"]).read_text(encoding="utf-8"))
    if plan.get("scientific_selector_changed") is not False:
        raise SystemExit("STOP: grouped discovery changed the frozen scientific selector")

    cache_root = ROOT / config["catalog"]["grouped_cache_directory"]
    session = requests.Session()
    last_request_at = [0.0]
    if access_metrics_path.exists():
        prior_payload = json.loads(access_metrics_path.read_text(encoding="utf-8"))
        prior = dict(prior_payload.get("cumulative_metrics", {}))
        metrics = GroupedCatalogMetrics(**{
            name: prior.get(name, 0) for name in GroupedCatalogMetrics.__dataclass_fields__
        })
    else:
        metrics = GroupedCatalogMetrics()
    new_groups = 0
    try:
        for group in plan["groups"]:
            manifest = cache_root / group["group_id"] / "manifest.json"
            was_complete = manifest.exists()
            records, observed = query_group(
                group, contract, config["catalog"], cache_root, session, last_request_at
            )
            metrics = metrics.plus(observed)
            if not was_complete:
                new_groups += 1
            atomic_json(
                ROOT / config["catalog"]["grouped_metrics_output"],
                {
                    "status": "cache_in_progress",
                    "completed_groups": sum(
                        (cache_root / item["group_id"] / "manifest.json").exists()
                        for item in plan["groups"]
                    ),
                    "total_groups": len(plan["groups"]),
                    "run_metrics": metrics_to_dict(metrics),
                },
            )
            atomic_json(access_metrics_path, {
                "status": "cache_in_progress",
                "completed_groups": sum(
                    (cache_root / item["group_id"] / "manifest.json").exists()
                    for item in plan["groups"]
                ),
                "total_groups": len(plan["groups"]),
                "cumulative_metrics": metrics_to_dict(metrics),
            })
            print(f"step6_cmr_cached={group['group_id']}", flush=True)
            if args.max_new_groups is not None and new_groups >= args.max_new_groups:
                break
    except PersistentCMRRateLimit as exc:
        atomic_json(
            ROOT / config["catalog"]["grouped_blocker_output"],
            {
                "status": "stopped_persistent_cmr_429",
                "completed_groups": sum(
                    (cache_root / item["group_id"] / "manifest.json").exists()
                    for item in plan["groups"]
                ),
                "request_metrics": {
                    "request_count": exc.metrics.request_count,
                    "http_429_count": exc.metrics.http_429_count,
                    "retry_count": exc.metrics.retry_count,
                    "backoff_seconds": exc.metrics.backoff_seconds,
                },
            },
        )
        raise SystemExit("NASA CMR RATE LIMIT BLOCKER: partial pages preserved") from None

    completed = sum(
        (cache_root / item["group_id"] / "manifest.json").exists()
        for item in plan["groups"]
    )
    if completed != len(plan["groups"]) or args.cache_only:
        print(json.dumps({"cached_groups": completed, "total_groups": len(plan["groups"])}))
        return

    state = connect(ROOT / config["state"]["database"])
    materialized_rows = materialized_associations = 0
    for group in plan["groups"]:
        manifest = json.loads(
            (cache_root / group["group_id"] / "manifest.json").read_text(encoding="utf-8")
        )
        rows = population[
            (population.year == int(group["target_year"]))
            & (population.spatial_group == str(group["spatial_group"]))
        ].copy()
        row_count, associations = materialize_group(state, group, rows, manifest["records"], contract)
        materialized_rows += row_count
        materialized_associations += associations
        print(
            f"step6_candidates_materialized={group['group_id']} rows={row_count} associations={associations}",
            flush=True,
        )
    counts = state_counts(state)
    materialized_group_count = state.execute("SELECT count(*) FROM materialized_groups").fetchone()[0]
    state.close()
    summary = {
        "status": "complete" if materialized_group_count == len(plan["groups"]) else "partial",
        "completed_groups": completed,
        "materialized_groups": materialized_group_count,
        "total_groups": len(plan["groups"]),
        "materialized_rows": materialized_rows,
        "row_candidate_associations": materialized_associations,
        "state_counts": counts,
        "run_metrics": metrics_to_dict(metrics),
    }
    atomic_json(ROOT / config["catalog"]["grouped_metrics_output"], summary)
    atomic_json(access_metrics_path, {
        "status": summary["status"], "completed_groups": completed,
        "total_groups": len(plan["groups"]),
        "cumulative_metrics": metrics_to_dict(metrics),
    })
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
