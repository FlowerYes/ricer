#!/usr/bin/env python3
"""Build the validated full Step 5 BBox metadata cache, resumably and serially."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import requests
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.authenticated_hls import PersistentCMRRateLimit  # noqa: E402
from prithvi.grouped_cmr import (  # noqa: E402
    GroupedCatalogMetrics,
    atomic_json,
    build_bbox_discovery_plan,
    materialize_row_caches,
    metrics_to_dict,
    query_group,
)


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--max-new-groups", type=int)
    args = parser.parse_args()
    config = load_yaml(ROOT / "configs/step5_fmask_pilot.yaml")
    contract = load_yaml(ROOT / config["eo_contract"])
    if sha256(ROOT / config["source_parquet"]) != config["source_sha256"]:
        raise SystemExit("STOP: immutable source SHA-256 mismatch")
    if contract.get("contract_version") != 1 or contract.get("contract_status") != "frozen":
        raise SystemExit("STOP: frozen EO contract integrity failure")
    invalid = json.loads((ROOT / config["catalog"]["invalid_grouped_validation_output"]).read_text(encoding="utf-8"))
    repaired = json.loads(
        (ROOT / config["catalog"]["repaired_equivalence_validation_output"]).read_text(encoding="utf-8")
    )
    if invalid.get("status") != "INVALID_QUERY_SEMANTICS":
        raise SystemExit("STOP: abandoned MultiPoint cache is not marked scientifically invalid")
    if repaired.get("status") != "VALIDATED_EQUIVALENT" or repaired.get("scientific_selector_changed") is not False:
        raise SystemExit("STOP: repaired BBox transport has not passed Step 5C equivalence validation")
    sample = pd.read_csv(ROOT / config["sample"]["output"])
    if len(sample) != 480 or sample.source_row_id.nunique() != 480:
        raise SystemExit("STOP: full repaired cache is restricted to the frozen 480-row sample")
    plan = build_bbox_discovery_plan(sample, contract, config["catalog"])
    plan_path = ROOT / config["catalog"]["grouped_plan_output"]
    atomic_json(plan_path, plan)
    print(
        json.dumps(
            {
                "old_expected_requests": plan["old_per_row_expected_requests"],
                "new_expected_requests": plan["new_grouped_expected_requests"],
                "reduction_fraction": plan["estimated_request_reduction_fraction"],
                "root_groups": plan["root_group_count"],
                "transport": plan["strategy"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if args.plan_only:
        return

    cache_root = ROOT / config["catalog"]["grouped_cache_directory"]
    session = requests.Session()
    last_request_at = [0.0]
    total = GroupedCatalogMetrics()
    new_groups = 0
    try:
        for group in plan["groups"]:
            manifest = cache_root / group["group_id"] / "manifest.json"
            was_complete = manifest.exists()
            _, metrics = query_group(group, contract, config["catalog"], cache_root, session, last_request_at)
            total = total.plus(metrics)
            if not was_complete:
                new_groups += 1
            atomic_json(
                ROOT / config["catalog"]["grouped_metrics_output"],
                {
                    "status": "in_progress",
                    "completed_groups": sum((cache_root / item["group_id"] / "manifest.json").exists() for item in plan["groups"]),
                    "total_groups": len(plan["groups"]),
                    "run_metrics": metrics_to_dict(total),
                },
            )
            print(f"grouped_cmr_completed={group['group_id']}", flush=True)
            if args.max_new_groups is not None and new_groups >= args.max_new_groups:
                break
    except PersistentCMRRateLimit as exc:
        blocker = {
            "status": "stopped_persistent_grouped_cmr_429",
            "completed_groups": sum((cache_root / item["group_id"] / "manifest.json").exists() for item in plan["groups"]),
            "total_groups": len(plan["groups"]),
            "current_run_before_final_page": metrics_to_dict(total),
            "failed_page_metrics": asdict(exc.metrics),
        }
        atomic_json(ROOT / config["catalog"]["grouped_blocker_output"], blocker)
        atomic_json(
            ROOT / config["catalog"]["grouped_metrics_output"],
            {
                "status": "stopped_persistent_grouped_cmr_429",
                "completed_groups": blocker["completed_groups"],
                "total_groups": blocker["total_groups"],
                "successful_request_count": 0,
                "http_429_count": int(exc.metrics.http_429_count),
                "request_count": int(exc.metrics.request_count),
                "retry_count": int(exc.metrics.retry_count),
                "backoff_seconds": float(exc.metrics.backoff_seconds),
            },
        )
        raise SystemExit("NASA CMR GROUPED RATE LIMIT BLOCKER: partial metadata pages saved") from None

    completed_groups = sum((cache_root / item["group_id"] / "manifest.json").exists() for item in plan["groups"])
    summary = {
        "status": "grouped_discovery_complete" if completed_groups == len(plan["groups"]) else "grouped_discovery_partial",
        "completed_groups": completed_groups,
        "total_groups": len(plan["groups"]),
        "run_metrics": metrics_to_dict(total),
    }
    if completed_groups == len(plan["groups"]):
        summary["row_cache"] = materialize_row_caches(
            sample,
            plan,
            cache_root,
            ROOT / config["catalog"]["metadata_cache_directory"],
            contract,
        )
        expected_candidates = int(sample["s30_candidates"].sum() + sample["l30_candidates"].sum())
        actual_candidates = int(summary["row_cache"]["candidate_count_total_with_row_reuse"])
        scientifically_valid = (
            summary["row_cache"]["row_cache_count"] == 480
            and actual_candidates > 0
            and invalid.get("status") == "INVALID_QUERY_SEMANTICS"
            and repaired.get("status") == "VALIDATED_EQUIVALENT"
            and plan.get("scientific_selector_changed") is False
        )
        validation = {
            "status": "validated" if scientifically_valid else "failed_full_repaired_cache_validation",
            "sample_row_count": int(len(sample)),
            "row_cache_count": int(summary["row_cache"]["row_cache_count"]),
            "rows_with_candidates": int(summary["row_cache"]["rows_with_candidates"]),
            "step4_expected_candidate_rows_with_reuse": expected_candidates,
            "grouped_candidate_rows_with_reuse": actual_candidates,
            "invalid_cache_status_required": invalid["status"],
            "repaired_equivalence_status_required": repaired["status"],
            "scientific_selector_changed": False,
            "transport": plan["strategy"],
            "group_record_counts": {
                group["group_id"]: json.loads(
                    (cache_root / group["group_id"] / "manifest.json").read_text(encoding="utf-8")
                )["record_count"]
                for group in plan["groups"]
            },
            "scientific_interpretation": (
                "Full repaired discovery is a BBox superset followed by the validated exact local Point/[D-90,D) predicates; it may proceed to bounded Fmask retrieval."
                if scientifically_valid
                else "Full repaired metadata cache did not satisfy its bounded integrity prerequisites."
            ),
        }
        atomic_json(ROOT / config["catalog"]["grouped_validation_output"], validation)
        if validation["status"] != "validated":
            summary["status"] = "full_repaired_cache_validation_failed"
    atomic_json(ROOT / config["catalog"]["grouped_metrics_output"], summary)
    print(json.dumps(summary, sort_keys=True), flush=True)
    if summary["status"] == "full_repaired_cache_validation_failed":
        raise SystemExit("STOP: full repaired metadata cache failed bounded scientific validation")


if __name__ == "__main__":
    main()
