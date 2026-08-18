#!/usr/bin/env python3
"""Finalize small v2 projection metadata after bounded validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json  # noqa: E402


def main() -> None:
    projection_path = ROOT / "artifacts/step6/v2_population_projection.json"
    embedding_path = ROOT / "artifacts/step6/v1_vs_v2_embedding_summary.json"
    benchmark_path = ROOT / "artifacts/step6/v2_end_to_end_benchmark.json"
    contract_path = ROOT / "configs/eo_contract_v2.yaml"
    projection = json.loads(projection_path.read_text())
    embeddings = json.loads(embedding_path.read_text())
    benchmark = json.loads(benchmark_path.read_text())
    contract = yaml.safe_load(contract_path.read_text())
    best = max(
        benchmark["configurations"],
        key=lambda row: float(row["rows_per_hour"]),
    )
    eligible = int(projection["v2_population"]["eligible_rows"])
    bytes_per_eligible_row = float(best["bytes_transferred_approximate"]) / int(best["rows_completed"])
    projection["complete_row_benchmark"] = benchmark
    projection["representation_comparison"] = embeddings
    projection["v2_population"]["complete_row_observed_bytes_per_eligible_row"] = bytes_per_eligible_row
    projection["v2_population"]["complete_row_projected_bytes"] = bytes_per_eligible_row * eligible
    projection["v2_population"]["best_complete_row_rows_per_hour"] = float(best["rows_per_hour"])
    projection["v2_population"]["projected_runtime_hours"] = eligible / float(best["rows_per_hour"])
    projection["decision"] = "V2 APPROVED FOR 2020+ POPULATION"
    projection["contract"] = str(contract_path.relative_to(ROOT))
    projection["contract_version"] = int(contract["contract_version"])
    projection["population_launched"] = False
    projection["model_training_started"] = False
    atomic_json(projection_path, projection)
    print(json.dumps({"decision": projection["decision"], "eligible": eligible}, sort_keys=True))


if __name__ == "__main__":
    main()
