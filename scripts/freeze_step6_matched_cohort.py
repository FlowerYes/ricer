#!/usr/bin/env python3
"""Freeze the matched cohort only after complete EO retrieval/embedding evidence."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_state import connect, state_counts  # noqa: E402


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cohort_hash(frame: pd.DataFrame, split: str) -> str:
    identifiers = frame.loc[frame.split == split, "source_row_id"].sort_values().astype(int)
    payload = "\n".join(map(str, identifiers)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def feature_manifest(config: dict[str, Any]) -> dict[str, Any]:
    policy = load_yaml(ROOT / config["feature_policy"])
    allowed = {
        name: value for name, value in policy["per_feature"].items()
        if value["policy"] in {"ALLOWED_DYNAMIC", "ALLOWED_STATIC"}
    }
    categorical = {"season", "day_of_week", "month"}
    binary = {"is_holiday", "is_weekend"}
    features = []
    for name in sorted(allowed):
        if name in categorical:
            preprocessing = "TRAIN-only most-frequent imputation then one-hot encoding; unknown categories ignored"
            missing = "TRAIN-only most-frequent imputer"
        elif name in binary:
            preprocessing = "TRAIN-only most-frequent imputation; no scaling"
            missing = "TRAIN-only most-frequent imputer"
        else:
            preprocessing = "TRAIN-only median imputation; no scaling"
            missing = "TRAIN-only median imputer"
        features.append({
            "feature": name,
            "policy_group": allowed[name]["policy"],
            "source_dtype": "resolved_from_source_parquet_at_model_build",
            "preprocessing": preprocessing,
            "missing_value_handling": missing,
        })
    return {
        "policy_version": policy["policy_version"],
        "features": features,
        "feature_count": len(features),
        "categorical_features": sorted(categorical),
        "binary_features": sorted(binary),
        "continuous_or_ordinal_features": sorted(set(allowed) - categorical - binary),
        "fit_scope": "matched TRAIN rows only",
        "validation_application": "transform only",
        "test_application": "transform only after final model configuration freeze",
    }


def main() -> None:
    config = load_yaml(ROOT / "configs/step6_matched_benchmark.yaml")
    if (ROOT / "artifacts/step6/final_models_freeze.json").exists():
        raise SystemExit("STOP: matched cohort cannot be rewritten after model configuration freeze")
    state = connect(ROOT / config["state"]["database"])
    counts = state_counts(state)
    total = sum(counts.values())
    terminal = counts.get("terminal_ineligible", 0) + counts.get("embedding_complete", 0)
    if total != int(config["population"]["expected_rows"]) or terminal != total:
        state.close()
        raise SystemExit(
            f"STOP: Step 6 EO population is not terminal ({terminal}/{total}); model training remains forbidden"
        )
    if state.execute("SELECT count(*) FROM embeddings WHERE dimension<>192").fetchone()[0]:
        state.close()
        raise SystemExit("STOP: invalid Step 6 embedding dimension")

    rows = pd.read_sql_query(
        """SELECT source_row_id,split,target_date,latitude,longitude,year,season,
                  spatial_group,sensor_era,status,
                  terminal_reason,sensor_composition,embedding_sha256
           FROM row_state ORDER BY source_row_id""",
        state,
    )
    rows["eo_eligible"] = rows.status.eq("embedding_complete")
    split = pd.read_csv(ROOT / config["primary_split"], usecols=["source_row_id", "target"])
    split = split.rename(columns={"target": "is_fire"})
    cohort = rows.merge(split, on="source_row_id", how="left", validate="one_to_one")
    if cohort.is_fire.isna().any():
        raise ValueError("Matched cohort target join is incomplete")
    cohort = cohort[[
        "source_row_id", "split", "is_fire", "target_date", "latitude", "longitude",
        "year", "season", "spatial_group", "eo_eligible",
        "sensor_era", "sensor_composition", "terminal_reason", "embedding_sha256",
    ]]
    cohort_path = ROOT / config["outputs"]["matched_cohort"]
    cohort_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_cohort = cohort_path.with_suffix(".tmp.csv")
    cohort.to_csv(temporary_cohort, index=False)
    temporary_cohort.replace(cohort_path)
    development_path = ROOT / config["outputs"]["development_cohort"]
    temporary_development = development_path.with_suffix(".tmp.parquet")
    cohort[cohort.split.isin(["train", "validation"])].to_parquet(
        temporary_development, index=False, compression="zstd"
    )
    temporary_development.replace(development_path)

    embedding_rows = state.execute(
        """SELECT r.source_row_id,e.embedding,e.embedding_sha256
           FROM row_state r JOIN embeddings e USING(source_row_id)
           WHERE r.status='embedding_complete' ORDER BY r.source_row_id"""
    ).fetchall()
    matrix = np.stack([
        np.frombuffer(row["embedding"], dtype="<f4", count=192) for row in embedding_rows
    ])
    embedding_table = pa.table({
        "source_row_id": pa.array([int(row["source_row_id"]) for row in embedding_rows], type=pa.int64()),
        "embedding_sha256": pa.array([str(row["embedding_sha256"]) for row in embedding_rows]),
        "t4_embedding": pa.FixedSizeListArray.from_arrays(pa.array(matrix.reshape(-1)), 192),
    })
    embedding_path = ROOT / config["outputs"]["embeddings"]
    temporary_embedding = embedding_path.with_suffix(".tmp.parquet")
    pq.write_table(embedding_table, temporary_embedding, compression="zstd")
    temporary_embedding.replace(embedding_path)

    provenance = pd.read_sql_query(
        "SELECT * FROM selected_frames ORDER BY source_row_id,frame_index", state
    )
    provenance_path = ROOT / config["outputs"]["provenance"]
    temporary_provenance = provenance_path.with_suffix(".tmp.parquet")
    provenance.to_parquet(temporary_provenance, index=False, compression="zstd")
    temporary_provenance.replace(provenance_path)
    state.close()

    manifest = feature_manifest(config)
    atomic_json(ROOT / config["outputs"]["feature_manifest"], manifest)
    eligible = cohort[cohort.eo_eligible].copy()
    freeze = {
        "status": "matched_cohort_frozen_pre_modeling",
        "population_rows": len(cohort),
        "eligible_rows": len(eligible),
        "split_sizes": eligible.split.value_counts().sort_index().to_dict(),
        "cohort_hashes": {name: cohort_hash(eligible, name) for name in ["train", "validation", "test"]},
        "source_sha256": config["source_sha256"],
        "eo_contract_version": 1,
        "embedding_artifact_sha256": sha256(embedding_path),
        "provenance_artifact_sha256": sha256(provenance_path),
        "matched_cohort_sha256": sha256(cohort_path),
        "development_cohort_sha256": sha256(development_path),
        "feature_manifest_sha256": sha256(ROOT / config["outputs"]["feature_manifest"]),
        "test_performance_inspected": False,
    }
    atomic_json(ROOT / "artifacts/step6/cohort_freeze.json", freeze)
    print(json.dumps(freeze, sort_keys=True))


if __name__ == "__main__":
    main()
