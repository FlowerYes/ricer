#!/usr/bin/env python3
"""Freeze the exact v2 matched modeling cohort before any model tuning."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import TABULAR_FEATURES, file_sha256, load_tabular  # noqa: E402


def cohort_hash(frame: pd.DataFrame) -> str:
    payload = "\n".join(map(str, frame.source_row_id.sort_values().astype(int))).encode()
    return hashlib.sha256(payload).hexdigest()


def eligible(series: pd.Series) -> pd.Series:
    return series if series.dtype == bool else series.astype(str).str.lower().eq("true")


def feature_manifest(config: dict[str, Any]) -> dict[str, Any]:
    policy_path = ROOT / config["feature_policy"]
    policy = yaml.safe_load(policy_path.read_text())
    approved = sorted(
        name for name, value in policy["per_feature"].items()
        if value["policy"] in {"ALLOWED_DYNAMIC", "ALLOWED_STATIC"}
    )
    if approved != sorted(TABULAR_FEATURES):
        raise RuntimeError("Modeling feature list differs from approved feature policy")
    return {
        "policy_version": int(policy["policy_version"]),
        "feature_policy_sha256": file_sha256(policy_path),
        "approved_source_features": list(TABULAR_FEATURES),
        "categorical": ["season", "day_of_week", "month"],
        "binary": ["is_holiday", "is_weekend"],
        "numeric_imputation": "TRAIN-only median",
        "categorical_imputation": "TRAIN-only most frequent",
        "categorical_encoding": "TRAIN-only one-hot; unknown categories ignored",
        "diagnostic_identifiers_forbidden": ["source_row_id", "spatial_group", "sensor_composition"],
        "fit_scope": "matched TRAIN only",
        "validation_scope": "transform only",
        "test_scope": "transform only after final configuration freeze",
    }


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/step6_model_benchmark.yaml").read_text())
    output = config["outputs"]
    if (ROOT / output["final_models_freeze"]).exists() or (ROOT / output["test_marker"]).exists():
        raise SystemExit("STOP: model cohort cannot change after the final-model gate")
    progress = json.loads((ROOT / config["bounded_progress"]).read_text())
    required = {
        "status": "COMPLETE", "rows_total": 20000, "rows_assessed": 20000,
        "EO_eligible": 19117, "terminally_ineligible": 883,
        "embeddings_complete": 19117, "pending": 0, "processing": 0,
        "retryable_failures": 0, "errors": 0, "throttles": 0, "fmask_requests": 0,
        "eo_contract_version": 2,
    }
    if any(progress.get(key) != value for key, value in required.items()):
        raise SystemExit("STOP: bounded v2 EO state is not at the validated terminal gate")
    eo_path = ROOT / config["eo_contract"]
    eo = yaml.safe_load(eo_path.read_text())
    if eo["contract_version"] != 2 or eo["scene_selection"]["fmask_raster_retrieval"]:
        raise SystemExit("STOP: eo_contract_v2 integrity failure")

    cohort = pd.read_csv(ROOT / config["bounded_cohort"])
    cohort = cohort[eligible(cohort.v2_t4_available)].copy()
    embeddings = pq.read_table(ROOT / config["bounded_embeddings"]).to_pandas()
    matrix = np.stack(embeddings.t4_embedding).astype(np.float32)
    if matrix.shape != (19117, 192) or not np.isfinite(matrix).all():
        raise RuntimeError("Bounded embedding artifact is not exactly 19,117 finite 192-D rows")
    if embeddings.source_row_id.nunique() != len(embeddings):
        raise RuntimeError("Duplicate source row in embedding artifact")
    cohort = cohort.merge(
        embeddings[["source_row_id", "embedding_sha256", "sensor_composition"]].rename(
            columns={"sensor_composition": "embedding_sensor_composition"}
        ),
        on="source_row_id",
        validate="one_to_one",
    )
    if len(cohort) != 19117:
        raise RuntimeError("Matched cohort does not exactly equal the complete embedding cohort")
    primary = pd.read_csv(
        ROOT / config["primary_split"],
        usecols=["source_row_id", "split", "target", "year", "station_or_spatial_group"],
    )
    checked = cohort.merge(primary, on="source_row_id", suffixes=("", "_primary"), validate="one_to_one")
    if not (checked.split == checked.split_primary).all():
        raise RuntimeError("Matched split membership changed")
    if not (checked.is_fire.astype(int) == checked.target.astype(int)).all():
        raise RuntimeError("Matched target differs from the immutable split manifest")
    if not (checked.year == checked.year_primary).all():
        raise RuntimeError("Matched year differs from the immutable split manifest")

    # This reads predictor columns only to prove every matched row has a valid,
    # reproducible imputation path; no preprocessing is fit here.
    tabular = load_tabular(ROOT / config["source_parquet"], cohort.source_row_id)
    numeric = tabular.select_dtypes(include=[np.number]).drop(columns=["source_row_id"])
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise RuntimeError("Infinite approved tabular value has no frozen preprocessing policy")

    matched = cohort[[
        "source_row_id", "split", "is_fire", "year", "spatial_group", "sensor_composition",
        "target_date", "latitude", "longitude", "embedding_sha256",
    ]].sort_values(["split", "source_row_id"]).reset_index(drop=True)
    if matched.source_row_id.nunique() != len(matched):
        raise RuntimeError("Matched cohort contains duplicate rows")
    split_sets = {
        name: set(matched.loc[matched.split == name, "source_row_id"].astype(int))
        for name in ["train", "validation", "test"]
    }
    if any(split_sets[a] & split_sets[b] for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]):
        raise RuntimeError("Matched splits overlap")

    matched_path = ROOT / output["matched_cohort"]
    development_path = ROOT / output["development_cohort"]
    matched_path.parent.mkdir(parents=True, exist_ok=True)
    matched_tmp = matched_path.with_suffix(".csv.tmp")
    development_tmp = development_path.with_suffix(".parquet.tmp")
    matched.to_csv(matched_tmp, index=False)
    matched[matched.split.isin(["train", "validation"])].to_parquet(
        development_tmp, index=False, compression="zstd"
    )
    matched_tmp.replace(matched_path)
    development_tmp.replace(development_path)
    manifest = feature_manifest(config)
    atomic_json(ROOT / output["feature_manifest"], manifest)

    summary_rows = []
    for split, group in matched.groupby("split", sort=True):
        positives = int(group.is_fire.sum())
        summary_rows.append({
            "split": split,
            "rows": len(group),
            "positives": positives,
            "negatives": len(group) - positives,
            "prevalence": positives / len(group),
            "years": sorted(int(value) for value in group.year.unique()),
            "spatial_groups": sorted(group.spatial_group.astype(str).unique()),
        })
    freeze = {
        "status": "matched_cohort_frozen_before_tuning",
        "rows": len(matched),
        "split_summary": summary_rows,
        "cohort_hashes": {name: cohort_hash(matched[matched.split == name]) for name in split_sets},
        "matched_cohort_sha256": file_sha256(matched_path),
        "development_cohort_sha256": file_sha256(development_path),
        "embedding_artifact_sha256": file_sha256(ROOT / config["bounded_embeddings"]),
        "eo_contract_version": 2,
        "eo_contract_sha256": file_sha256(eo_path),
        "feature_policy_sha256": manifest["feature_policy_sha256"],
        "feature_manifest_sha256": file_sha256(ROOT / output["feature_manifest"]),
        "test_performance_inspected": False,
        "test_rows_excluded_from_development_artifact": True,
        "contains_credentials": False,
        "contains_signed_urls": False,
    }
    atomic_json(ROOT / output["cohort_freeze"], freeze)
    print(json.dumps(freeze, sort_keys=True))


if __name__ == "__main__":
    main()
