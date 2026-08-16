#!/usr/bin/env python3
"""Perform the one-time frozen TEST evaluation for matched Models A/B/C."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import (  # noqa: E402
    TABULAR_FEATURES,
    calibration_bins,
    file_sha256,
    load_embeddings,
    load_tabular,
    probability_metrics,
    threshold_metrics,
)


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def eligible_mask(series: pd.Series) -> pd.Series:
    return series if series.dtype == bool else series.eq("True")


def cohort_hash(frame: pd.DataFrame) -> str:
    payload = "\n".join(map(str, frame.source_row_id.sort_values().astype(int))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def predict(booster: xgb.Booster, matrix: np.ndarray, names: list[str], iteration: int) -> np.ndarray:
    data = xgb.DMatrix(matrix, feature_names=names)
    return booster.predict(data, iteration_range=(0, iteration + 1))


def safe_probability_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    if len(np.unique(y_true)) < 2:
        return {"pr_auc": float("nan"), "roc_auc": float("nan"),
                "log_loss": float("nan"), "brier_score": float("nan")}
    return probability_metrics(y_true, probability)


def grouped_bootstrap(
    frame: pd.DataFrame, models: list[str], replicates: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = sorted(frame.spatial_group.astype(str).unique())
    if len(groups) < 2:
        raise ValueError("Grouped bootstrap requires at least two spatial groups")
    by_group = {group: frame[frame.spatial_group.astype(str) == group] for group in groups}
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for replicate in range(replicates):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        boot = pd.concat([by_group[group] for group in sampled], ignore_index=True)
        y_true = boot.is_fire.to_numpy(dtype=np.int8)
        if len(np.unique(y_true)) < 2:
            continue
        for model in models:
            result = safe_probability_metrics(y_true, boot[f"prob_model_{model.lower()}"].to_numpy())
            records.append({"replicate": replicate, "model": model,
                            "pr_auc": result["pr_auc"], "roc_auc": result["roc_auc"]})
    distribution = pd.DataFrame(records)
    if distribution.empty:
        raise ValueError("No valid grouped bootstrap replicates contained both classes")
    summaries: list[dict[str, Any]] = []
    observed_y = frame.is_fire.to_numpy(dtype=np.int8)
    observed = {
        model: safe_probability_metrics(
            observed_y, frame[f"prob_model_{model.lower()}"].to_numpy()
        )
        for model in models
    }
    for metric in ["pr_auc", "roc_auc"]:
        pivot = distribution.pivot(index="replicate", columns="model", values=metric).dropna()
        for model in models:
            values = pivot[model].to_numpy()
            summaries.append({
                "metric": metric, "comparison": model, "estimate_type": "model",
                "observed": observed[model][metric],
                "mean": float(values.mean()), "ci_lower": float(np.quantile(values, .025)),
                "ci_upper": float(np.quantile(values, .975)), "valid_replicates": len(values),
            })
        for first, second in [("B", "A"), ("C", "A"), ("C", "B")]:
            values = (pivot[first] - pivot[second]).to_numpy()
            summaries.append({
                "metric": metric, "comparison": f"{first}-{second}", "estimate_type": "paired_difference",
                "observed": observed[first][metric] - observed[second][metric],
                "mean": float(values.mean()), "ci_lower": float(np.quantile(values, .025)),
                "ci_upper": float(np.quantile(values, .975)), "valid_replicates": len(values),
            })
    return pd.DataFrame(summaries), distribution


def robustness(frame: pd.DataFrame, models: list[str], thresholds: dict[str, float]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for grouping in ["sensor_era", "year", "season", "sensor_composition", "spatial_group"]:
        for value, part in frame.groupby(grouping, dropna=False):
            y_true = part.is_fire.to_numpy(dtype=np.int8)
            for model in models:
                metrics = safe_probability_metrics(y_true, part[f"prob_model_{model.lower()}"].to_numpy())
                thresholded = threshold_metrics(
                    y_true, part[f"prob_model_{model.lower()}"].to_numpy(), thresholds[model]
                )
                rows.append({
                    "grouping": grouping, "group": str(value), "model": model,
                    "rows": len(part), "positives": int(y_true.sum()),
                    "prevalence": float(y_true.mean()), "pr_auc": metrics["pr_auc"],
                    "roc_auc": metrics["roc_auc"], "recall": thresholded["recall"],
                    "precision": thresholded["precision"], "f1": thresholded["f1"],
                })
    return pd.DataFrame(rows)


def importance(booster: xgb.Booster, model: str) -> pd.DataFrame:
    scores = booster.get_score(importance_type="gain")
    total = sum(scores.values())
    rows = []
    for feature in booster.feature_names or []:
        gain = float(scores.get(feature, 0.0))
        rows.append({
            "model": model, "feature": feature,
            "feature_family": "prithvi_embedding" if feature.startswith("prithvi_") else "approved_tabular",
            "gain": gain, "normalized_gain": gain / total if total else 0.0,
        })
    return pd.DataFrame(rows)


def main() -> None:
    config = load_yaml(ROOT / "configs/step6_matched_benchmark.yaml")
    final_path = ROOT / config["outputs"]["final_models"]
    freeze_path = ROOT / "artifacts/step6/final_models_freeze.json"
    marker_path = ROOT / "artifacts/step6/test_evaluation_complete.json"
    if marker_path.exists():
        raise SystemExit("STOP: frozen Step 6 TEST evaluation has already been completed")
    if not final_path.exists() or not freeze_path.exists():
        raise SystemExit("STOP: final model configuration has not been frozen")
    final = load_yaml(final_path)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze != {"final_models_sha256": file_sha256(final_path),
                  "status": "frozen_before_test_evaluation", "test_evaluated": False}:
        raise SystemExit("STOP: final model freeze/hash integrity check failed")
    if final.get("status") != "frozen_before_test_evaluation" or final.get("created_from_test_performance") is not False:
        raise SystemExit("STOP: final configuration is not eligible for one-time TEST evaluation")

    cohort = pd.read_csv(ROOT / config["outputs"]["matched_cohort"])
    test = cohort[(cohort.split == "test") & eligible_mask(cohort.eo_eligible)].sort_values("source_row_id").copy()
    if test.empty or cohort_hash(test) != final["test_cohort_hash"]:
        raise SystemExit("STOP: frozen TEST cohort identity mismatch")
    tabular = load_tabular(ROOT / config["source_parquet"], test.source_row_id)
    embedding = load_embeddings(ROOT / config["outputs"]["embeddings"], test.source_row_id)
    test = test.merge(tabular, on="source_row_id", validate="one_to_one")
    test = test.merge(embedding, on="source_row_id", validate="one_to_one")
    preprocessor = joblib.load(ROOT / final["preprocessor_path"])
    tabular_names = list(final["tabular_transformed_features"])
    x_tabular = np.asarray(preprocessor.transform(test[list(TABULAR_FEATURES)]), dtype=np.float32)
    x_embedding = np.stack(test.embedding).astype(np.float32)
    matrices = {"A": x_tabular, "B": x_embedding, "C": np.concatenate([x_tabular, x_embedding], axis=1)}
    y_true = test.is_fire.to_numpy(dtype=np.int8)
    predictions = test[["source_row_id", "split", "is_fire", "spatial_group", "year", "season",
                        "sensor_era", "sensor_composition"]].copy()
    metric_rows: list[dict[str, Any]] = []
    calibration_rows: list[pd.DataFrame] = []
    importance_rows: list[pd.DataFrame] = []
    models = ["A", "B", "C"]
    thresholds = {
        model: float(final["models"][model]["decision_threshold"]) for model in models
    }
    for model in models:
        model_config = final["models"][model]
        booster = xgb.Booster()
        booster.load_model(ROOT / model_config["model_path"])
        names = list(model_config["feature_names"])
        probability = predict(booster, matrices[model], names, int(model_config["best_iteration"]))
        predictions[f"prob_model_{model.lower()}"] = probability
        predictions[f"pred_model_{model.lower()}"] = (probability >= thresholds[model]).astype(np.int8)
        common = safe_probability_metrics(y_true, probability)
        for rule, threshold in [("0.5", 0.5), ("validation_f1", float(model_config["decision_threshold"]))]:
            metric_rows.append({
                "model": model, "threshold_rule": rule, **common,
                **threshold_metrics(y_true, probability, threshold),
                "rows": len(test), "positives": int(y_true.sum()),
                "negatives": int((y_true == 0).sum()), "prevalence": float(y_true.mean()),
            })
        calibration_rows.append(calibration_bins(y_true, probability).assign(model=model))
        importance_rows.append(importance(booster, model))

    paired, bootstrap_distribution = grouped_bootstrap(
        predictions, models, int(config["modeling_gate"]["grouped_bootstrap_replicates"]),
        int(config["random_seed"]),
    )
    output = config["outputs"]
    pd.DataFrame(metric_rows).to_csv(ROOT / output["test_metrics"], index=False)
    pd.DataFrame(metric_rows)[[
        "model", "threshold_rule", "threshold", "tn", "fp", "fn", "tp"
    ]].to_csv(ROOT / output["confusion_matrices"], index=False)
    paired.to_csv(ROOT / output["paired_differences"], index=False)
    predictions.to_parquet(ROOT / output["predictions_test"], index=False, compression="zstd")
    pd.concat(calibration_rows, ignore_index=True).to_csv(ROOT / output["test_calibration"], index=False)
    robustness(predictions, models, thresholds).to_csv(ROOT / output["robustness"], index=False)
    pd.concat(importance_rows, ignore_index=True).to_csv(ROOT / output["feature_importance"], index=False)
    bootstrap_distribution.to_parquet(ROOT / "artifacts/step6/grouped_bootstrap_distribution.parquet",
                                      index=False, compression="zstd")
    artifacts = [output["test_metrics"], output["paired_differences"], output["predictions_test"],
                 output["confusion_matrices"],
                 output["test_calibration"], output["robustness"], output["feature_importance"]]
    atomic_json(marker_path, {
        "status": "one_time_frozen_test_evaluation_complete",
        "final_models_sha256": file_sha256(final_path),
        "test_cohort_hash": cohort_hash(test), "test_rows": len(test),
        "artifacts": {name: file_sha256(ROOT / name) for name in artifacts},
    })
    print(json.dumps({"status": "one_time_frozen_test_evaluation_complete",
                      "test_rows": len(test), "positives": int(y_true.sum())}, sort_keys=True))


if __name__ == "__main__":
    main()
