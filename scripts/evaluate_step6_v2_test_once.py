#!/usr/bin/env python3
"""Evaluate frozen matched v2 A/B/C models exactly once on TEST."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.metrics import precision_recall_curve, roc_curve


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


def cohort_hash(frame: pd.DataFrame) -> str:
    payload = "\n".join(map(str, frame.source_row_id.sort_values().astype(int))).encode()
    return hashlib.sha256(payload).hexdigest()


def safe_probability_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    if len(y) < 2 or len(np.unique(y)) < 2:
        return {"pr_auc": float("nan"), "roc_auc": float("nan"), "log_loss": float("nan"), "brier_score": float("nan")}
    return probability_metrics(y, probability)


def grouped_bootstrap(
    frame: pd.DataFrame, replicates: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = sorted(frame.spatial_group.astype(str).unique())
    if len(groups) < 2:
        raise RuntimeError("Paired spatial bootstrap requires at least two TEST groups")
    parts = {value: frame[frame.spatial_group.astype(str) == value] for value in groups}
    rng = np.random.default_rng(seed)
    records = []
    for replicate in range(replicates):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        boot = pd.concat([parts[value] for value in sampled], ignore_index=True)
        y = boot.is_fire.to_numpy(dtype=np.int8)
        if len(np.unique(y)) < 2:
            continue
        for model in ["A", "B", "C"]:
            metrics = probability_metrics(y, boot[f"prob_{model}"].to_numpy(dtype=float))
            records.append({"replicate": replicate, "model": model, "pr_auc": metrics["pr_auc"], "roc_auc": metrics["roc_auc"]})
    distribution = pd.DataFrame(records)
    pivot_pr = distribution.pivot(index="replicate", columns="model", values="pr_auc").dropna()
    pivot_roc = distribution.pivot(index="replicate", columns="model", values="roc_auc").dropna()
    observed_y = frame.is_fire.to_numpy(dtype=np.int8)
    observed = {
        model: probability_metrics(observed_y, frame[f"prob_{model}"].to_numpy(dtype=float))
        for model in ["A", "B", "C"]
    }
    rows = []
    for metric, pivot in [("pr_auc", pivot_pr), ("roc_auc", pivot_roc)]:
        for model in ["A", "B", "C"]:
            values = pivot[model].to_numpy()
            rows.append({
                "metric": metric, "comparison": model, "estimate_type": "model",
                "observed": observed[model][metric],
                "ci_lower": float(np.quantile(values, .025)),
                "ci_upper": float(np.quantile(values, .975)),
                "valid_replicates": len(values),
                "bootstrap_groups": len(groups),
            })
        for left, right in [("B", "A"), ("C", "A"), ("C", "B")]:
            values = (pivot[left] - pivot[right]).to_numpy()
            rows.append({
                "metric": metric, "comparison": f"{left}-{right}",
                "estimate_type": "paired_difference",
                "observed": observed[left][metric] - observed[right][metric],
                "ci_lower": float(np.quantile(values, .025)),
                "ci_upper": float(np.quantile(values, .975)),
                "valid_replicates": len(values),
                "bootstrap_groups": len(groups),
            })
    return pd.DataFrame(rows), distribution


def robustness(frame: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    rows = []
    for grouping in ["year", "spatial_group", "sensor_composition"]:
        for value, part in frame.groupby(grouping, dropna=False, sort=True):
            y = part.is_fire.to_numpy(dtype=np.int8)
            warning = (
                "unstable_small_or_single_class"
                if len(part) < 100 or int(y.sum()) < 20 or int((y == 0).sum()) < 20
                else ""
            )
            for model in ["A", "B", "C"]:
                probability = part[f"prob_{model}"].to_numpy(dtype=float)
                metrics = safe_probability_metrics(y, probability)
                thresholded = threshold_metrics(y, probability, thresholds[model])
                rows.append({
                    "grouping": grouping, "group": str(value), "model": model,
                    "rows": len(part), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
                    "prevalence": float(y.mean()), "warning": warning,
                    **metrics,
                    "balanced_accuracy": thresholded["balanced_accuracy"],
                    "precision": thresholded["precision"], "recall": thresholded["recall"],
                    "f1": thresholded["f1"], "specificity": thresholded["specificity"],
                })
    return pd.DataFrame(rows)


def feature_importance(booster: xgb.Booster, model: str) -> pd.DataFrame:
    scores = booster.get_score(importance_type="total_gain")
    total = float(sum(scores.values()))
    return pd.DataFrame([
        {
            "model": model,
            "feature": feature,
            "feature_family": "prithvi_embedding" if feature.startswith("prithvi_") else "approved_tabular",
            "total_gain": float(scores.get(feature, 0.0)),
            "normalized_gain": float(scores.get(feature, 0.0)) / total if total else 0.0,
        }
        for feature in (booster.feature_names or [])
    ])


def figures(
    frame: pd.DataFrame,
    paired: pd.DataFrame,
    calibration: pd.DataFrame,
    output: Path,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    y = frame.is_fire.to_numpy(dtype=np.int8)
    colors = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"}
    fig, axis = plt.subplots(figsize=(6.4, 4.8))
    for model in ["A", "B", "C"]:
        precision, recall, _ = precision_recall_curve(y, frame[f"prob_{model}"])
        ap = probability_metrics(y, frame[f"prob_{model}"].to_numpy())["pr_auc"]
        axis.plot(recall, precision, label=f"{model} (AP={ap:.3f})", color=colors[model])
    axis.set(xlabel="Recall", ylabel="Precision", title="Matched TEST precision–recall")
    axis.legend(); axis.grid(alpha=.25); fig.tight_layout()
    fig.savefig(output / "test_pr_curve.png", dpi=200); plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.4, 4.8))
    for model in ["A", "B", "C"]:
        fpr, tpr, _ = roc_curve(y, frame[f"prob_{model}"])
        auc = probability_metrics(y, frame[f"prob_{model}"].to_numpy())["roc_auc"]
        axis.plot(fpr, tpr, label=f"{model} (AUC={auc:.3f})", color=colors[model])
    axis.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    axis.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Matched TEST ROC")
    axis.legend(); axis.grid(alpha=.25); fig.tight_layout()
    fig.savefig(output / "test_roc_curve.png", dpi=200); plt.close(fig)

    model_ci = paired[(paired.metric == "pr_auc") & (paired.estimate_type == "model")].set_index("comparison")
    values = [float(model_ci.loc[m, "observed"]) for m in ["A", "B", "C"]]
    lower = [values[i] - float(model_ci.loc[m, "ci_lower"]) for i, m in enumerate(["A", "B", "C"])]
    upper = [float(model_ci.loc[m, "ci_upper"]) - values[i] for i, m in enumerate(["A", "B", "C"])]
    fig, axis = plt.subplots(figsize=(6.4, 4.8))
    axis.bar(["A Tabular", "B Prithvi", "C Fusion"], values, color=[colors[m] for m in ["A", "B", "C"]], yerr=[lower, upper], capsize=5)
    axis.set(ylabel="Average precision", title="Matched TEST PR-AUC with grouped-bootstrap 95% CI")
    axis.grid(axis="y", alpha=.25); fig.tight_layout()
    fig.savefig(output / "test_pr_auc_ci.png", dpi=200); plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.4, 4.8))
    for model in ["A", "B", "C"]:
        part = calibration[(calibration.model == model) & calibration["count"].gt(0)]
        axis.plot(part.mean_probability, part.observed_rate, marker="o", label=model, color=colors[model])
    axis.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    axis.set(xlabel="Mean predicted probability", ylabel="Observed prevalence", title="Matched TEST calibration")
    axis.legend(); axis.grid(alpha=.25); fig.tight_layout()
    fig.savefig(output / "test_calibration.png", dpi=200); plt.close(fig)


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/step6_model_benchmark.yaml").read_text())
    output = config["outputs"]
    marker_path = ROOT / output["test_marker"]
    if marker_path.exists():
        raise SystemExit("STOP: frozen matched TEST evaluation already completed")
    final_path = ROOT / output["final_models"]
    freeze_path = ROOT / output["final_models_freeze"]
    if not final_path.exists() or not freeze_path.exists():
        raise SystemExit("STOP: final A/B/C configurations have not been frozen")
    final = yaml.safe_load(final_path.read_text())
    freeze = json.loads(freeze_path.read_text())
    expected_freeze = {
        "status": "frozen_before_test_evaluation",
        "final_models_sha256": file_sha256(final_path),
        "test_evaluated": False,
        "created_from_test_performance": False,
    }
    if freeze != expected_freeze or final.get("status") != "frozen_before_test_evaluation":
        raise SystemExit("STOP: final configuration hash gate failed")
    if final.get("created_from_test_performance") is not False or final.get("test_labels_loaded_during_tuning") is not False:
        raise SystemExit("STOP: final configuration violates TEST isolation")

    cohort = pd.read_csv(ROOT / output["matched_cohort"])
    test = cohort[cohort.split == "test"].sort_values("source_row_id").copy()
    if test.empty or cohort_hash(test) != final["test_cohort_hash"]:
        raise SystemExit("STOP: frozen TEST row identity mismatch")
    tabular = load_tabular(ROOT / config["source_parquet"], test.source_row_id)
    embeddings = load_embeddings(ROOT / config["bounded_embeddings"], test.source_row_id)
    test = test.drop(columns=[name for name in TABULAR_FEATURES if name in test.columns])
    test = test.merge(tabular, on="source_row_id", validate="one_to_one")
    test = test.merge(embeddings, on="source_row_id", validate="one_to_one")
    preprocessor = joblib.load(ROOT / final["preprocessor_path"])
    x_tabular = np.asarray(preprocessor.transform(test[list(TABULAR_FEATURES)]), dtype=np.float32)
    x_eo = np.stack(test.embedding).astype(np.float32)
    matrices = {"A": x_tabular, "B": x_eo, "C": np.concatenate([x_tabular, x_eo], axis=1)}
    y = test.is_fire.to_numpy(dtype=np.int8)
    predictions = test[["source_row_id", "is_fire", "split", "year", "spatial_group", "sensor_composition"]].copy()
    metrics = []
    importance_frames = []
    thresholds = {}
    for model in ["A", "B", "C"]:
        model_config = final["models"][model]
        booster = xgb.Booster()
        booster.load_model(ROOT / model_config["model_path"])
        if file_sha256(ROOT / model_config["model_path"]) != model_config["model_sha256"]:
            raise RuntimeError(f"Frozen Model {model} hash changed")
        matrix = xgb.DMatrix(matrices[model], feature_names=list(model_config["feature_names"]))
        probability = booster.predict(matrix, iteration_range=(0, int(model_config["best_iteration"]) + 1))
        threshold = float(model_config["validation_selected_threshold"])
        thresholds[model] = threshold
        predictions[f"prob_{model}"] = probability
        predictions[f"pred_{model}_05"] = (probability >= .5).astype(np.int8)
        predictions[f"pred_{model}_frozen"] = (probability >= threshold).astype(np.int8)
        common = probability_metrics(y, probability)
        for rule, value in [("0.5", .5), ("validation_f1", threshold)]:
            metrics.append({
                "model": model, "threshold_rule": rule, **common,
                **threshold_metrics(y, probability, value),
                "rows": len(y), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
                "prevalence": float(y.mean()),
            })
        if model in {"A", "C"}:
            importance_frames.append(feature_importance(booster, model))

    paired, distribution = grouped_bootstrap(
        predictions, int(config["bootstrap"]["replicates"]), int(config["random_seed"])
    )
    robust = robustness(predictions, thresholds)
    importance = pd.concat(importance_frames, ignore_index=True)
    aggregate = (
        importance.groupby(["model", "feature_family"], as_index=False)
        .agg(total_gain=("total_gain", "sum"), normalized_gain=("normalized_gain", "sum"))
    )
    calibration = pd.concat([
        calibration_bins(y, predictions[f"prob_{model}"].to_numpy()).assign(model=model)
        for model in ["A", "B", "C"]
    ], ignore_index=True)
    figures(predictions, paired, calibration, ROOT / output["figures_directory"])

    artifacts: dict[str, pd.DataFrame] = {
        output["test_metrics"]: pd.DataFrame(metrics),
        output["paired_differences"]: paired,
        output["robustness"]: robust,
        output["feature_importance"]: importance,
        output["aggregate_importance"]: aggregate,
        output["calibration"]: calibration,
        output["confusion_matrices"]: pd.DataFrame(metrics)[[
            "model", "threshold_rule", "threshold", "tn", "fp", "fn", "tp"
        ]],
    }
    written = []
    for relative, frame in artifacts.items():
        path = ROOT / relative
        temporary = path.with_suffix(path.suffix + ".tmp")
        frame.to_csv(temporary, index=False)
        temporary.replace(path)
        written.append(relative)
    for relative, frame in [
        (output["test_predictions"], predictions),
        (output["bootstrap_distribution"], distribution),
    ]:
        path = ROOT / relative
        temporary = path.with_suffix(path.suffix + ".tmp")
        frame.to_parquet(temporary, index=False, compression="zstd")
        temporary.replace(path)
        written.append(relative)
    c_share = float(
        aggregate[(aggregate.model == "C") & (aggregate.feature_family == "prithvi_embedding")]
        .normalized_gain.iloc[0]
    )
    summary = {
        "test_rows": len(test), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
        "prevalence": float(y.mean()),
        "models": {
            model: probability_metrics(y, predictions[f"prob_{model}"].to_numpy())
            for model in ["A", "B", "C"]
        },
        "paired": paired[paired.estimate_type == "paired_difference"].to_dict("records"),
        "model_c_eo_aggregate_importance_share": c_share,
        "bootstrap_method": "paired spatial-group resampling",
        "bootstrap_test_groups": int(test.spatial_group.nunique()),
        "contains_credentials": False, "contains_signed_urls": False,
    }
    atomic_json(ROOT / output["result_summary"], summary)
    written.append(output["result_summary"])
    atomic_json(marker_path, {
        "status": "one_time_frozen_test_evaluation_complete",
        "final_models_sha256": file_sha256(final_path),
        "test_cohort_hash": cohort_hash(test),
        "test_rows": len(test),
        "artifacts": {relative: file_sha256(ROOT / relative) for relative in written},
    })
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
