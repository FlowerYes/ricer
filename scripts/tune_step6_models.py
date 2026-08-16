#!/usr/bin/env python3
"""Tune matched Models A/B/C on TRAIN/VALIDATION only, then freeze them."""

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
from sklearn.metrics import average_precision_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import (  # noqa: E402
    TABULAR_FEATURES,
    build_preprocessor,
    calibration_bins,
    file_sha256,
    load_embeddings,
    load_tabular,
    probability_metrics,
    select_f1_threshold,
    threshold_metrics,
)


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def trials() -> list[dict[str, Any]]:
    values = [
        (3, .03, 1, 1.0, 1.0, 0.0, 1.0),
        (3, .06, 5, .8, .8, 0.0, 1.0),
        (3, .10, 10, .8, .7, .1, 5.0),
        (5, .03, 1, .8, 1.0, 0.0, 5.0),
        (5, .06, 5, 1.0, .8, .1, 1.0),
        (5, .10, 10, .8, .7, 0.0, 5.0),
        (7, .03, 1, .8, .8, .1, 5.0),
        (7, .06, 5, 1.0, .7, 0.0, 1.0),
        (7, .10, 10, .8, 1.0, .1, 5.0),
        (4, .04, 3, .9, .9, .0, 2.0),
        (6, .05, 8, .9, .75, .05, 3.0),
        (8, .03, 12, .8, .8, .1, 8.0),
    ]
    return [dict(
        n_estimators=1500, max_depth=depth, learning_rate=rate,
        min_child_weight=child, subsample=subsample, colsample_bytree=columns,
        reg_alpha=alpha, reg_lambda=regularization,
    ) for depth, rate, child, subsample, columns, alpha, regularization in values]


def model_matrix(
    model: str, tabular: np.ndarray, embedding: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    if model == "A":
        return tabular, []
    if model == "B":
        return embedding, [f"prithvi_{index:03d}" for index in range(192)]
    if model == "C":
        return np.concatenate([tabular, embedding], axis=1), []
    raise ValueError(model)


def main() -> None:
    config = load_yaml(ROOT / "configs/step6_matched_benchmark.yaml")
    if (ROOT / "artifacts/step6/final_models_freeze.json").exists():
        raise SystemExit("STOP: Step 6 model configurations are already frozen")
    freeze_path = ROOT / "artifacts/step6/cohort_freeze.json"
    if not freeze_path.exists():
        raise SystemExit("STOP: matched cohort has not passed the pre-model freeze gate")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "matched_cohort_frozen_pre_modeling" or freeze.get("test_performance_inspected") is not False:
        raise SystemExit("STOP: invalid matched-cohort freeze state")
    development = pd.read_parquet(ROOT / config["outputs"]["development_cohort"])
    eligible = (
        development.eo_eligible
        if development.eo_eligible.dtype == bool else development.eo_eligible.eq("True")
    )
    development = development[eligible].sort_values("source_row_id")
    if set(development.split) != {"train", "validation"} or (development.split == "test").any():
        raise AssertionError("TEST rows entered Step 6 model selection")
    train = development[development.split == "train"].copy()
    validation = development[development.split == "validation"].copy()

    tabular = load_tabular(ROOT / config["source_parquet"], development.source_row_id)
    embedding = load_embeddings(ROOT / config["outputs"]["embeddings"], development.source_row_id)
    development = development.merge(tabular, on="source_row_id", validate="one_to_one")
    development = development.merge(embedding, on="source_row_id", validate="one_to_one")
    train = development[development.split == "train"].sort_values("source_row_id")
    validation = development[development.split == "validation"].sort_values("source_row_id")

    preprocessor = build_preprocessor()
    x_train_tab = np.asarray(preprocessor.fit_transform(train[list(TABULAR_FEATURES)]), dtype=np.float32)
    x_validation_tab = np.asarray(preprocessor.transform(validation[list(TABULAR_FEATURES)]), dtype=np.float32)
    tabular_names = list(preprocessor.get_feature_names_out())
    x_train_embedding = np.stack(train.embedding).astype(np.float32)
    x_validation_embedding = np.stack(validation.embedding).astype(np.float32)
    y_train = train.is_fire.to_numpy(dtype=np.int8)
    y_validation = validation.is_fire.to_numpy(dtype=np.int8)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    output_root = ROOT / "artifacts/step6"
    model_root = output_root / "models"
    calibration_root = output_root / "calibration"
    model_root.mkdir(parents=True, exist_ok=True)
    calibration_root.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, output_root / "tabular_preprocessor.joblib")
    trial_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    prediction = validation[[
        "source_row_id", "split", "is_fire", "year", "season", "spatial_group",
        "sensor_era", "sensor_composition"
    ]].copy()
    final: dict[str, Any] = {}
    seed = int(config["random_seed"])

    for model in ["A", "B", "C"]:
        x_train, generated_names = model_matrix(model, x_train_tab, x_train_embedding)
        x_valid, _ = model_matrix(model, x_validation_tab, x_validation_embedding)
        feature_names = (
            tabular_names if model == "A" else generated_names if model == "B"
            else tabular_names + [f"prithvi_{index:03d}" for index in range(192)]
        )
        dtrain = xgb.DMatrix(x_train, label=y_train, feature_names=feature_names)
        dvalid = xgb.DMatrix(x_valid, label=y_validation, feature_names=feature_names)
        best_candidate: tuple[tuple[float, float, int], Any, np.ndarray, dict[str, Any], dict[str, Any]] | None = None
        for trial_index, search in enumerate(trials()):
            parameters = {
                "objective": "binary:logistic", "eval_metric": ["logloss", "aucpr"],
                "tree_method": "hist", "device": "cuda", "seed": seed,
                "scale_pos_weight": scale_pos_weight,
                **{key: value for key, value in search.items() if key != "n_estimators"},
            }
            history: dict[str, Any] = {}
            booster = xgb.train(
                parameters, dtrain, num_boost_round=int(search["n_estimators"]),
                evals=[(dtrain, "train"), (dvalid, "validation")],
                early_stopping_rounds=75, evals_result=history, verbose_eval=False,
            )
            best_iteration = int(booster.best_iteration)
            probability = booster.predict(dvalid, iteration_range=(0, best_iteration + 1))
            ap = float(average_precision_score(y_validation, probability))
            row = {
                "model": model, "trial": trial_index, **search,
                "best_iteration": best_iteration,
                "validation_pr_auc": ap,
                "validation_aucpr_monitor": float(booster.best_score),
                "validation_logloss": float(history["validation"]["logloss"][best_iteration]),
                "training_logloss": float(history["train"]["logloss"][best_iteration]),
                "random_seed": seed, "scale_pos_weight": scale_pos_weight,
            }
            trial_rows.append(row)
            ranking = (ap, -row["validation_logloss"], -trial_index)
            if best_candidate is None or ranking > best_candidate[0]:
                best_candidate = (ranking, booster, probability, row, parameters)
        if best_candidate is None:
            raise RuntimeError(f"No completed XGBoost trial for Model {model}")
        _, booster, probability, best_row, parameters = best_candidate
        booster.save_model(model_root / f"model_{model.lower()}.json")
        threshold = select_f1_threshold(y_validation, probability)
        prediction[f"prob_model_{model.lower()}"] = probability
        prediction[f"pred_model_{model.lower()}"] = (probability >= threshold).astype(np.int8)
        probability_result = probability_metrics(y_validation, probability)
        for threshold_name, value in [("0.5", 0.5), ("validation_f1", threshold)]:
            metric_rows.append({
                "model": model, "threshold_rule": threshold_name,
                **probability_result, **threshold_metrics(y_validation, probability, value),
                "rows": len(y_validation), "positives": int(y_validation.sum()),
                "negatives": int((y_validation == 0).sum()),
                "prevalence": float(y_validation.mean()),
            })
        calibration_bins(y_validation, probability).assign(model=model).to_csv(
            calibration_root / f"validation_model_{model.lower()}.csv", index=False
        )
        final[model] = {
            "representation": (
                "approved_tabular" if model == "A" else "frozen_prithvi_192d" if model == "B"
                else "approved_tabular_plus_frozen_prithvi_192d"
            ),
            "xgboost_version": xgb.__version__,
            "random_seed": seed,
            "class_weight_policy": "TRAIN matched negatives / positives",
            "scale_pos_weight": scale_pos_weight,
            "eo_contract_version": 1,
            "feature_names": feature_names,
            "hyperparameters": parameters,
            "num_boost_round_cap": int(best_row["n_estimators"]),
            "best_iteration": int(best_row["best_iteration"]),
            "decision_threshold": threshold,
            "primary_validation_metric": "average_precision",
            "validation_pr_auc": probability_result["pr_auc"],
            "model_path": str((model_root / f"model_{model.lower()}.json").relative_to(ROOT)),
        }

    pd.DataFrame(trial_rows).to_csv(ROOT / config["outputs"]["xgb_trials"], index=False)
    pd.DataFrame(metric_rows).to_csv(ROOT / config["outputs"]["validation_metrics"], index=False)
    prediction.to_parquet(output_root / "predictions_validation.parquet", index=False, compression="zstd")
    final_config = {
        "status": "frozen_before_test_evaluation",
        "created_from_test_performance": False,
        "xgboost_version": xgb.__version__,
        "random_seed": seed,
        "class_weight_policy": "scale_pos_weight = matched TRAIN negatives / positives",
        "scale_pos_weight": scale_pos_weight,
        "early_stopping_rounds": 75,
        "selection_metric": "validation average precision",
        "tabular_source_features": list(TABULAR_FEATURES),
        "tabular_transformed_features": tabular_names,
        "preprocessor_path": "artifacts/step6/tabular_preprocessor.joblib",
        "train_cohort_hash": freeze["cohort_hashes"]["train"],
        "validation_cohort_hash": freeze["cohort_hashes"]["validation"],
        "test_cohort_hash": freeze["cohort_hashes"]["test"],
        "embedding_artifact_hash": freeze["embedding_artifact_sha256"],
        "development_cohort_hash": freeze["development_cohort_sha256"],
        "eo_contract_version": 1,
        "models": final,
    }
    final_path = ROOT / config["outputs"]["final_models"]
    temporary_final = final_path.with_suffix(final_path.suffix + ".tmp")
    temporary_final.write_text(yaml.safe_dump(final_config, sort_keys=False), encoding="utf-8")
    temporary_final.replace(final_path)
    atomic_json(output_root / "final_models_freeze.json", {
        "status": "frozen_before_test_evaluation",
        "final_models_sha256": file_sha256(final_path),
        "test_evaluated": False,
    })
    print(json.dumps({
        "status": "frozen_before_test_evaluation",
        "train_rows": len(train), "validation_rows": len(validation),
        "models": {name: {"validation_pr_auc": value["validation_pr_auc"], "threshold": value["decision_threshold"]}
                   for name, value in final.items()},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
