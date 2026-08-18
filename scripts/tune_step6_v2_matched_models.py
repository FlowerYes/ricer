#!/usr/bin/env python3
"""Tune A/B/C on matched TRAIN/VALIDATION only and freeze before TEST."""

from __future__ import annotations

import json
import platform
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
    file_sha256,
    load_embeddings,
    load_tabular,
    probability_metrics,
    select_f1_threshold,
    threshold_metrics,
)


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
    return [
        {
            "n_estimators": 1500, "max_depth": depth, "learning_rate": rate,
            "min_child_weight": child, "subsample": subsample,
            "colsample_bytree": columns, "reg_alpha": alpha, "reg_lambda": regularization,
        }
        for depth, rate, child, subsample, columns, alpha, regularization in values
    ]


def backend(seed: int) -> tuple[str, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(128, 8)).astype(np.float32)
    label = (matrix[:, 0] > 0).astype(np.int8)
    data = xgb.DMatrix(matrix, label=label)
    try:
        xgb.train(
            {"objective": "binary:logistic", "tree_method": "hist", "device": "cuda", "seed": seed},
            data,
            num_boost_round=2,
            verbose_eval=False,
        )
        return "cuda", {"tree_method": "hist", "device": "cuda"}
    except Exception:
        return "cpu", {"tree_method": "hist", "device": "cpu", "nthread": 16}


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/step6_model_benchmark.yaml").read_text())
    output = config["outputs"]
    final_path = ROOT / output["final_models"]
    freeze_marker = ROOT / output["final_models_freeze"]
    if freeze_marker.exists() or (ROOT / output["test_marker"]).exists():
        raise SystemExit("STOP: final model configuration is already frozen")
    cohort_freeze = json.loads((ROOT / output["cohort_freeze"]).read_text())
    if (
        cohort_freeze.get("status") != "matched_cohort_frozen_before_tuning"
        or cohort_freeze.get("test_performance_inspected") is not False
        or cohort_freeze.get("eo_contract_version") != 2
    ):
        raise SystemExit("STOP: invalid matched cohort tuning gate")
    development = pd.read_parquet(ROOT / output["development_cohort"])
    if set(development.split) != {"train", "validation"} or (development.split == "test").any():
        raise RuntimeError("TEST rows entered the model-development artifact")
    train_ids = set(development.loc[development.split == "train", "source_row_id"].astype(int))
    validation_ids = set(development.loc[development.split == "validation", "source_row_id"].astype(int))
    if train_ids & validation_ids:
        raise RuntimeError("TRAIN and VALIDATION overlap")

    tabular = load_tabular(ROOT / config["source_parquet"], development.source_row_id)
    embeddings = load_embeddings(ROOT / config["bounded_embeddings"], development.source_row_id)
    development = development.drop(
        columns=[name for name in TABULAR_FEATURES if name in development.columns]
    )
    development = development.merge(tabular, on="source_row_id", validate="one_to_one")
    development = development.merge(embeddings, on="source_row_id", validate="one_to_one")
    train = development[development.split == "train"].sort_values("source_row_id")
    validation = development[development.split == "validation"].sort_values("source_row_id")
    preprocessor = build_preprocessor()
    x_train_tab = np.asarray(preprocessor.fit_transform(train[list(TABULAR_FEATURES)]), dtype=np.float32)
    x_valid_tab = np.asarray(preprocessor.transform(validation[list(TABULAR_FEATURES)]), dtype=np.float32)
    tabular_names = list(preprocessor.get_feature_names_out())
    x_train_eo = np.stack(train.embedding).astype(np.float32)
    x_valid_eo = np.stack(validation.embedding).astype(np.float32)
    y_train = train.is_fire.to_numpy(dtype=np.int8)
    y_valid = validation.is_fire.to_numpy(dtype=np.int8)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    seed = int(config["random_seed"])
    backend_name, backend_parameters = backend(seed)

    root = ROOT / output["root"]
    models_root = ROOT / output["models_directory"]
    root.mkdir(parents=True, exist_ok=True)
    models_root.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, ROOT / output["preprocessor"])
    eo_names = [f"prithvi_{index:03d}" for index in range(192)]
    matrices = {
        "A": (x_train_tab, x_valid_tab, tabular_names),
        "B": (x_train_eo, x_valid_eo, eo_names),
        "C": (
            np.concatenate([x_train_tab, x_train_eo], axis=1),
            np.concatenate([x_valid_tab, x_valid_eo], axis=1),
            tabular_names + eo_names,
        ),
    }
    trial_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    predictions = validation[[
        "source_row_id", "is_fire", "split", "year", "spatial_group", "sensor_composition"
    ]].copy()
    final_models: dict[str, Any] = {}
    for model_name in ["A", "B", "C"]:
        x_train, x_valid, feature_names = matrices[model_name]
        dtrain = xgb.DMatrix(x_train, label=y_train, feature_names=feature_names)
        dvalid = xgb.DMatrix(x_valid, label=y_valid, feature_names=feature_names)
        best = None
        for trial_index, search in enumerate(trials()):
            parameters = {
                "objective": "binary:logistic",
                "eval_metric": ["logloss", "aucpr"],
                "seed": seed,
                "scale_pos_weight": scale_pos_weight,
                **backend_parameters,
                **{key: value for key, value in search.items() if key != "n_estimators"},
            }
            history: dict[str, Any] = {}
            booster = xgb.train(
                parameters,
                dtrain,
                num_boost_round=int(search["n_estimators"]),
                evals=[(dtrain, "train"), (dvalid, "validation")],
                early_stopping_rounds=int(config["models"]["early_stopping_rounds"]),
                evals_result=history,
                verbose_eval=False,
            )
            iteration = int(booster.best_iteration)
            probability = booster.predict(dvalid, iteration_range=(0, iteration + 1))
            validation_ap = float(average_precision_score(y_valid, probability))
            trial = {
                "model": model_name,
                "trial": trial_index,
                **search,
                "best_iteration": iteration,
                "validation_pr_auc": validation_ap,
                "validation_roc_auc": probability_metrics(y_valid, probability)["roc_auc"],
                "validation_log_loss": float(history["validation"]["logloss"][iteration]),
                "training_log_loss": float(history["train"]["logloss"][iteration]),
                "random_seed": seed,
                "scale_pos_weight": scale_pos_weight,
                "training_backend": backend_name,
            }
            trial_rows.append(trial)
            rank = (validation_ap, -trial["validation_log_loss"], -trial_index)
            if best is None or rank > best[0]:
                best = (rank, booster, probability, trial, parameters)
        if best is None:
            raise RuntimeError(f"No completed XGBoost trial for Model {model_name}")
        _, booster, probability, selected, parameters = best
        model_path = models_root / f"model_{model_name.lower()}.json"
        booster.save_model(model_path)
        threshold = select_f1_threshold(y_valid, probability)
        predictions[f"prob_{model_name}"] = probability
        predictions[f"pred_{model_name}_05"] = (probability >= 0.5).astype(np.int8)
        predictions[f"pred_{model_name}_frozen"] = (probability >= threshold).astype(np.int8)
        common = probability_metrics(y_valid, probability)
        for rule, value in [("0.5", 0.5), ("validation_f1", threshold)]:
            metric_rows.append({
                "model": model_name,
                "threshold_rule": rule,
                **common,
                **threshold_metrics(y_valid, probability, value),
                "rows": len(y_valid),
                "positives": int(y_valid.sum()),
                "negatives": int((y_valid == 0).sum()),
                "prevalence": float(y_valid.mean()),
            })
        final_models[model_name] = {
            "representation": {
                "A": "approved_tabular_only",
                "B": "frozen_prithvi_192d_only",
                "C": "approved_tabular_plus_frozen_prithvi_192d",
            }[model_name],
            "feature_groups": {
                "approved_tabular": model_name in {"A", "C"},
                "frozen_prithvi_192d": model_name in {"B", "C"},
            },
            "feature_names": feature_names,
            "feature_count": len(feature_names),
            "hyperparameters": parameters,
            "num_boost_round_cap": int(selected["n_estimators"]),
            "best_iteration": int(selected["best_iteration"]),
            "random_seed": seed,
            "class_weight_policy": "matched TRAIN negatives / positives",
            "scale_pos_weight": scale_pos_weight,
            "validation_selected_threshold": threshold,
            "primary_validation_metric": "average_precision",
            "validation_pr_auc": common["pr_auc"],
            "validation_roc_auc": common["roc_auc"],
            "model_path": str(model_path.relative_to(ROOT)),
            "model_sha256": file_sha256(model_path),
        }

    trials_frame = pd.DataFrame(trial_rows)
    if not (trials_frame.groupby("model").size() == len(trials())).all():
        raise RuntimeError("A/B/C did not receive equal tuning budgets")
    trials_frame.to_csv(ROOT / output["xgb_trials"], index=False)
    pd.DataFrame(metric_rows).to_csv(ROOT / output["validation_metrics"], index=False)
    predictions.to_parquet(ROOT / output["validation_predictions"], index=False, compression="zstd")
    final = {
        "status": "frozen_before_test_evaluation",
        "created_from_test_performance": False,
        "test_labels_loaded_during_tuning": False,
        "python_version": platform.python_version(),
        "xgboost_version": xgb.__version__,
        "training_backend": backend_name,
        "random_seed": seed,
        "equal_trial_count_per_model": len(trials()),
        "early_stopping_rounds": int(config["models"]["early_stopping_rounds"]),
        "selection_metric": "validation average precision",
        "threshold_rule": config["models"]["threshold_rule"],
        "class_weight_policy": config["models"]["class_weight_policy"],
        "scale_pos_weight": scale_pos_weight,
        "approved_tabular_source_features": list(TABULAR_FEATURES),
        "tabular_transformed_features": tabular_names,
        "preprocessor_path": output["preprocessor"],
        "preprocessor_fit_scope": "matched TRAIN rows only",
        "preprocessor_fit_row_hash": cohort_freeze["cohort_hashes"]["train"],
        "train_cohort_hash": cohort_freeze["cohort_hashes"]["train"],
        "validation_cohort_hash": cohort_freeze["cohort_hashes"]["validation"],
        "test_cohort_hash": cohort_freeze["cohort_hashes"]["test"],
        "embedding_artifact_hash": cohort_freeze["embedding_artifact_sha256"],
        "eo_contract_version": 2,
        "eo_contract_sha256": cohort_freeze["eo_contract_sha256"],
        "feature_policy_version": 1,
        "feature_policy_sha256": cohort_freeze["feature_policy_sha256"],
        "models": final_models,
    }
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = final_path.with_suffix(final_path.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(final, sort_keys=False), encoding="utf-8")
    temporary.replace(final_path)
    atomic_json(freeze_marker, {
        "status": "frozen_before_test_evaluation",
        "final_models_sha256": file_sha256(final_path),
        "test_evaluated": False,
        "created_from_test_performance": False,
    })
    print(json.dumps({
        "status": "frozen_before_test_evaluation",
        "training_backend": backend_name,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "validation_pr_auc": {key: value["validation_pr_auc"] for key, value in final_models.items()},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
