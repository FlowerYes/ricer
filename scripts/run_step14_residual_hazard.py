#!/usr/bin/env python3
"""Step 14: static susceptibility plus residual dynamic hazard, local-only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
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
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_step10_confirmatory as s10  # noqa: E402
import run_step12_two_stage as s12  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import (  # noqa: E402
    calibration_bins,
    file_sha256,
    load_embeddings,
    load_tabular,
    probability_metrics,
)


OUT = ROOT / "artifacts" / "step14"
MODELS = OUT / "models"
FIGURES = OUT / "figures"
SOURCE = ROOT / "fire_dataset_v1.0.0.parquet"
EMBEDDINGS = ROOT / "artifacts" / "step9" / "v2_full_embeddings.parquet"
EO_CONTRACT = ROOT / "configs" / "eo_contract_v2.yaml"
FEATURE_POLICY = ROOT / "configs" / "feature_policy.yaml"
FINAL_CONFIG = ROOT / "configs" / "step14_residual_hazard_frozen.yaml"
DESIGN_FREEZE = OUT / "design_freeze.json"
MODEL_FREEZE = OUT / "model_freeze.json"
TEST_MARKER = OUT / "test_opened_once.json"
REPORT = ROOT / "reports" / "step14_residual_dynamic_hazard.md"
SEED = 20260822
DYNAMIC = s10.DYNAMIC
STATIC_BASE = ["latitude", "longitude", "sea_distance"]
STATIC_PRIOR = [
    "latitude", "longitude", "sea_distance", "prior_fire_rate",
    "coarse_prior_fire_rate", "prior_support_log1p",
]
RISK_BANDS = s10.RISK_BANDS
TRAIN_END = pd.Timestamp("2020-12-31")
VALID_START = pd.Timestamp("2021-02-01")
VALID_END = pd.Timestamp("2021-06-30")
TEST_START = pd.Timestamp("2021-08-01")
TRIALS = 12
PERMUTATIONS = 20
BOOTSTRAPS = 2000


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False, compression="zstd")
    else:
        frame.to_csv(temporary, index=False)
    temporary.replace(path)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def row_hash(frame: pd.DataFrame) -> str:
    values = "\n".join(map(str, frame.source_row_id.sort_values().astype(int)))
    return hashlib.sha256(values.encode()).hexdigest()


def clipped_logit(probability: np.ndarray | pd.Series) -> np.ndarray:
    return logit(np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6))


def assign_split(dates: pd.Series) -> pd.Series:
    values = np.full(len(dates), "embargo", dtype=object)
    values[dates <= TRAIN_END] = "train"
    values[dates.between(VALID_START, VALID_END)] = "validation"
    values[dates >= TEST_START] = "test"
    return pd.Series(values, index=dates.index)


def load_data(ids: pd.DataFrame, embeddings: bool = True) -> pd.DataFrame:
    frame = ids.copy()
    frame.target_date = pd.to_datetime(frame.target_date)
    tabular = load_tabular(SOURCE, frame.source_row_id)
    frame = frame.drop(columns=[column for column in STATIC_BASE + DYNAMIC if column in frame.columns])
    frame = frame.merge(tabular, on="source_row_id", validate="one_to_one")
    if embeddings:
        frame = frame.merge(load_embeddings(EMBEDDINGS, frame.source_row_id), on="source_row_id", validate="one_to_one")
    return frame


def design() -> None:
    if DESIGN_FREEZE.exists() or MODEL_FREEZE.exists() or TEST_MARKER.exists():
        raise SystemExit("STOP: Step 14 already designed/frozen/evaluated")
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_parquet(
        EMBEDDINGS,
        columns=["source_row_id", "target_date", "sensor_composition", "embedding_sha256"],
    )
    metadata.target_date = pd.to_datetime(metadata.target_date)
    metadata = metadata.loc[metadata.target_date.dt.year >= 2020].copy()
    metadata["split"] = assign_split(metadata.target_date)
    embargo_rows = int((metadata.split == "embargo").sum())
    metadata = metadata.loc[metadata.split != "embargo"].copy()
    tabular = load_tabular(SOURCE, metadata.source_row_id)
    labels = pd.read_parquet(SOURCE, columns=["is_fire"])
    labels.insert(0, "source_row_id", np.arange(len(labels), dtype=np.int64))
    frame = metadata.merge(tabular, on="source_row_id", validate="one_to_one").merge(
        labels.loc[labels.source_row_id.isin(set(metadata.source_row_id.astype(int)))],
        on="source_row_id",
        validate="one_to_one",
    )
    component = s12.components(frame)
    frame = frame.merge(component, on="source_row_id", validate="one_to_one")
    if frame.groupby("component_id").split.nunique().max() != 1:
        raise RuntimeError("component crosses split")
    frame["fine_cell"] = [f"f{math.floor(a)}_{math.floor(o)}" for a, o in zip(frame.latitude, frame.longitude)]
    frame["coarse_cell"] = [f"c{math.floor(a / 3)}_{math.floor(o / 3)}" for a, o in zip(frame.latitude, frame.longitude)]
    columns = [
        "source_row_id", "split", "is_fire", "target_date", "year", "month", "season",
        "latitude", "longitude", "sea_distance", "fine_cell", "coarse_cell",
        "component_id", "component_size", "component_weight", "sensor_composition", "embedding_sha256",
    ]
    frame = frame[columns].sort_values(["split", "source_row_id"]).reset_index(drop=True)
    write_frame(OUT / "split_manifest.csv", frame)
    write_frame(
        OUT / "spatiotemporal_components.csv",
        frame[["source_row_id", "split", "component_id", "component_size", "component_weight"]],
    )
    static_manifest = {
        "policy": "persistent/static susceptibility only",
        "features": [
            {"name": "latitude", "source": "source parquet", "static_reason": "fixed observation geography"},
            {"name": "longitude", "source": "source parquet", "static_reason": "fixed observation geography"},
            {"name": "sea_distance", "source": "source parquet", "static_reason": "persistent coastal context"},
            {"name": "prior_fire_rate", "source": "TRAIN-only 1-degree cell", "static_reason": "smoothed local susceptibility"},
            {"name": "coarse_prior_fire_rate", "source": "TRAIN-only 3-degree cell", "static_reason": "hierarchical regional backoff"},
            {"name": "prior_support_log1p", "source": "TRAIN-only cell count", "static_reason": "prior reliability"},
        ],
        "forbidden": ["current/recent conditions", "Prithvi embeddings", "validation/test labels"],
    }
    dynamic_manifest = {
        "policy": "feature_policy.yaml ALLOWED_DYNAMIC only",
        "features": DYNAMIC,
        "weather_features_used": [],
        "weather_exclusion": "All weather/environmental fields remain UNCERTAIN_TIMING and are excluded.",
        "eo": "frozen 192-D eo_contract_v2 T4 embedding",
        "forbidden": ["latitude", "longitude", "station", "geographic cell", "static prior"],
    }
    write_json(OUT / "static_feature_manifest.json", static_manifest)
    write_json(OUT / "dynamic_feature_manifest.json", dynamic_manifest)
    counts = frame.groupby("split").agg(
        rows=("source_row_id", "size"), positives=("is_fire", "sum"),
        components=("component_id", "nunique"), fine_cells=("fine_cell", "nunique"),
    ).to_dict("index")
    summary = {
        "status": "split_frozen_before_modeling",
        "counts": counts,
        "row_hashes": {split: row_hash(part) for split, part in frame.groupby("split")},
        "embargo_rows": embargo_rows,
        "component_rule": {"distance_km": 10, "days": 14, "same_label": True},
        "component_overlap": 0,
        "time_windows": {
            "train_end": str(TRAIN_END.date()),
            "validation": [str(VALID_START.date()), str(VALID_END.date())],
            "test_start": str(TEST_START.date()),
        },
        "eo_contract_sha256": file_sha256(EO_CONTRACT),
        "feature_policy_sha256": file_sha256(FEATURE_POLICY),
        "embedding_sha256": file_sha256(EMBEDDINGS),
        "test_opened": False,
        "new_eo_retrieval": False,
    }
    write_json(OUT / "design_summary.json", summary)
    atomic_json(
        DESIGN_FREEZE,
        {
            "status": "split_frozen_before_modeling",
            "split_sha256": file_sha256(OUT / "split_manifest.csv"),
            "row_hashes": summary["row_hashes"],
            "test_opened": False,
        },
    )
    print(json.dumps(summary, sort_keys=True, default=str))


def fit_prior(train: pd.DataFrame, weight: np.ndarray | None = None) -> dict[str, Any]:
    return s12.fit_prior(train, weight)


def apply_prior(frame: pd.DataFrame, mapping: dict[str, Any]) -> pd.DataFrame:
    return s12.apply_prior(frame, mapping)


def static_preprocessor(columns: list[str]):
    return s12.static_preprocessor(columns)


def model_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return probability_metrics(y, np.asarray(probability, dtype=float))


def calibration_summary(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    bins = calibration_bins(y, probability, 10)
    valid = bins.loc[bins["count"] > 0]
    ece = float((valid["count"] * (valid.mean_probability - valid.observed_rate).abs()).sum() / valid["count"].sum())
    values = clipped_logit(probability).reshape(-1, 1)
    model = LogisticRegression(C=1e6, max_iter=5000).fit(values, y)
    return {"ece": ece, "calibration_intercept": float(model.intercept_[0]), "calibration_slope": float(model.coef_[0, 0])}


def xgb_matrix(
    features: np.ndarray,
    names: list[str],
    label: np.ndarray | None = None,
    weight: np.ndarray | None = None,
    margin: np.ndarray | None = None,
) -> xgb.DMatrix:
    return xgb.DMatrix(features, label=label, weight=weight, base_margin=margin, feature_names=names)


def tune_scratch(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    names: list[str],
    weight: np.ndarray,
    backend: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], xgb.Booster, np.ndarray, np.ndarray]:
    best = None
    records = []
    for trial, search in enumerate(s10.trial_grid()[:TRIALS]):
        booster, p_train, p_validation, iteration, parameters = s10.fit_one(
            x_train, y_train, x_validation, y_validation, names, search, backend, weight, early_stopping=60
        )
        metric = model_metrics(y_validation, p_validation)
        records.append({"model": name, "trial": trial, "offset": False, "best_iteration": iteration, **search, **{f"validation_{k}": v for k, v in metric.items()}})
        rank = (-metric["log_loss"], metric["pr_auc"], metric["roc_auc"], -trial)
        if best is None or rank > best[0]:
            best = (rank, booster, p_train, p_validation, iteration, parameters, search, metric)
    _, booster, p_train, p_validation, iteration, parameters, search, metric = best
    definition = {
        "hyperparameters": parameters,
        "selected_search": search,
        "best_iteration": int(iteration),
        "feature_names": names,
        "validation_metrics": metric,
        "offset": False,
    }
    return definition, records, booster, p_train, p_validation


def fit_offset_once(
    x_train: np.ndarray,
    y_train: np.ndarray,
    margin_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    margin_validation: np.ndarray,
    names: list[str],
    search: dict[str, Any],
    backend: dict[str, Any],
    weight: np.ndarray,
    early_stopping: int | None = 60,
    rounds: int | None = None,
    seed: int = SEED,
) -> tuple[xgb.Booster, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, dict[str, Any]]:
    dtrain = xgb_matrix(x_train, names, y_train, weight, margin_train)
    dvalidation = xgb_matrix(x_validation, names, y_validation, None, margin_validation)
    parameters = s10.xgb_parameters(search, backend)
    parameters["seed"] = seed
    if rounds is None:
        booster = xgb.train(
            parameters,
            dtrain,
            num_boost_round=int(search["n_estimators"]),
            evals=[(dtrain, "train"), (dvalidation, "validation")],
            early_stopping_rounds=early_stopping,
            verbose_eval=False,
        )
        iteration = int(booster.best_iteration)
    else:
        booster = xgb.train(parameters, dtrain, num_boost_round=rounds, verbose_eval=False)
        iteration = rounds - 1
    p_train = booster.predict(dtrain, iteration_range=(0, iteration + 1))
    p_validation = booster.predict(dvalidation, iteration_range=(0, iteration + 1))
    raw_train = booster.predict(dtrain, iteration_range=(0, iteration + 1), output_margin=True) - margin_train
    raw_validation = booster.predict(dvalidation, iteration_range=(0, iteration + 1), output_margin=True) - margin_validation
    return booster, p_train, p_validation, raw_train, raw_validation, iteration, parameters


def tune_offset(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    margin_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    margin_validation: np.ndarray,
    names: list[str],
    weight: np.ndarray,
    backend: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], xgb.Booster, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    best = None
    records = []
    for trial, search in enumerate(s10.trial_grid()[:TRIALS]):
        result = fit_offset_once(
            x_train, y_train, margin_train, x_validation, y_validation, margin_validation,
            names, search, backend, weight,
        )
        booster, p_train, p_validation, r_train, r_validation, iteration, parameters = result
        metric = model_metrics(y_validation, p_validation)
        records.append({"model": name, "trial": trial, "offset": True, "best_iteration": iteration, **search, **{f"validation_{k}": v for k, v in metric.items()}})
        rank = (-metric["log_loss"], metric["pr_auc"], metric["roc_auc"], -trial)
        if best is None or rank > best[0]:
            best = (rank, result, search, metric)
    _, result, search, metric = best
    booster, p_train, p_validation, r_train, r_validation, iteration, parameters = result
    definition = {
        "hyperparameters": parameters,
        "selected_search": search,
        "best_iteration": int(iteration),
        "feature_names": names,
        "validation_metrics": metric,
        "offset": True,
        "base_margin_required_at_training_and_prediction": True,
    }
    return definition, records, booster, p_train, p_validation, r_train, r_validation


def save_booster(name: str, booster: xgb.Booster, definition: dict[str, Any]) -> dict[str, Any]:
    path = MODELS / f"{name}.json"
    booster.save_model(path)
    definition = dict(definition)
    definition.update({"model_path": str(path.relative_to(ROOT)), "model_sha256": file_sha256(path)})
    return definition


def crossfit_g(
    train: pd.DataFrame,
    selected_static: list[str],
    definition: dict[str, Any],
    background_weight: float,
    backend: dict[str, Any],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    work = train.sort_values("source_row_id").reset_index(drop=True)
    y = work.is_fire.to_numpy(np.int8)
    groups = work.component_id.astype(str).to_numpy()
    density = work.component_weight.to_numpy(float)
    sample = density * np.where(y == 1, 1.0, background_weight)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    probability = np.full(len(work), np.nan)
    folds = np.full(len(work), -1)
    provenance = []
    for fold, (fit, hold) in enumerate(splitter.split(work, y, groups)):
        folds[hold] = fold
        mapping = fit_prior(work.loc[fit], density[fit])
        fit_frame = apply_prior(work.loc[fit], mapping)
        hold_frame = apply_prior(work.loc[hold], mapping)
        preprocessor = static_preprocessor(selected_static)
        x_fit = np.asarray(preprocessor.fit_transform(fit_frame[selected_static]), np.float32)
        x_hold = np.asarray(preprocessor.transform(hold_frame[selected_static]), np.float32)
        names = list(preprocessor.get_feature_names_out())
        parameters = dict(definition["hyperparameters"])
        parameters.update(backend)
        booster = xgb.train(
            parameters,
            xgb_matrix(x_fit, names, y[fit], sample[fit]),
            num_boost_round=int(definition["best_iteration"]) + 1,
            verbose_eval=False,
        )
        probability[hold] = booster.predict(xgb_matrix(x_hold, names))
        provenance.append({"fold": fold, "fit_rows": len(fit), "hold_rows": len(hold), "fit_components": int(pd.Series(groups[fit]).nunique()), "hold_components": int(pd.Series(groups[hold]).nunique())})
    if not np.isfinite(probability).all() or (folds < 0).any():
        raise RuntimeError("G cross-fitting incomplete")
    result = work[["source_row_id", "split", "is_fire", "component_id", "component_weight"]].copy()
    result["p_G"] = probability
    result["logit_G"] = clipped_logit(probability)
    result["fold"] = folds
    result["group_provenance"] = result.component_id.astype(str)
    return result, provenance


def crossfit_residuals(
    train: pd.DataFrame,
    oof_g: pd.DataFrame,
    x_d: np.ndarray,
    d_names: list[str],
    x_e: np.ndarray,
    e_names: list[str],
    definitions: dict[str, Any],
    background_weight: float,
    backend: dict[str, Any],
) -> pd.DataFrame:
    work = train.sort_values("source_row_id").reset_index(drop=True)
    baseline = work[["source_row_id"]].merge(
        oof_g[["source_row_id", "is_fire", "component_id", "component_weight", "p_G", "logit_G", "fold"]],
        on="source_row_id", validate="one_to_one"
    )
    if not np.array_equal(baseline.source_row_id.to_numpy(), work.source_row_id.to_numpy()):
        raise RuntimeError("OOF baseline ID alignment failed")
    y = work.is_fire.to_numpy(np.int8)
    density = work.component_weight.to_numpy(float)
    sample = density * np.where(y == 1, 1.0, background_weight)
    output = {"D": np.full(len(work), np.nan), "E": np.full(len(work), np.nan)}
    residual = {"D": np.full(len(work), np.nan), "E": np.full(len(work), np.nan)}
    for fold in sorted(baseline.fold.unique()):
        hold = np.flatnonzero(baseline.fold.to_numpy() == fold)
        fit = np.flatnonzero(baseline.fold.to_numpy() != fold)
        for key, x, names in [("D", x_d, d_names), ("E", x_e, e_names)]:
            definition = definitions[f"G{key}_offset"]
            result = fit_offset_once(
                x[fit], y[fit], baseline.logit_G.to_numpy()[fit],
                x[hold], y[hold], baseline.logit_G.to_numpy()[hold],
                names, definition["selected_search"], backend, sample[fit],
                early_stopping=None, rounds=int(definition["best_iteration"]) + 1,
            )
            output[key][hold] = result[2]
            residual[key][hold] = result[4]
    if not all(np.isfinite(values).all() for values in [*output.values(), *residual.values()]):
        raise RuntimeError("residual cross-fitting incomplete")
    result = baseline.copy()
    result["p_GD_offset"] = output["D"]
    result["p_GE_offset"] = output["E"]
    result["r_D"] = residual["D"]
    result["r_E"] = residual["E"]
    return result


def meta_objective(theta: np.ndarray, matrix: np.ndarray, y: np.ndarray, weight: np.ndarray, penalty: float, fixed: bool) -> float:
    if fixed:
        margin = matrix[:, 0] + theta[0] + matrix[:, 1:] @ theta[1:]
        slopes = theta[1:]
    else:
        margin = theta[0] + matrix @ theta[1:]
        slopes = theta[1:]
    probability = np.clip(expit(margin), 1e-9, 1 - 1e-9)
    loss = -np.average(y * np.log(probability) + (1 - y) * np.log(1 - probability), weights=weight)
    return float(loss + 0.5 * penalty * np.sum(slopes**2))


def fit_meta(matrix: np.ndarray, y: np.ndarray, weight: np.ndarray, penalty: float, fixed: bool) -> np.ndarray:
    initial = np.zeros(3 if fixed else 4, dtype=float)
    if not fixed:
        initial[1] = 1.0
    result = minimize(meta_objective, initial, args=(matrix, y, weight, penalty, fixed), method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"meta optimization failed: {result.message}")
    return result.x


def predict_meta(theta: np.ndarray, matrix: np.ndarray, fixed: bool) -> tuple[np.ndarray, np.ndarray]:
    if fixed:
        margin = matrix[:, 0] + theta[0] + matrix[:, 1:] @ theta[1:]
    else:
        margin = theta[0] + matrix @ theta[1:]
    return expit(margin), margin


def develop() -> None:
    if not DESIGN_FREEZE.exists():
        raise SystemExit("STOP: Step 14 design freeze required")
    if MODEL_FREEZE.exists() or FINAL_CONFIG.exists() or TEST_MARKER.exists():
        raise SystemExit("STOP: Step 14 models already frozen/evaluated")
    manifest = pd.read_csv(OUT / "split_manifest.csv")
    development = manifest.loc[manifest.split.isin(["train", "validation"])].copy()
    data = load_data(development, True)
    train = data.loc[data.split == "train"].sort_values("source_row_id").reset_index(drop=True)
    validation = data.loc[data.split == "validation"].sort_values("source_row_id").reset_index(drop=True)
    y_train = train.is_fire.to_numpy(np.int8)
    y_validation = validation.is_fire.to_numpy(np.int8)
    density = train.component_weight.to_numpy(float)
    backend_name, backend = s10.backend()

    prior = fit_prior(train, density)
    train_prior = apply_prior(train, prior)
    validation_prior = apply_prior(validation, prior)
    joblib.dump(prior, MODELS / "susceptibility_prior.joblib")
    prior_table = prior["fine"].copy()
    prior_table["global_train_rate"] = prior["global_rate"]
    write_frame(OUT / "susceptibility_prior.csv", prior_table)

    fixed_search = s10.trial_grid()[2]
    prior_rows = []
    prior_candidates = {}
    for version, columns in [("without_prior", STATIC_BASE), ("with_prior", STATIC_PRIOR)]:
        preprocessor = static_preprocessor(columns)
        x_train = np.asarray(preprocessor.fit_transform(train_prior[columns]), np.float32)
        x_validation = np.asarray(preprocessor.transform(validation_prior[columns]), np.float32)
        booster, _, p_validation, iteration, parameters = s10.fit_one(
            x_train, y_train, x_validation, y_validation, list(preprocessor.get_feature_names_out()),
            fixed_search, backend, density * np.where(y_train == 1, 1.0, 0.5), early_stopping=60,
        )
        metric = model_metrics(y_validation, p_validation)
        prior_rows.append({"version": version, "best_iteration": iteration, **metric})
        prior_candidates[version] = (preprocessor, booster, metric, parameters)
    prior_frame = pd.DataFrame(prior_rows)
    write_frame(OUT / "geographic_prior_comparison.csv", prior_frame)
    without = prior_frame.loc[prior_frame.version == "without_prior"].iloc[0]
    with_prior = prior_frame.loc[prior_frame.version == "with_prior"].iloc[0]
    selected_static = STATIC_PRIOR if (
        with_prior.log_loss <= without.log_loss - 0.001 or with_prior.pr_auc >= without.pr_auc + 0.002
    ) else STATIC_BASE

    preprocessor = static_preprocessor(selected_static)
    x_g_train = np.asarray(preprocessor.fit_transform(train_prior[selected_static]), np.float32)
    x_g_validation = np.asarray(preprocessor.transform(validation_prior[selected_static]), np.float32)
    g_names = list(preprocessor.get_feature_names_out())
    sensitivity = []
    for background_weight in [0.25, 0.5, 1.0]:
        sample = density * np.where(y_train == 1, 1.0, background_weight)
        _, _, probability, iteration, _ = s10.fit_one(
            x_g_train, y_train, x_g_validation, y_validation, g_names,
            fixed_search, backend, sample, early_stopping=60,
        )
        metric = model_metrics(y_validation, probability)
        sensitivity.append({"background_weight": background_weight, "model": "G_fixed", "best_iteration": iteration, **metric})
    sensitivity_frame = pd.DataFrame(sensitivity)
    write_frame(OUT / "background_weight_sensitivity.csv", sensitivity_frame)
    selected_weight = float(sensitivity_frame.sort_values(["log_loss", "pr_auc"], ascending=[True, False]).iloc[0].background_weight)
    sample = density * np.where(y_train == 1, 1.0, selected_weight)

    g_definition, g_trials, g_booster, _, p_g_validation = tune_scratch(
        "G", x_g_train, y_train, x_g_validation, y_validation, g_names, sample, backend
    )
    g_definition = save_booster("G", g_booster, g_definition)
    joblib.dump(preprocessor, MODELS / "static_preprocessor.joblib")
    oof_g, crossfit_provenance = crossfit_g(train, selected_static, g_definition, selected_weight, backend)
    write_frame(OUT / "static_oof_predictions.parquet", oof_g)
    margin_train = oof_g.sort_values("source_row_id").logit_G.to_numpy(float)
    if not np.array_equal(oof_g.sort_values("source_row_id").source_row_id.to_numpy(), train.source_row_id.to_numpy()):
        raise RuntimeError("G OOF ID alignment failed")
    margin_validation = clipped_logit(p_g_validation)

    d_preprocessor = s10.dynamic_preprocessor()
    x_d_train = np.asarray(d_preprocessor.fit_transform(train[DYNAMIC]), np.float32)
    x_d_validation = np.asarray(d_preprocessor.transform(validation[DYNAMIC]), np.float32)
    d_names = list(d_preprocessor.get_feature_names_out())
    joblib.dump(d_preprocessor, MODELS / "dynamic_preprocessor.joblib")
    x_e_train = np.stack(train.embedding).astype(np.float32)
    x_e_validation = np.stack(validation.embedding).astype(np.float32)
    e_names = [f"prithvi_{index:03d}" for index in range(192)]

    definitions = {"G": g_definition}
    trials = list(g_trials)
    validation_predictions = validation[["source_row_id", "is_fire", "component_id", "year", "fine_cell", "coarse_cell"]].copy()
    validation_predictions["p_G"] = p_g_validation
    scratch_probabilities = {}
    for name, x_train, x_validation, names in [
        ("D", x_d_train, x_d_validation, d_names), ("E", x_e_train, x_e_validation, e_names)
    ]:
        definition, records, booster, _, probability = tune_scratch(
            name, x_train, y_train, x_validation, y_validation, names, sample, backend
        )
        definitions[name] = save_booster(name, booster, definition)
        trials.extend(records)
        scratch_probabilities[name] = probability
        validation_predictions[f"p_{name}"] = probability

    residual_train = {}
    residual_validation = {}
    for name, x_train, x_validation, names in [
        ("GD_offset", x_d_train, x_d_validation, d_names),
        ("GE_offset", x_e_train, x_e_validation, e_names),
    ]:
        definition, records, booster, _, probability, r_train, r_validation = tune_offset(
            name, x_train, y_train, margin_train, x_validation, y_validation,
            margin_validation, names, sample, backend,
        )
        definitions[name] = save_booster(name, booster, definition)
        trials.extend(records)
        validation_predictions[f"p_{name}"] = probability
        residual_train[name] = r_train
        residual_validation[name] = r_validation
    write_frame(OUT / "residual_model_trials.csv", pd.DataFrame(trials))

    residual_oof = crossfit_residuals(
        train, oof_g, x_d_train, d_names, x_e_train, e_names,
        definitions, selected_weight, backend,
    )
    write_frame(OUT / "residual_oof_predictions.parquet", residual_oof)
    validation_predictions["r_D"] = residual_validation["GD_offset"]
    validation_predictions["r_E"] = residual_validation["GE_offset"]
    oof_matrix = residual_oof[["logit_G", "r_D", "r_E"]].to_numpy(float)
    validation_matrix = np.column_stack([margin_validation, validation_predictions.r_D, validation_predictions.r_E])
    meta_weight = residual_oof.component_weight.to_numpy(float) * np.where(residual_oof.is_fire.to_numpy() == 1, 1.0, selected_weight)
    meta_trials = []
    best = None
    for fixed in [True, False]:
        for penalty in [0.0, 0.001, 0.01, 0.1]:
            theta = fit_meta(oof_matrix, residual_oof.is_fire.to_numpy(np.int8), meta_weight, penalty, fixed)
            probability, _ = predict_meta(theta, validation_matrix, fixed)
            metric = model_metrics(y_validation, probability)
            row = {"architecture": "fixed_offset" if fixed else "learned_baseline", "fixed_baseline": fixed, "penalty": penalty, "theta_json": json.dumps(theta.tolist()), **metric}
            meta_trials.append(row)
            rank = (-metric["log_loss"], metric["pr_auc"], metric["roc_auc"], fixed, -penalty)
            if best is None or rank > best[0]:
                best = (rank, fixed, penalty, theta, probability, metric)
    _, meta_fixed, meta_penalty, meta_theta, p_gde_validation, meta_metric = best
    validation_predictions["p_GDE_residual"] = p_gde_validation
    _, validation_margin = predict_meta(meta_theta, validation_matrix, meta_fixed)
    validation_predictions["final_margin"] = validation_margin
    write_frame(OUT / "meta_model_trials.csv", pd.DataFrame(meta_trials))
    joblib.dump({"fixed_baseline": meta_fixed, "penalty": meta_penalty, "theta": meta_theta}, MODELS / "GDE_residual.joblib")

    validation_rows = []
    model_columns = {
        "G": "p_G", "D": "p_D", "E": "p_E", "GD_offset": "p_GD_offset",
        "GE_offset": "p_GE_offset", "GDE_residual": "p_GDE_residual",
    }
    for model, column in model_columns.items():
        validation_rows.append({"model": model, **model_metrics(y_validation, validation_predictions[column]), **calibration_summary(y_validation, validation_predictions[column])})
    validation_metrics = pd.DataFrame(validation_rows)
    write_frame(OUT / "validation_metrics.csv", validation_metrics)
    write_frame(OUT / "validation_predictions.parquet", validation_predictions)

    base_validation_metric = model_metrics(y_validation, p_g_validation)
    null_rows = []
    for repeat in range(PERMUTATIONS):
        rng = np.random.default_rng(SEED + 1000 + repeat)
        for kind, x_train, x_validation, names, model_name in [
            ("tabular", x_d_train, x_d_validation, d_names, "GD_offset"),
            ("eo", x_e_train, x_e_validation, e_names, "GE_offset"),
        ]:
            permutation = rng.permutation(len(x_train))
            definition = definitions[model_name]
            result = fit_offset_once(
                x_train[permutation], y_train, margin_train,
                x_validation, y_validation, margin_validation,
                names, definition["selected_search"], backend, sample,
                early_stopping=None, rounds=int(definition["best_iteration"]) + 1,
                seed=SEED + 1000 + repeat,
            )
            metric = model_metrics(y_validation, result[2])
            null_rows.append({
                "repeat": repeat, "kind": kind,
                "delta_log_loss": metric["log_loss"] - base_validation_metric["log_loss"],
                "delta_brier": metric["brier_score"] - base_validation_metric["brier_score"],
                "delta_pr_auc": metric["pr_auc"] - base_validation_metric["pr_auc"],
                "delta_roc_auc": metric["roc_auc"] - base_validation_metric["roc_auc"],
            })
    null_frame = pd.DataFrame(null_rows)
    write_frame(OUT / "residual_permutation_nulls.csv", null_frame)
    observed_validation = {}
    for kind, column in [("tabular", "p_GD_offset"), ("eo", "p_GE_offset")]:
        metric = model_metrics(y_validation, validation_predictions[column])
        observed_validation[kind] = {
            "delta_log_loss": metric["log_loss"] - base_validation_metric["log_loss"],
            "delta_brier": metric["brier_score"] - base_validation_metric["brier_score"],
            "delta_pr_auc": metric["pr_auc"] - base_validation_metric["pr_auc"],
            "delta_roc_auc": metric["roc_auc"] - base_validation_metric["roc_auc"],
            "empirical_p_log_loss": float((1 + (null_frame.loc[null_frame.kind == kind, "delta_log_loss"] <= metric["log_loss"] - base_validation_metric["log_loss"]).sum()) / (PERMUTATIONS + 1)),
        }

    tier_cutoffs = np.quantile(oof_g.p_G, [0.2, 0.4, 0.6, 0.8]).tolist()
    risk_cutoffs = np.quantile(validation_predictions.p_GDE_residual, [0.2, 0.4, 0.6, 0.8]).tolist()
    g_risk_cutoffs = np.quantile(validation_predictions.p_G, [0.2, 0.4, 0.6, 0.8]).tolist()
    model_definitions = {}
    for name, definition in definitions.items():
        model_definitions[name] = definition
    meta_coefficients = (
        {"intercept": float(meta_theta[0]), "G": 1.0, "D": float(meta_theta[1]), "E": float(meta_theta[2])}
        if meta_fixed
        else {"intercept": float(meta_theta[0]), "G": float(meta_theta[1]), "D": float(meta_theta[2]), "E": float(meta_theta[3])}
    )
    config = {
        "status": "frozen_before_test",
        "test_opened": False,
        "random_seed": SEED,
        "backend": backend_name,
        "split_sha256": file_sha256(OUT / "split_manifest.csv"),
        "row_hashes": json.loads((OUT / "design_freeze.json").read_text())["row_hashes"],
        "component_rule": {"distance_km": 10, "days": 14, "same_label": True},
        "crossfit": {"folds": 5, "group": "spatiotemporal component", "provenance": crossfit_provenance},
        "background_weight": selected_weight,
        "background_sensitivity": sensitivity,
        "static_features": selected_static,
        "dynamic_features": DYNAMIC,
        "weather_features_used": [],
        "prior": {
            "selected": selected_static == STATIC_PRIOR,
            "method": "hierarchical TRAIN-only beta shrinkage",
            "path": "artifacts/step14/models/susceptibility_prior.joblib",
            "sha256": file_sha256(MODELS / "susceptibility_prior.joblib"),
        },
        "preprocessors": {
            "G": {"path": "artifacts/step14/models/static_preprocessor.joblib", "sha256": file_sha256(MODELS / "static_preprocessor.joblib")},
            "D": {"path": "artifacts/step14/models/dynamic_preprocessor.joblib", "sha256": file_sha256(MODELS / "dynamic_preprocessor.joblib")},
        },
        "models": model_definitions,
        "offset_semantics": {
            "library": f"xgboost {xgb.__version__}",
            "training": "DMatrix base_margin=clipped logit_G",
            "prediction": "DMatrix base_margin=clipped logit_G",
            "verified_locally": True,
        },
        "meta_model": {
            "path": "artifacts/step14/models/GDE_residual.joblib",
            "sha256": file_sha256(MODELS / "GDE_residual.joblib"),
            "architecture": "fixed_offset" if meta_fixed else "learned_baseline",
            "penalty": meta_penalty,
            "coefficients": meta_coefficients,
            "validation_metrics": meta_metric,
        },
        "susceptibility_tier_cutoffs": tier_cutoffs,
        "risk_band_cutoffs": risk_cutoffs,
        "g_risk_band_cutoffs": g_risk_cutoffs,
        "bootstrap": {"method": "paired spatiotemporal-component bootstrap", "replicates": BOOTSTRAPS, "seed": SEED + 500},
        "permutation": {"replicates": PERMUTATIONS, "observed_validation": observed_validation},
        "eo_contract_sha256": file_sha256(EO_CONTRACT),
        "feature_policy_sha256": file_sha256(FEATURE_POLICY),
        "embedding_sha256": file_sha256(EMBEDDINGS),
        "python_version": platform.python_version(),
        "xgboost_version": xgb.__version__,
        "new_eo_retrieval": False,
    }
    temporary = FINAL_CONFIG.with_suffix(FINAL_CONFIG.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    temporary.replace(FINAL_CONFIG)
    atomic_json(MODEL_FREEZE, {"status": "frozen_before_test", "config_sha256": file_sha256(FINAL_CONFIG), "test_opened": False})
    print(json.dumps({"status": "frozen_before_test", "background_weight": selected_weight, "static_features": selected_static, "validation_metrics": validation_metrics.set_index("model").to_dict("index"), "meta": config["meta_model"], "permutation": observed_validation}, sort_keys=True, default=str))


def load_booster(definition: dict[str, Any]) -> xgb.Booster:
    path = ROOT / definition["model_path"]
    if file_sha256(path) != definition["model_sha256"]:
        raise RuntimeError(f"model hash mismatch: {path}")
    booster = xgb.Booster()
    booster.load_model(path)
    return booster


def predict_booster(booster: xgb.Booster, definition: dict[str, Any], features: np.ndarray, margin: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    matrix = xgb_matrix(features, definition["feature_names"], margin=margin)
    limit = (0, int(definition["best_iteration"]) + 1)
    probability = booster.predict(matrix, iteration_range=limit)
    residual = booster.predict(matrix, iteration_range=limit, output_margin=True) - margin if margin is not None else None
    return probability, residual


def incremental_bootstrap(predictions: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    comparisons = [
        ("GD_offset", "G"), ("GE_offset", "G"),
        ("GDE_residual", "GD_offset"), ("GDE_residual", "GE_offset"),
        ("GDE_residual", "G"),
    ]
    metrics = ["log_loss", "brier_score", "pr_auc", "roc_auc"]
    groups = sorted(predictions.component_id.astype(str).unique())
    parts = {group: predictions.loc[predictions.component_id.astype(str) == group] for group in groups}
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    model_columns = {
        "G": "p_G", "GD_offset": "p_GD_offset", "GE_offset": "p_GE_offset", "GDE_residual": "p_GDE_residual",
    }
    observed = {model: model_metrics(predictions.is_fire.to_numpy(), predictions[column].to_numpy()) for model, column in model_columns.items()}
    values = {(left, right, metric): [] for left, right in comparisons for metric in metrics}
    for _ in range(config["bootstrap"]["replicates"]):
        boot = pd.concat([parts[group] for group in rng.choice(groups, size=len(groups), replace=True)], ignore_index=True)
        if boot.is_fire.nunique() < 2:
            continue
        boot_metrics = {model: model_metrics(boot.is_fire.to_numpy(), boot[column].to_numpy()) for model, column in model_columns.items()}
        for left, right in comparisons:
            for metric in metrics:
                values[(left, right, metric)].append(boot_metrics[left][metric] - boot_metrics[right][metric])
    rows = []
    for left, right in comparisons:
        for metric in metrics:
            distribution = np.asarray(values[(left, right, metric)])
            rows.append({
                "comparison": f"{left}-{right}", "metric": metric,
                "observed": observed[left][metric] - observed[right][metric],
                "ci_lower": float(np.quantile(distribution, 0.025)),
                "ci_upper": float(np.quantile(distribution, 0.975)),
                "valid_replicates": len(distribution), "bootstrap_groups": len(groups),
            })
    return pd.DataFrame(rows)


def categorical_assignment(values: np.ndarray, cutoffs: list[float]) -> pd.Categorical:
    codes = np.searchsorted(np.asarray(cutoffs, dtype=float), np.asarray(values, dtype=float), side="right")
    return pd.Categorical.from_codes(codes, categories=RISK_BANDS, ordered=True)


def stratified_metrics(predictions: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    tiers = categorical_assignment(predictions.p_G.to_numpy(), config["susceptibility_tier_cutoffs"])
    rows = []
    for tier in RISK_BANDS:
        part = predictions.loc[tiers == tier]
        stable = len(part) >= 200 and part.is_fire.sum() >= 30 and (part.is_fire == 0).sum() >= 30
        for model, column in [("G", "p_G"), ("GD_offset", "p_GD_offset"), ("GE_offset", "p_GE_offset"), ("GDE_residual", "p_GDE_residual")]:
            metric = model_metrics(part.is_fire.to_numpy(), part[column].to_numpy()) if part.is_fire.nunique() == 2 else {"pr_auc": np.nan, "roc_auc": np.nan, "log_loss": np.nan, "brier_score": np.nan}
            rows.append({"tier": tier, "model": model, "rows": len(part), "positives": int(part.is_fire.sum()), "prevalence": float(part.is_fire.mean()) if len(part) else np.nan, "warning": "" if stable else "unstable_small_or_single_class", **metric})
    return pd.DataFrame(rows)


def risk_bands(predictions: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for model, column, cutoffs in [
        ("G", "p_G", config["g_risk_band_cutoffs"]),
        ("GDE_residual", "p_GDE_residual", config["risk_band_cutoffs"]),
    ]:
        assignment = categorical_assignment(predictions[column].to_numpy(), cutoffs)
        rates = []
        for band in RISK_BANDS:
            part = predictions.loc[assignment == band]
            lower, upper = s10.wilson_interval(int(part.is_fire.sum()), len(part))
            rate = float(part.is_fire.mean()) if len(part) else np.nan
            rates.append(rate)
            rows.append({"model": model, "risk_band": band, "rows": len(part), "positives": int(part.is_fire.sum()), "observed_fire_fraction": rate, "ci_lower": lower, "ci_upper": upper})
        monotonic = bool(np.all(np.diff(np.asarray(rates)) >= 0))
        for row in rows[-5:]:
            row["monotonic"] = monotonic
    return pd.DataFrame(rows)


def make_figures(metrics: pd.DataFrame, incremental: pd.DataFrame, tiers: pd.DataFrame, risk: pd.DataFrame, calibration: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, 3)); axis.axis("off")
    axis.text(.15, .55, "Static susceptibility\nG", ha="center", bbox=dict(boxstyle="round", facecolor="#d9edf7"))
    axis.text(.50, .72, "Tabular residual\nr_D", ha="center", bbox=dict(boxstyle="round", facecolor="#fcf8e3"))
    axis.text(.50, .35, "EO residual\nr_E", ha="center", bbox=dict(boxstyle="round", facecolor="#fcf8e3"))
    axis.text(.85, .55, "Final risk\nGDE residual", ha="center", bbox=dict(boxstyle="round", facecolor="#dff0d8"))
    for start in [(.25, .55), (.60, .70), (.60, .37)]: axis.annotate("", (.75, .55), start, arrowprops=dict(arrowstyle="->"))
    fig.tight_layout(); fig.savefig(FIGURES / "architecture.png", dpi=200); plt.close(fig)
    selected = metrics.loc[metrics.model.isin(["G", "GD_offset", "GE_offset", "GDE_residual"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4)); axes[0].bar(selected.model, selected.pr_auc); axes[1].bar(selected.model, selected.roc_auc); axes[0].set_title("TEST PR-AUC"); axes[1].set_title("TEST ROC-AUC"); [axis.tick_params(axis="x", rotation=20) for axis in axes]; fig.tight_layout(); fig.savefig(FIGURES / "performance.png", dpi=200); plt.close(fig)
    plot = incremental.loc[(incremental.metric == "log_loss") & incremental.comparison.isin(["GD_offset-G", "GE_offset-G", "GDE_residual-G"])]
    fig, axis = plt.subplots(figsize=(7, 4)); center = plot.observed.to_numpy(); axis.errorbar(plot.comparison, center, yerr=[center - plot.ci_lower.to_numpy(), plot.ci_upper.to_numpy() - center], fmt="o", capsize=5); axis.axhline(0, color="black", linestyle="--"); axis.set_ylabel("Δ log loss"); axis.tick_params(axis="x", rotation=15); fig.tight_layout(); fig.savefig(FIGURES / "incremental.png", dpi=200); plt.close(fig)
    stable = tiers.loc[(tiers.warning == "") & tiers.model.isin(["G", "GDE_residual"])]; pivot = stable.pivot(index="tier", columns="model", values="log_loss")
    fig, axis = plt.subplots(figsize=(7, 4)); pivot.plot.bar(ax=axis); axis.set_title("Residual effect by susceptibility tier"); fig.tight_layout(); fig.savefig(FIGURES / "tiers.png", dpi=200); plt.close(fig)
    final_risk = risk.loc[risk.model == "GDE_residual"]; fig, axis = plt.subplots(figsize=(7, 4)); axis.bar(final_risk.risk_band, final_risk.observed_fire_fraction); axis.tick_params(axis="x", rotation=20); fig.tight_layout(); fig.savefig(FIGURES / "risk_bands.png", dpi=200); plt.close(fig)
    fig, axis = plt.subplots(figsize=(6, 5))
    for model in ["G", "GDE_residual"]:
        part = calibration.loc[(calibration.model == model) & (calibration["count"] > 0)]
        axis.plot(part.mean_probability, part.observed_rate, marker="o", label=model)
    axis.plot([0, 1], [0, 1], linestyle="--", color="black"); axis.legend(); axis.set_xlabel("Mean prediction"); axis.set_ylabel("Observed rate"); fig.tight_layout(); fig.savefig(FIGURES / "calibration.png", dpi=200); plt.close(fig)


def evaluate() -> None:
    if TEST_MARKER.exists():
        raise SystemExit("STOP: Step 14 TEST already opened")
    if not FINAL_CONFIG.exists() or not MODEL_FREEZE.exists():
        raise SystemExit("STOP: Step 14 models not frozen")
    config = yaml.safe_load(FINAL_CONFIG.read_text())
    marker = json.loads(MODEL_FREEZE.read_text())
    if marker != {"status": "frozen_before_test", "config_sha256": file_sha256(FINAL_CONFIG), "test_opened": False}:
        raise SystemExit("STOP: model freeze gate failed")
    manifest = pd.read_csv(OUT / "split_manifest.csv")
    test_meta = manifest.loc[manifest.split == "test"].copy()
    if row_hash(test_meta) != config["row_hashes"]["test"]:
        raise RuntimeError("TEST identity changed")
    immutable = [config["prior"], *config["preprocessors"].values(), *config["models"].values(), config["meta_model"]]
    for definition in immutable:
        path = ROOT / definition["path"] if "path" in definition else ROOT / definition["model_path"]
        expected = definition["sha256"] if "sha256" in definition else definition["model_sha256"]
        if file_sha256(path) != expected:
            raise RuntimeError(f"frozen artifact changed: {path}")
    atomic_json(TEST_MARKER, {"status": "test_opened_evaluation_in_progress", "config_sha256": file_sha256(FINAL_CONFIG), "test_row_hash": row_hash(test_meta), "test_rows": len(test_meta)})
    test = load_data(test_meta, True)
    y = test.is_fire.to_numpy(np.int8)
    prior = joblib.load(ROOT / config["prior"]["path"])
    test_prior = apply_prior(test, prior)
    g_preprocessor = joblib.load(ROOT / config["preprocessors"]["G"]["path"])
    d_preprocessor = joblib.load(ROOT / config["preprocessors"]["D"]["path"])
    matrices = {
        "G": np.asarray(g_preprocessor.transform(test_prior[config["static_features"]]), np.float32),
        "D": np.asarray(d_preprocessor.transform(test[DYNAMIC]), np.float32),
        "E": np.stack(test.embedding).astype(np.float32),
    }
    probability = {}
    for name in ["G", "D", "E"]:
        probability[name], _ = predict_booster(load_booster(config["models"][name]), config["models"][name], matrices[name])
    margin_g = clipped_logit(probability["G"])
    probability["GD_offset"], r_d = predict_booster(load_booster(config["models"]["GD_offset"]), config["models"]["GD_offset"], matrices["D"], margin_g)
    probability["GE_offset"], r_e = predict_booster(load_booster(config["models"]["GE_offset"]), config["models"]["GE_offset"], matrices["E"], margin_g)
    meta = joblib.load(ROOT / config["meta_model"]["path"])
    meta_matrix = np.column_stack([margin_g, r_d, r_e])
    probability["GDE_residual"], final_margin = predict_meta(np.asarray(meta["theta"]), meta_matrix, bool(meta["fixed_baseline"]))
    predictions = test[["source_row_id", "split", "is_fire", "target_date", "year", "component_id", "fine_cell", "coarse_cell"]].copy()
    for name, values in probability.items(): predictions[f"p_{name}"] = values
    predictions["logit_G"] = margin_g; predictions["r_D"] = r_d; predictions["r_E"] = r_e; predictions["final_margin"] = final_margin
    write_frame(OUT / "test_predictions.parquet", predictions)
    metric_rows = []
    for name in ["G", "D", "E", "GD_offset", "GE_offset", "GDE_residual"]:
        metric_rows.append({"model": name, "rows": len(y), "positives": int(y.sum()), "prevalence": float(y.mean()), **model_metrics(y, probability[name]), **calibration_summary(y, probability[name])})
    metrics = pd.DataFrame(metric_rows); write_frame(OUT / "base_models.csv", metrics)
    incremental = incremental_bootstrap(predictions, config); write_frame(OUT / "incremental_metrics.csv", incremental); write_frame(OUT / "incremental_bootstrap.csv", incremental)
    tiers = stratified_metrics(predictions, config); write_frame(OUT / "susceptibility_tier_metrics.csv", tiers)
    temporal_rows = []
    for year in [2021, 2022]:
        part = predictions.loc[predictions.year == year]
        for name, column in [("G", "p_G"), ("GD_offset", "p_GD_offset"), ("GE_offset", "p_GE_offset"), ("GDE_residual", "p_GDE_residual")]:
            temporal_rows.append({"year": year, "model": name, "rows": len(part), "positives": int(part.is_fire.sum()), **model_metrics(part.is_fire.to_numpy(), part[column].to_numpy())})
    temporal = pd.DataFrame(temporal_rows); write_frame(OUT / "temporal_metrics.csv", temporal)
    risk = risk_bands(predictions, config); write_frame(OUT / "risk_bands.csv", risk)
    calibration = pd.concat([calibration_bins(y, probability[name], 10).assign(model=name) for name in ["G", "GD_offset", "GE_offset", "GDE_residual"]], ignore_index=True); write_frame(OUT / "calibration.csv", calibration)
    make_figures(metrics, incremental, tiers, risk, calibration)

    index = incremental.set_index(["comparison", "metric"])
    def improves(comparison: str) -> bool:
        loss = index.loc[(comparison, "log_loss")]
        pr = index.loc[(comparison, "pr_auc")]
        roc = index.loc[(comparison, "roc_auc")]
        return bool(loss.ci_upper < 0 or pr.ci_lower > 0 or roc.ci_lower > 0)
    gd = improves("GD_offset-G")
    ge = improves("GE_offset-G")
    full_gd = improves("GDE_residual-GD_offset")
    full_ge = improves("GDE_residual-GE_offset")
    full_g = improves("GDE_residual-G")
    if full_g and full_gd and full_ge:
        verdict = "MULTIMODAL RESIDUAL HAZARD"
    elif ge:
        verdict = "PRITHVI RESIDUAL HAZARD"
    elif gd:
        verdict = "DYNAMIC TABULAR HAZARD"
    else:
        verdict = "STATIC SUSCEPTIBILITY ONLY"
    summary = {
        "status": "complete", "test_evaluated_exactly_once": True,
        "split_counts": manifest.split.value_counts().to_dict(),
        "components": manifest.groupby("split").component_id.nunique().to_dict(),
        "background_weight": config["background_weight"],
        "metrics": metrics.set_index("model").to_dict("index"),
        "incremental": incremental.to_dict("records"),
        "meta_coefficients": config["meta_model"]["coefficients"],
        "permutation": config["permutation"],
        "tiers": tiers.to_dict("records"), "temporal": temporal.to_dict("records"),
        "risk_bands": risk.to_dict("records"), "verdict": verdict,
        "new_eo_retrieval": False, "contains_credentials": False, "contains_signed_urls": False,
    }
    write_json(OUT / "result_summary.json", summary)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        f"""# Step 14 — Baseline susceptibility plus residual dynamic hazard

This local-only experiment used a grouped cross-fitted static baseline and explicit
XGBoost logistic base margins during both residual training and inference. Only
feature-policy-approved dynamic variables and existing frozen Prithvi embeddings were
used. No EO retrieval or model fine-tuning occurred.

TEST G PR/ROC/log-loss/Brier: {metrics.set_index('model').loc['G','pr_auc']:.6f}/
{metrics.set_index('model').loc['G','roc_auc']:.6f}/
{metrics.set_index('model').loc['G','log_loss']:.6f}/
{metrics.set_index('model').loc['G','brier_score']:.6f}.

Verdict: **{verdict}**. Predictions remain relative risk under an unvalidated sampled
background construction and must not be interpreted causally or as population ignition
probabilities.
"""
    )
    atomic_json(TEST_MARKER, {"status": "test_evaluated_exactly_once", "config_sha256": file_sha256(FINAL_CONFIG), "test_row_hash": row_hash(predictions), "test_rows": len(predictions), "summary_sha256": file_sha256(OUT / "result_summary.json"), "predictions_sha256": file_sha256(OUT / "test_predictions.parquet")})
    print(json.dumps(summary, sort_keys=True, default=str))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["design", "develop", "evaluate"], required=True)
    arguments = parser.parse_args()
    {"design": design, "develop": develop, "evaluate": evaluate}[arguments.phase]()


if __name__ == "__main__":
    main()
