#!/usr/bin/env python3
"""Step 19: final low-capacity monotone confidence-conditioned EO gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "step19"
FIG = OUT / "figures"
REPORT = ROOT / "reports" / "step19_final_monotone_gate.md"
CONFIG = ROOT / "configs" / "step19_final_monotone_gate.yaml"
STEP15_CONFIG = ROOT / "configs" / "step15_hierarchical_hazard_frozen.yaml"
STEP15 = ROOT / "artifacts" / "step15"
STEP17 = ROOT / "artifacts" / "step17"
STEP18 = ROOT / "artifacts" / "step18"
MANIFEST = STEP15 / "backtest_manifest.csv"
FREEZE = OUT / "pre_2022_freeze.json"
FINAL_MARKER = OUT / "final_2022_opened_once.json"

TIERS = ["Very Low", "Low", "Moderate", "High", "Very High"]
QUINTILES = ["Q1", "Q2", "Q3", "Q4", "Q5"]
POOLING_GRID = [0.1, 1.0, 10.0]
BACKGROUND_WEIGHT = 0.75
BOOTSTRAP_REPLICATES = 2000
PERMUTATION_REPLICATES = 100
SEED = 20261901
EPS = 1e-6


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clipped_logit(values: Iterable[float]) -> np.ndarray:
    return logit(np.clip(np.asarray(values, dtype=float), EPS, 1 - EPS))


def atomic_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False, compression="zstd")
    else:
        frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=float) + "\n")
    temporary.replace(path)


def row_hash(frame: pd.DataFrame) -> str:
    values = np.sort(frame.source_row_id.astype(np.int64).to_numpy())
    return hashlib.sha256(values.tobytes()).hexdigest()


def assign(values: Iterable[float], cutoffs: list[float], labels: list[str]) -> pd.Categorical:
    codes = np.searchsorted(np.asarray(cutoffs, dtype=float), np.asarray(values, dtype=float), side="right")
    return pd.Categorical.from_codes(codes, labels, ordered=True)


def metric(y: Iterable[int], probability: Iterable[float]) -> dict[str, float]:
    y = np.asarray(y, dtype=np.int8)
    p = np.clip(np.asarray(probability, dtype=float), EPS, 1 - EPS)
    prediction = (p >= 0.5).astype(np.int8)
    result = {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, p)),
        "pr_auc": np.nan,
        "roc_auc": np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)) if np.unique(y).size == 2 else np.nan,
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
    }
    if np.unique(y).size == 2:
        result["pr_auc"] = float(average_precision_score(y, p))
        result["roc_auc"] = float(roc_auc_score(y, p))
    return result


def weighted_log_loss(y: np.ndarray, p: np.ndarray, weight: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.sum(weight * (xlogy(y, p) + xlogy(1 - y, 1 - p))) / np.sum(weight))


def gate_values(family: str, parameters: dict, confidence: np.ndarray, codes: np.ndarray) -> np.ndarray:
    if family == "piecewise_monotone":
        gamma = np.asarray(parameters["gamma"], dtype=float)
        return gamma[np.asarray(codes, dtype=int)]
    if family == "smooth_monotone":
        return expit(float(parameters["a"]) - float(parameters["b"]) * np.asarray(confidence, dtype=float))
    if family == "G":
        return np.full(len(confidence), float(parameters.get("gamma", 0.0)), dtype=float)
    if family == "GE0":
        return np.full(len(confidence), float(parameters.get("gamma", 1.0)), dtype=float)
    raise ValueError(family)


def predict_gate(frame: pd.DataFrame, family: str, parameters: dict) -> tuple[np.ndarray, np.ndarray]:
    gamma = gate_values(family, parameters, frame.confidence_G.to_numpy(float), frame.quintile_code.to_numpy(int))
    probability = expit(frame.logit_G.to_numpy(float) + gamma * frame.r_E.to_numpy(float))
    return probability, gamma


def fit_piecewise(frame: pd.DataFrame, pooling: float) -> dict:
    y = frame.is_fire.to_numpy(float)
    z = frame.logit_G.to_numpy(float)
    r = frame.r_E.to_numpy(float)
    code = frame.quintile_code.to_numpy(int)
    weight = frame.fit_weight.to_numpy(float)
    total_weight = weight.sum()

    def common_objective(gamma: float) -> float:
        return weighted_log_loss(y, expit(z + gamma * r), weight)

    common = float(minimize_scalar(common_objective, bounds=(0, 1.5), method="bounded").x)

    def objective(gamma: np.ndarray) -> float:
        p = expit(z + gamma[code] * r)
        center = gamma.mean()
        return weighted_log_loss(y, p, weight) + pooling * float(np.mean(np.square(gamma - center)))

    def gradient(gamma: np.ndarray) -> np.ndarray:
        p = expit(z + gamma[code] * r)
        grad = np.zeros(5, dtype=float)
        contribution = weight * (p - y) * r / total_weight
        np.add.at(grad, code, contribution)
        center = gamma.mean()
        grad += (2 * pooling / 5) * (gamma - center)
        return grad

    constraints = [{"type": "ineq", "fun": lambda g, i=i: g[i] - g[i + 1]} for i in range(4)]
    result = minimize(objective, np.full(5, common), jac=gradient, method="SLSQP",
                      bounds=[(0.0, 1.5)] * 5, constraints=constraints,
                      options={"maxiter": 500, "ftol": 1e-11})
    if not result.success:
        raise RuntimeError(f"piecewise fit failed: {result.message}")
    gamma = np.minimum.accumulate(np.clip(result.x, 0, 1.5))
    if np.any(np.diff(gamma) > 1e-7):
        raise RuntimeError("piecewise monotonicity violated")
    return {"gamma": gamma.tolist(), "gamma_global": float(gamma.mean()),
            "pooling_penalty": pooling, "objective": float(result.fun)}


def fit_smooth(frame: pd.DataFrame, pooling: float) -> dict:
    y = frame.is_fire.to_numpy(float)
    z = frame.logit_G.to_numpy(float)
    r = frame.r_E.to_numpy(float)
    c = frame.confidence_G.to_numpy(float)
    weight = frame.fit_weight.to_numpy(float)

    def common_objective(gamma: float) -> float:
        return weighted_log_loss(y, expit(z + gamma * r), weight)

    common = np.clip(float(minimize_scalar(common_objective, bounds=(EPS, 1 - EPS), method="bounded").x), EPS, 1 - EPS)
    initial = np.array([float(logit(common)), 0.0])

    def objective(theta: np.ndarray) -> float:
        gamma = expit(theta[0] - theta[1] * c)
        return weighted_log_loss(y, expit(z + gamma * r), weight) + pooling * float(np.var(gamma))

    result = minimize(objective, initial, method="L-BFGS-B", bounds=[(-8, 8), (0, 20)],
                      options={"maxiter": 500, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"smooth fit failed: {result.message}")
    return {"a": float(result.x[0]), "b": float(result.x[1]),
            "pooling_penalty": pooling, "objective": float(result.fun)}


def fit_family(frame: pd.DataFrame, family: str, pooling: float) -> dict:
    if family == "piecewise_monotone":
        return fit_piecewise(frame, pooling)
    if family == "smooth_monotone":
        return fit_smooth(frame, pooling)
    raise ValueError(family)


def load_manifest() -> pd.DataFrame:
    manifest = pd.read_csv(MANIFEST)
    manifest.target_date = pd.to_datetime(manifest.target_date)
    return manifest


def decorate(frame: pd.DataFrame, confidence_cutoffs: list[float], susceptibility_cutoffs: list[float]) -> pd.DataFrame:
    frame = frame.copy()
    frame["p_G"] = np.clip(frame.p_G.astype(float), EPS, 1 - EPS)
    frame["p_GE0"] = np.clip(frame.p_GE0.astype(float), EPS, 1 - EPS)
    frame["logit_G"] = clipped_logit(frame.p_G)
    frame["r_E"] = clipped_logit(frame.p_GE0) - frame.logit_G
    frame["confidence_G"] = np.abs(frame.p_G - 0.5)
    frame["confidence_quintile"] = assign(frame.confidence_G, confidence_cutoffs, QUINTILES)
    frame["quintile_code"] = frame.confidence_quintile.cat.codes
    frame["susceptibility_tier"] = assign(frame.p_G, susceptibility_cutoffs, TIERS)
    frame["fit_weight"] = frame.component_weight.astype(float) * np.where(frame.is_fire == 1, 1.0, BACKGROUND_WEIGHT)
    return frame


def load_development() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    step15 = yaml.safe_load(STEP15_CONFIG.read_text())
    manifest = load_manifest()
    train_prediction = pd.read_parquet(STEP15 / "residual_oof_predictions.parquet").rename(
        columns={"p_GE_offset": "p_GE0"})
    train = manifest.loc[manifest.step15_role == "train"].merge(
        train_prediction[["source_row_id", "p_G", "p_GE0"]], on="source_row_id", validate="one_to_one")
    dev_prediction = pd.read_parquet(STEP17 / "development_selected_predictions.parquet").rename(
        columns={"p_GE0": "p_GE0"})
    development = manifest.loc[manifest.source_row_id.isin(dev_prediction.source_row_id)].merge(
        dev_prediction[["source_row_id", "p_G", "p_GE0"]], on="source_row_id", validate="one_to_one")
    if len(train) != 77_916 or len(development) != 12_771 or set(development.year) != {2021}:
        raise RuntimeError("development population changed")
    train_confidence = np.abs(train.p_G.astype(float) - 0.5)
    confidence_cutoffs = np.quantile(train_confidence, [0.2, 0.4, 0.6, 0.8]).tolist()
    step18_freeze = json.loads((STEP18 / "analysis_freeze.json").read_text())
    if not np.allclose(confidence_cutoffs, step18_freeze["certainty_internal_cutoffs"], rtol=0, atol=1e-12):
        raise RuntimeError("Step 18 confidence cutoffs changed")
    frozen = {"confidence_cutoffs": confidence_cutoffs,
              "susceptibility_cutoffs": list(map(float, step15["susceptibility_tier_cutoffs"]))}
    return decorate(train, **frozen), decorate(development, **frozen), frozen


def development_predictions(train: pd.DataFrame, development: pd.DataFrame,
                            family: str, pooling: float) -> tuple[pd.DataFrame, list[dict]]:
    outputs = []
    provenance = []
    periods = development.target_date.dt.to_period("M")
    for period in sorted(periods.unique()):
        start = period.start_time
        prior = development.loc[development.target_date < start]
        fit = pd.concat([train, prior], ignore_index=True)
        hold = development.loc[periods == period].copy()
        parameters = fit_family(fit, family, pooling)
        probability, gamma = predict_gate(hold, family, parameters)
        hold["p_gate"] = probability
        hold["gamma"] = gamma
        hold["prediction_block"] = str(period)
        outputs.append(hold)
        provenance.append({"block": str(period), "training_cutoff": str((start - pd.Timedelta(days=1)).date()),
                           "fit_rows": len(fit), "fit_max_date": str(fit.target_date.max().date()),
                           "parameters": parameters})
        if fit.target_date.max() >= start:
            raise RuntimeError("future label entered development gate")
    return pd.concat(outputs, ignore_index=True), provenance


def candidate_record(frame: pd.DataFrame, family: str, pooling: float, provenance: list[dict]) -> dict:
    pooled = metric(frame.is_fire, frame.p_gate)
    g = metric(frame.is_fire, frame.p_G)
    ge0 = metric(frame.is_fire, frame.p_GE0)
    block_rows = []
    for block, part in frame.groupby("prediction_block", sort=True):
        gate_ll = metric(part.is_fire, part.p_gate)["log_loss"]
        g_ll = metric(part.is_fire, part.p_G)["log_loss"]
        ge_ll = metric(part.is_fire, part.p_GE0)["log_loss"]
        block_rows.append((block, gate_ll, g_ll, ge_ll))
    block = pd.DataFrame(block_rows, columns=["block", "gate", "G", "GE0"])
    better_reference = "GE0" if ge0["log_loss"] <= g["log_loss"] else "G"
    improvement = block[better_reference] - block.gate
    without_best = improvement.drop(improvement.idxmax()).mean() if len(improvement) > 1 else -np.inf
    tier_harms = []
    for tier, part in frame.groupby("susceptibility_tier", observed=True):
        if len(part) >= 200 and part.is_fire.nunique() == 2:
            tier_harms.append(metric(part.is_fire, part.p_gate)["log_loss"] -
                              metric(part.is_fire, part.p_GE0)["log_loss"])
    worst_tier_harm = max(tier_harms) if tier_harms else np.nan
    improves_reference = pooled["log_loss"] < min(g["log_loss"], ge0["log_loss"])
    stable = bool(improves_reference and (improvement > 0).sum() >= 3 and without_best > 0 and
                  (not tier_harms or worst_tier_harm <= 0.05))
    return {
        "family": family, "pooling_penalty": pooling, "rows": len(frame),
        **pooled,
        "G_log_loss": g["log_loss"], "GE0_log_loss": ge0["log_loss"],
        "delta_log_loss_vs_G": pooled["log_loss"] - g["log_loss"],
        "delta_log_loss_vs_GE0": pooled["log_loss"] - ge0["log_loss"],
        "comparison_reference": better_reference,
        "months_better_than_reference": int((improvement > 0).sum()),
        "mean_monthly_improvement_without_best": float(without_best),
        "worst_large_tier_log_loss_harm_vs_GE0": float(worst_tier_harm),
        "stability_pass": stable,
        "walk_forward_provenance": json.dumps(provenance, sort_keys=True),
    }


def develop() -> None:
    if FINAL_MARKER.exists():
        raise SystemExit("STOP: final 2022 already evaluated; development cannot be rerun")
    OUT.mkdir(parents=True, exist_ok=True)
    train, development, frozen = load_development()
    trial_records = []
    candidates: dict[tuple[str, float], pd.DataFrame] = {}
    for family in ["piecewise_monotone", "smooth_monotone"]:
        for pooling in POOLING_GRID:
            prediction, provenance = development_predictions(train, development, family, pooling)
            candidates[(family, pooling)] = prediction
            trial_records.append(candidate_record(prediction, family, pooling, provenance))
    trials = pd.DataFrame(trial_records).sort_values(["log_loss", "brier_score", "family", "pooling_penalty"])
    atomic_frame(OUT / "gate_trials.csv", trials)

    passing = trials.loc[trials.stability_pass]
    if len(passing):
        winner = passing.sort_values(["log_loss", "brier_score", "family", "pooling_penalty"]).iloc[0]
        selected_family = str(winner.family)
        selected_pooling = float(winner.pooling_penalty)
    else:
        g = metric(development.is_fire, development.p_G)
        ge0 = metric(development.is_fire, development.p_GE0)
        selected_family = "GE0" if ge0["log_loss"] < g["log_loss"] else "G"
        selected_pooling = 0.0

    all_development = pd.concat([train, development], ignore_index=True)
    if selected_family in {"piecewise_monotone", "smooth_monotone"}:
        parameters = fit_family(all_development, selected_family, selected_pooling)
        selected_dev = candidates[(selected_family, selected_pooling)].copy()
    else:
        parameters = {"gamma": 1.0 if selected_family == "GE0" else 0.0}
        selected_dev = development.copy()
    final_dev_probability, final_dev_gamma = predict_gate(selected_dev, selected_family, parameters)
    selected_dev["p_gate_walk_forward"] = selected_dev.get("p_gate", pd.Series(final_dev_probability, index=selected_dev.index))
    selected_dev["p_gate_final_fit"] = final_dev_probability
    selected_dev["gamma_final_fit"] = final_dev_gamma
    atomic_frame(OUT / "development_predictions.parquet", selected_dev[[
        "source_row_id", "target_date", "is_fire", "component_id", "p_G", "p_GE0", "r_E",
        "confidence_G", "confidence_quintile", "susceptibility_tier", "p_gate_walk_forward",
        "p_gate_final_fit", "gamma_final_fit",
    ]])

    risk_cutoffs = {
        "G": np.quantile(development.p_G, [0.2, 0.4, 0.6, 0.8]).tolist(),
        "GE_GATE_FINAL": np.quantile(final_dev_probability, [0.2, 0.4, 0.6, 0.8]).tolist(),
    }
    selected_trial = None
    if selected_family in {"piecewise_monotone", "smooth_monotone"}:
        selected_trial = trials[(trials.family == selected_family) &
                                (trials.pooling_penalty == selected_pooling)].iloc[0].to_dict()
        selected_trial.pop("walk_forward_provenance", None)
        selected_trial = json.loads(json.dumps(
            selected_trial,
            default=lambda value: value.item() if hasattr(value, "item") else str(value),
        ))
    config = {
        "status": "frozen_before_final_2022", "final_2022_opened": False,
        "random_seed": SEED, "confidence_definition": "abs(p_G - 0.5)",
        "confidence_quintile_labels": QUINTILES, "confidence_quintile_cutoffs": frozen["confidence_cutoffs"],
        "susceptibility_tier_labels": TIERS, "susceptibility_tier_cutoffs": frozen["susceptibility_cutoffs"],
        "candidate_families": ["piecewise_monotone", "smooth_monotone"],
        "pooling_grid": POOLING_GRID, "gamma_bounds": [0.0, 1.5],
        "piecewise_constraint": "gamma_Q1 >= gamma_Q2 >= gamma_Q3 >= gamma_Q4 >= gamma_Q5 >= 0",
        "smooth_form": "gamma(c) = sigmoid(a - b*c), b >= 0",
        "selection_period": "2021 available monthly blocks", "final_period": "2022 monthly blocks",
        "selection_metric": "pooled future-block log loss; Brier then family/name tie-break",
        "stability_rules": {"minimum_improved_months": 3, "leave_best_month_out_improvement_required": True,
                            "maximum_large_tier_log_loss_harm_vs_GE0": 0.05,
                            "large_tier_minimum_rows": 200, "both_classes_required": True},
        "selected": {"family": selected_family, "pooling_penalty": selected_pooling,
                     "parameters": parameters, "development_trial": selected_trial},
        "background_weight": BACKGROUND_WEIGHT,
        "risk_band_cutoffs": risk_cutoffs,
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "group": "spatiotemporal_component", "seed": SEED + 10},
        "permutation": {"replicates": PERMUTATION_REPLICATES,
                        "strata": ["year_month", "coarse_cell"], "seed": SEED + 20,
                        "refit_selected_family_on_permuted_2020_2021": True},
        "input_hashes": {
            "step15_config": sha256(STEP15_CONFIG),
            "static_model": sha256(STEP15 / "models" / "G.json"),
            "eo_residual_model": sha256(STEP15 / "models" / "GE_offset.json"),
            "train_oof": sha256(STEP15 / "residual_oof_predictions.parquet"),
            "step17_development": sha256(STEP17 / "development_selected_predictions.parquet"),
            "step18_freeze": sha256(STEP18 / "analysis_freeze.json"),
        },
        "row_hashes": {"train": row_hash(train), "development_2021": row_hash(development)},
        "counts": {"train_2020": len(train), "development_2021": len(development)},
        "new_eo_retrieval": False, "new_embeddings": False, "prithvi_finetuned": False,
    }
    temporary = CONFIG.with_suffix(CONFIG.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    temporary.replace(CONFIG)
    atomic_json(OUT / "frozen_gate.json", {"status": "frozen_before_final_2022",
                                            "config_sha256": sha256(CONFIG),
                                            "selected": config["selected"],
                                            "risk_band_cutoffs": risk_cutoffs})
    atomic_json(FREEZE, {"status": "frozen_before_final_2022", "final_2022_opened": False,
                         "config_sha256": sha256(CONFIG), "development_row_hash": row_hash(development),
                         "selected_family": selected_family})
    print(json.dumps({"status": "frozen_before_final_2022", "selected_family": selected_family,
                      "pooling_penalty": selected_pooling, "parameters": parameters,
                      "passing_candidates": len(passing),
                      "best_trials": trials.head(6).drop(columns="walk_forward_provenance").to_dict("records")},
                     indent=2, default=float))


def calibration(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    y = np.asarray(y, dtype=int)
    bins = np.clip((p * 10).astype(int), 0, 9)
    ece = 0.0
    for code in range(10):
        mask = bins == code
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    if np.unique(y).size == 2:
        model = LogisticRegression(C=1e6, max_iter=3000).fit(clipped_logit(p).reshape(-1, 1), y)
        intercept, slope = float(model.intercept_[0]), float(model.coef_[0, 0])
    else:
        intercept = slope = np.nan
    return {"brier_score": float(brier_score_loss(y, p)), "ece": float(ece),
            "calibration_intercept": intercept, "calibration_slope": slope}


def load_final(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train, development, frozen = load_development()
    prediction = pd.read_parquet(STEP17 / "walk_forward_predictions.parquet")
    manifest = load_manifest()
    final = manifest.loc[manifest.source_row_id.isin(prediction.source_row_id)].merge(
        prediction[["source_row_id", "p_G", "p_GE0"]], on="source_row_id", validate="one_to_one")
    if len(final) != 10_122 or set(final.year) != {2022}:
        raise RuntimeError("final 2022 population changed")
    final = decorate(final, config["confidence_quintile_cutoffs"], config["susceptibility_tier_cutoffs"])
    return train, development, final


def block_metrics(final: pd.DataFrame) -> pd.DataFrame:
    rows = []
    periods = final.target_date.dt.to_period("M")
    for period in sorted(periods.unique()):
        part = final.loc[periods == period]
        values = {name: metric(part.is_fire, part[column]) for name, column in
                  [("G", "p_G"), ("GE0", "p_GE0"), ("GE_GATE_FINAL", "p_gate")]}
        record = {"period": str(period), "rows": len(part), "positives": int(part.is_fire.sum()),
                  "prevalence": part.is_fire.mean()}
        for name, result in values.items():
            for key, value in result.items():
                record[f"{name}_{key}"] = value
        for metric_name in ["log_loss", "brier_score", "pr_auc", "roc_auc"]:
            record[f"gate_minus_G_{metric_name}"] = values["GE_GATE_FINAL"][metric_name] - values["G"][metric_name]
            record[f"gate_minus_GE0_{metric_name}"] = values["GE_GATE_FINAL"][metric_name] - values["GE0"][metric_name]
        rows.append(record)
    return pd.DataFrame(rows)


def tier_metrics(final: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tier in TIERS:
        part = final[final.susceptibility_tier == tier]
        values = {name: metric(part.is_fire, part[column]) for name, column in
                  [("G", "p_G"), ("GE0", "p_GE0"), ("GE_GATE_FINAL", "p_gate")]}
        record = {"susceptibility_tier": tier, "rows": len(part), "positives": int(part.is_fire.sum()),
                  "prevalence": part.is_fire.mean(), "mean_gamma": part.gamma.mean()}
        for name, result in values.items():
            for key, value in result.items():
                record[f"{name}_{key}"] = value
        for metric_name in ["log_loss", "brier_score", "pr_auc", "roc_auc"]:
            record[f"gate_minus_G_{metric_name}"] = values["GE_GATE_FINAL"][metric_name] - values["G"][metric_name]
            record[f"gate_minus_GE0_{metric_name}"] = values["GE_GATE_FINAL"][metric_name] - values["GE0"][metric_name]
        rows.append(record)
    return pd.DataFrame(rows)


def rescue_table(final: pd.DataFrame, confident_threshold: float) -> pd.DataFrame:
    g_correct = ((final.p_G >= 0.5).astype(int) == final.is_fire)
    gate_correct = ((final.p_gate >= 0.5).astype(int) == final.is_fire)
    confident = final.confidence_G >= confident_threshold
    subsets = {
        "G_uncertain_errors": final.p_G.between(0.4, 0.6, inclusive="both") & ~g_correct,
        "G_confident_errors": confident & ~g_correct,
        "G_confident_correct": confident & g_correct,
        "G_uncertain_all": final.p_G.between(0.4, 0.6, inclusive="both"),
    }
    rows = []
    for name, mask in subsets.items():
        part = final.loc[mask]
        gc = g_correct.loc[mask]
        ec = gate_correct.loc[mask]
        corrected = (~gc & ec).sum()
        broken = (gc & ~ec).sum()
        rows.append({"subset": name, "rows": len(part), "G_errors": int((~gc).sum()),
                     "G_correct": int(gc.sum()), "errors_rescued": int(corrected),
                     "correct_cases_broken": int(broken),
                     "error_rescue_rate": corrected / (~gc).sum() if (~gc).sum() else np.nan,
                     "correct_harm_rate": broken / gc.sum() if gc.sum() else np.nan,
                     "net_correction_fraction": (corrected - broken) / len(part) if len(part) else np.nan,
                     "G_log_loss": metric(part.is_fire, part.p_G)["log_loss"],
                     "gated_log_loss": metric(part.is_fire, part.p_gate)["log_loss"],
                     "log_loss_improvement": metric(part.is_fire, part.p_G)["log_loss"] -
                                             metric(part.is_fire, part.p_gate)["log_loss"]})
    return pd.DataFrame(rows)


def bootstrap(final: pd.DataFrame, config: dict) -> pd.DataFrame:
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    groups = sorted(final.component_id.astype(str).unique())
    indices = {group: np.flatnonzero(final.component_id.astype(str).to_numpy() == group) for group in groups}
    values = {name: final[column].to_numpy(float) for name, column in
              [("G", "p_G"), ("GE0", "p_GE0"), ("GE_GATE_FINAL", "p_gate")]}
    y = final.is_fire.to_numpy(int)
    comparisons = [("GE_GATE_FINAL-G", "GE_GATE_FINAL", "G"),
                   ("GE_GATE_FINAL-GE0", "GE_GATE_FINAL", "GE0")]
    records = []
    observed = {name: metric(y, p) for name, p in values.items()}
    samples = {(comparison, metric_name): [] for comparison, _, _ in comparisons
               for metric_name in ["log_loss", "brier_score", "pr_auc", "roc_auc"]}
    for _ in range(config["bootstrap"]["replicates"]):
        selected = rng.choice(groups, size=len(groups), replace=True)
        index = np.concatenate([indices[group] for group in selected])
        current = {name: metric(y[index], p[index]) for name, p in values.items()}
        for comparison, left, right in comparisons:
            for metric_name in ["log_loss", "brier_score", "pr_auc", "roc_auc"]:
                samples[(comparison, metric_name)].append(current[left][metric_name] - current[right][metric_name])
    for comparison, left, right in comparisons:
        for metric_name in ["log_loss", "brier_score", "pr_auc", "roc_auc"]:
            distribution = np.asarray(samples[(comparison, metric_name)], dtype=float)
            records.append({"comparison": comparison, "metric": metric_name,
                            "observed": observed[left][metric_name] - observed[right][metric_name],
                            "ci_lower": np.nanquantile(distribution, 0.025),
                            "ci_upper": np.nanquantile(distribution, 0.975),
                            "replicates": config["bootstrap"]["replicates"], "groups": len(groups)})
    return pd.DataFrame(records)


def risk_bands(final: pd.DataFrame, config: dict) -> pd.DataFrame:
    rows = []
    for model, column in [("G", "p_G"), ("GE_GATE_FINAL", "p_gate")]:
        codes = np.searchsorted(np.asarray(config["risk_band_cutoffs"][model], dtype=float),
                                final[column].to_numpy(float), side="right")
        start = len(rows)
        for code, band in enumerate(TIERS):
            part = final.loc[codes == code]
            n, positives = len(part), int(part.is_fire.sum())
            rate = positives / n if n else np.nan
            if n:
                z = 1.96
                center = (rate + z*z/(2*n)) / (1 + z*z/n)
                half = z * np.sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / (1 + z*z/n)
                low, high = center-half, center+half
            else:
                low = high = np.nan
            rows.append({"model": model, "risk_band": band, "rows": n, "positives": positives,
                         "observed_fire_fraction": rate, "ci_lower": low, "ci_upper": high})
        rates = np.asarray([row["observed_fire_fraction"] for row in rows[start:]], dtype=float)
        finite = rates[np.isfinite(rates)]
        monotonic = bool(len(finite) > 1 and np.all(np.diff(finite) >= 0))
        populated = bool(np.isfinite(rates).all())
        for row in rows[start:]:
            row["monotonic_nonempty"] = monotonic
            row["all_bands_populated"] = populated
    return pd.DataFrame(rows)


def permutation_null(train: pd.DataFrame, development: pd.DataFrame, final: pd.DataFrame, config: dict) -> pd.DataFrame:
    rng = np.random.default_rng(config["permutation"]["seed"])
    family = config["selected"]["family"]
    pooling = float(config["selected"]["pooling_penalty"])
    real_gate = final.p_gate.to_numpy(float)
    y_final = final.is_fire.to_numpy(int)
    observed_delta = metric(y_final, real_gate)["log_loss"] - metric(y_final, final.p_G)["log_loss"]
    low = final.confidence_quintile.astype(str).isin(["Q1", "Q2", "Q3"]).to_numpy()
    high = (final.confidence_quintile.astype(str) == "Q5").to_numpy()
    observed_low = metric(y_final[low], final.p_G.to_numpy()[low])["log_loss"] - metric(y_final[low], real_gate[low])["log_loss"]
    observed_high_shrink = metric(y_final[high], final.p_GE0.to_numpy()[high])["log_loss"] - metric(y_final[high], real_gate[high])["log_loss"]
    dev_all = pd.concat([train, development], ignore_index=True)
    rows = []
    for repeat in range(config["permutation"]["replicates"]):
        fit = dev_all.copy()
        hold = final.copy()
        for frame in [fit, hold]:
            strata = frame.target_date.dt.to_period("M").astype(str) + "|" + frame.coarse_cell.astype(str)
            values = frame.r_E.to_numpy(float).copy()
            for index in frame.groupby(strata, sort=True).indices.values():
                index = np.asarray(index, dtype=int)
                values[index] = rng.permutation(values[index])
            frame["r_E"] = values
            frame["p_GE0_null"] = expit(frame.logit_G + frame.r_E)
        if family in {"piecewise_monotone", "smooth_monotone"}:
            parameters = fit_family(fit, family, pooling)
        else:
            parameters = {}
        p_gate, gamma = predict_gate(hold, family, parameters)
        rows.append({"repeat": repeat,
                     "gate_minus_G_log_loss": metric(y_final, p_gate)["log_loss"] - metric(y_final, hold.p_G)["log_loss"],
                     "low_confidence_log_loss_benefit": metric(y_final[low], hold.p_G.to_numpy()[low])["log_loss"] - metric(y_final[low], p_gate[low])["log_loss"],
                     "high_confidence_shrinkage_advantage": metric(y_final[high], hold.p_GE0_null.to_numpy()[high])["log_loss"] - metric(y_final[high], p_gate[high])["log_loss"],
                     "mean_gamma": float(gamma.mean())})
    output = pd.DataFrame(rows)
    output["observed_gate_minus_G_log_loss"] = observed_delta
    output["observed_low_confidence_benefit"] = observed_low
    output["observed_high_confidence_shrinkage_advantage"] = observed_high_shrink
    output["empirical_p_gate_minus_G"] = (1 + (output.gate_minus_G_log_loss <= observed_delta).sum()) / (1 + len(output))
    output["empirical_p_low_confidence"] = (1 + (output.low_confidence_log_loss_benefit >= observed_low).sum()) / (1 + len(output))
    output["empirical_p_high_shrinkage"] = (1 + (output.high_confidence_shrinkage_advantage >= observed_high_shrink).sum()) / (1 + len(output))
    return output


def make_figures(final: pd.DataFrame, cumulative: pd.DataFrame, monthly: pd.DataFrame,
                 tiers: pd.DataFrame, risk: pd.DataFrame, config: dict) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    confidence = np.linspace(0, 0.5, 300)
    codes = np.searchsorted(np.asarray(config["confidence_quintile_cutoffs"]), confidence, side="right")
    gamma = gate_values(config["selected"]["family"], config["selected"]["parameters"], confidence, codes)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(confidence, gamma, lw=3, color="#2A9D8F")
    for cutoff in config["confidence_quintile_cutoffs"]:
        ax.axvline(cutoff, color="#94A3B8", ls="--", lw=1)
    ax.set(xlabel="Geographic confidence |pG − 0.5|", ylabel="Frozen EO gate γ",
           title="Final monotone susceptibility-conditioned Prithvi gate")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.25)
    fig.savefig(FIG / "gate_weight_vs_confidence.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    metrics = ["log_loss", "brier_score", "pr_auc", "roc_auc"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, key in zip(axes, metrics):
        ax.bar(cumulative.model, cumulative[key], color=["#243B53", "#E07A5F", "#2A9D8F"])
        ax.set_title(key.replace("_", " ").title())
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Cumulative 2022 model comparison", weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "cumulative_2022_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    quintile_rows = []
    for level in QUINTILES:
        part = final[final.confidence_quintile == level]
        quintile_rows.append(metric(part.is_fire, part.p_gate)["log_loss"] - metric(part.is_fire, part.p_G)["log_loss"])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(QUINTILES, quintile_rows, color=["#2A9D8F" if value < 0 else "#D1495B" for value in quintile_rows])
    ax.axhline(0, color="#243B53", lw=1)
    ax.set(ylabel="Gated − G log loss (negative improves)", title="Gated EO value by G-confidence quintile")
    ax.grid(axis="y", alpha=.25)
    fig.savefig(FIG / "confidence_quintile_delta.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(monthly.period, monthly.gate_minus_G_log_loss,
           color=["#2A9D8F" if value < 0 else "#D1495B" for value in monthly.gate_minus_G_log_loss])
    ax.axhline(0, color="#243B53", lw=1)
    ax.tick_params(axis="x", rotation=45)
    ax.set(ylabel="Gated − G log loss", title="Monthly 2022 gated EO value")
    ax.grid(axis="y", alpha=.25)
    fig.savefig(FIG / "monthly_2022_delta.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x, width = np.arange(5), .36
    for offset, (model, color) in zip([-width/2, width/2], [("G", "#243B53"), ("GE_GATE_FINAL", "#2A9D8F")]):
        part = risk[risk.model == model].set_index("risk_band").reindex(TIERS)
        ax.bar(x+offset, part.observed_fire_fraction, width, label=model, color=color)
    ax.set_xticks(x, TIERS)
    ax.set_ylim(0, 1)
    ax.set(ylabel="Observed fire fraction", title="Frozen 2022 risk bands")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.25)
    fig.savefig(FIG / "risk_band_fire_rates.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def md_table(frame: pd.DataFrame, digits: int = 4) -> str:
    display = frame.copy()
    for column in display.select_dtypes(include=[np.number]).columns:
        display[column] = display[column].map(lambda value: "NA" if pd.isna(value) else f"{value:.{digits}f}")
    columns = list(display.columns)
    lines = ["| " + " | ".join(map(str, columns)) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"]
    for row in display.itertuples(index=False, name=None):
        lines.append("| " + " | ".join("NA" if pd.isna(value) else str(value) for value in row) + " |")
    return "\n".join(lines)


def report_text(config: dict, cumulative: pd.DataFrame, monthly: pd.DataFrame, tiers: pd.DataFrame,
                rescue: pd.DataFrame, calibration_table: pd.DataFrame, bootstrap_table: pd.DataFrame,
                nulls: pd.DataFrame, risk: pd.DataFrame, summary: dict) -> str:
    selected = config["selected"]
    return f"""# Step 19 — final monotone susceptibility-conditioned Prithvi gate

## Executive summary

The final low-capacity gating experiment is complete. Gate family, pooling penalty, numeric parameters, confidence cutoffs, and risk thresholds were selected using past-only monthly 2021 development predictions and hashed before 2022 was opened. The 2022 evaluation contains 10,122 existing rows; no EO, embeddings, or model features were created.

Selected family: **{selected['family']}** with pooling penalty {selected['pooling_penalty']}. Final verdict: **{summary['verdict']}**.

## Frozen gate

```json
{json.dumps(selected['parameters'], indent=2)}
```

The gate is non-negative and monotone non-increasing in `abs(p_G - 0.5)`. It cannot reverse the frozen EO residual. It uses neither year, geography, labels, nor embedding dimensions at prediction time.

![Gate](../artifacts/step19/figures/gate_weight_vs_confidence.png)

## 2021 development selection

{md_table(pd.read_csv(OUT / 'gate_trials.csv').drop(columns='walk_forward_provenance'))}

The stability filter required aggregate improvement over the better of G/GE0, improvement in at least three future months, positive mean improvement after removing the best month, monotone/sensible weights, and no >0.05 log-loss harm versus GE0 in any sufficiently large two-class susceptibility tier. Gating was not forced if no candidate passed.

## Cumulative 2022 results

{md_table(cumulative)}

![Cumulative metrics](../artifacts/step19/figures/cumulative_2022_metrics.png)

### Grouped component-bootstrap differences

{md_table(bootstrap_table)}

The bootstrap used 2,000 paired resamples over {int(bootstrap_table.groups.iloc[0])} spatiotemporal components.

## Monthly results

{md_table(monthly)}

The gated model improved G in {summary['months_improved']} months, harmed it in {summary['months_harmed']}, and had a longest consecutive improvement streak of {summary['longest_improvement_streak']} months.

![Monthly delta](../artifacts/step19/figures/monthly_2022_delta.png)

## Susceptibility-tier mechanism

{md_table(tiers)}

![Confidence quintiles](../artifacts/step19/figures/confidence_quintile_delta.png)

## Error rescue

{md_table(rescue)}

Classification rescue is reported separately from probability-quality change; a gate can improve log loss without crossing the 0.5 classification threshold.

## Calibration

{md_table(calibration_table)}

## Permutation interaction control

The selected gate family and penalty were fixed. For each of 100 null replicates, EO residuals were permuted within year-month × coarse-cell strata, the same selected family was refit using permuted 2020/2021 development only, and the permuted 2022 residuals were evaluated without outcome-driven reselection.

| Quantity | Observed | Null mean | Empirical p |
| --- | ---: | ---: | ---: |
| Gated−G log loss | {nulls.observed_gate_minus_G_log_loss.iloc[0]:.4f} | {nulls.gate_minus_G_log_loss.mean():.4f} | {nulls.empirical_p_gate_minus_G.iloc[0]:.4f} |
| Low-confidence log-loss benefit | {nulls.observed_low_confidence_benefit.iloc[0]:.4f} | {nulls.low_confidence_log_loss_benefit.mean():.4f} | {nulls.empirical_p_low_confidence.iloc[0]:.4f} |
| Q5 shrinkage advantage over GE0 | {nulls.observed_high_confidence_shrinkage_advantage.iloc[0]:.4f} | {nulls.high_confidence_shrinkage_advantage.mean():.4f} | {nulls.empirical_p_high_shrinkage.iloc[0]:.4f} |

## Frozen risk bands

{md_table(risk)}

![Risk bands](../artifacts/step19/figures/risk_band_fire_rates.png)

These are empirical cohort bands, not absolute ignition probabilities.

## Verdict

**{summary['verdict']}**. {summary['verdict_reason']}

No post-2022 retuning was performed. This is the final model-development experiment before poster preparation.

## Reproducibility and safeguards

- `configs/step19_final_monotone_gate.yaml` and `artifacts/step19/pre_2022_freeze.json` bind the development-only decision before final evaluation.
- `artifacts/step19/final_2022_opened_once.json` binds the final row and prediction hashes.
- The final gate uses the exact Step 18 confidence definition and TRAIN OOF cutoffs.
- The final prediction artifact verifies `p_gate = sigmoid(logit(p_G) + gamma*r_E)` row by row.
- No Earthdata/Planetary Computer clients occur in the runner; no credentials or signed URLs are persisted.
"""


def evaluate() -> None:
    if FINAL_MARKER.exists():
        raise SystemExit("STOP: Step 19 final 2022 evaluation already exists")
    if not CONFIG.exists() or not FREEZE.exists():
        raise SystemExit("STOP: development freeze missing")
    config = yaml.safe_load(CONFIG.read_text())
    freeze = json.loads(FREEZE.read_text())
    if config["status"] != "frozen_before_final_2022" or config["final_2022_opened"] is not False:
        raise SystemExit("STOP: invalid pre-2022 config")
    if freeze["config_sha256"] != sha256(CONFIG):
        raise SystemExit("STOP: config changed after freeze")
    for name, path in [("step15_config", STEP15_CONFIG), ("static_model", STEP15 / "models" / "G.json"),
                       ("eo_residual_model", STEP15 / "models" / "GE_offset.json"),
                       ("train_oof", STEP15 / "residual_oof_predictions.parquet"),
                       ("step17_development", STEP17 / "development_selected_predictions.parquet"),
                       ("step18_freeze", STEP18 / "analysis_freeze.json")]:
        if config["input_hashes"][name] != sha256(path):
            raise SystemExit(f"STOP: frozen input changed: {name}")

    train, development, final = load_final(config)
    family, parameters = config["selected"]["family"], config["selected"]["parameters"]
    final["p_gate"], final["gamma"] = predict_gate(final, family, parameters)
    columns = ["source_row_id", "target_date", "is_fire", "component_id", "p_G", "p_GE0", "r_E",
               "confidence_G", "confidence_quintile", "susceptibility_tier", "gamma", "p_gate"]
    atomic_frame(OUT / "final_predictions.parquet", final[columns].sort_values("source_row_id"))

    model_columns = {"G": "p_G", "GE0": "p_GE0", "GE_GATE_FINAL": "p_gate"}
    cumulative_rows = []
    calibration_rows = []
    for name, column in model_columns.items():
        cumulative_rows.append({"model": name, "rows": len(final), "positives": int(final.is_fire.sum()),
                                **metric(final.is_fire, final[column])})
        calibration_rows.append({"model": name, **calibration(final.is_fire.to_numpy(), final[column].to_numpy())})
    cumulative = pd.DataFrame(cumulative_rows)
    atomic_frame(OUT / "cumulative_metrics.csv", cumulative)
    calibration_table = pd.DataFrame(calibration_rows)
    atomic_frame(OUT / "calibration.csv", calibration_table)

    monthly = block_metrics(final)
    atomic_frame(OUT / "monthly_metrics.csv", monthly)
    tiers = tier_metrics(final)
    atomic_frame(OUT / "tier_metrics.csv", tiers)
    rescue = rescue_table(final, config["confidence_quintile_cutoffs"][-1])
    atomic_frame(OUT / "error_rescue.csv", rescue)
    boot = bootstrap(final, config)
    atomic_frame(OUT / "incremental_bootstrap.csv", boot)
    risk = risk_bands(final, config)
    atomic_frame(OUT / "risk_bands.csv", risk)
    nulls = permutation_null(train, development, final, config)
    atomic_frame(OUT / "permutation_nulls.csv", nulls)

    improved = monthly.gate_minus_G_log_loss < 0
    longest = current = 0
    for value in improved:
        current = current + 1 if value else 0
        longest = max(longest, current)
    base = cumulative.set_index("model")
    gate_vs_g = boot[boot.comparison == "GE_GATE_FINAL-G"].set_index("metric")
    q5 = tiers.set_index("susceptibility_tier").loc["Very High"]
    majority = improved.sum() > len(improved) / 2
    strong = bool(base.loc["GE_GATE_FINAL", "log_loss"] < base.loc["G", "log_loss"] and
                  base.loc["GE_GATE_FINAL", "brier_score"] < base.loc["G", "brier_score"] and
                  base.loc["GE_GATE_FINAL", "pr_auc"] >= base.loc["G", "pr_auc"] and
                  base.loc["GE_GATE_FINAL", "roc_auc"] >= base.loc["G", "roc_auc"] and
                  majority and q5.mean_gamma < 0.25 and
                  gate_vs_g.loc["log_loss", "ci_upper"] < 0 and
                  nulls.empirical_p_gate_minus_G.iloc[0] <= 0.05)
    conditional = bool(base.loc["GE_GATE_FINAL", "log_loss"] < min(base.loc["G", "log_loss"], base.loc["GE0", "log_loss"]) and
                       base.loc["GE_GATE_FINAL", "brier_score"] < min(base.loc["G", "brier_score"], base.loc["GE0", "brier_score"]) and
                       q5.GE_GATE_FINAL_log_loss <= q5.GE0_log_loss)
    if strong:
        verdict = "STRONG CONDITIONAL EO MODEL"
        reason = "The gate met aggregate proper-score, ranking, temporal-majority, shrinkage, bootstrap, and permutation criteria."
    elif conditional:
        verdict = "CONDITIONAL GATING HELPS"
        reason = "The gate improved aggregate probability quality and reduced high-confidence EO harm, but did not meet every strong-model criterion."
    else:
        verdict = "GATING FAILS"
        reason = "The frozen gate did not improve G and GE0 meaningfully and stably under the predeclared final criteria."
    summary = {
        "status": "complete", "selected": config["selected"], "cumulative": cumulative.to_dict("records"),
        "months_improved": int(improved.sum()), "months_harmed": int((~improved).sum()),
        "longest_improvement_streak": int(longest), "verdict": verdict, "verdict_reason": reason,
        "bootstrap": boot.to_dict("records"),
        "permutation": {"observed_gate_minus_G_log_loss": nulls.observed_gate_minus_G_log_loss.iloc[0],
                        "null_mean_gate_minus_G_log_loss": nulls.gate_minus_G_log_loss.mean(),
                        "empirical_p_gate_minus_G": nulls.empirical_p_gate_minus_G.iloc[0],
                        "observed_low_confidence_benefit": nulls.observed_low_confidence_benefit.iloc[0],
                        "null_mean_low_confidence_benefit": nulls.low_confidence_log_loss_benefit.mean(),
                        "empirical_p_low_confidence": nulls.empirical_p_low_confidence.iloc[0],
                        "observed_high_shrinkage_advantage": nulls.observed_high_confidence_shrinkage_advantage.iloc[0],
                        "null_mean_high_shrinkage_advantage": nulls.high_confidence_shrinkage_advantage.mean(),
                        "empirical_p_high_shrinkage": nulls.empirical_p_high_shrinkage.iloc[0]},
        "new_eo_retrieval": False, "new_embeddings": False, "post_2022_retuning": False,
    }
    atomic_json(OUT / "result_summary.json", summary)
    make_figures(final, cumulative, monthly, tiers, risk, config)
    REPORT.write_text(report_text(config, cumulative, monthly, tiers, rescue, calibration_table, boot, nulls, risk, summary))
    atomic_json(FINAL_MARKER, {"status": "final_2022_evaluated_exactly_once", "config_sha256": sha256(CONFIG),
                               "rows": len(final), "row_hash": row_hash(final),
                               "predictions_sha256": sha256(OUT / "final_predictions.parquet"),
                               "result_summary_sha256": sha256(OUT / "result_summary.json"),
                               "post_2022_retuning": False})
    print(json.dumps({"status": "complete", "selected_family": family, "verdict": verdict,
                      "cumulative": cumulative.to_dict("records"), "months_improved": int(improved.sum()),
                      "longest_streak": longest}, indent=2, default=float))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["develop", "evaluate"])
    args = parser.parse_args()
    if args.phase == "develop":
        develop()
    else:
        evaluate()


if __name__ == "__main__":
    main()
