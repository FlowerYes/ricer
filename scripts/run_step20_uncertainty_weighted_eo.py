#!/usr/bin/env python3
"""Step 20: low-capacity uncertainty-weighted geography + Prithvi fusion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "step20"
REPORT = ROOT / "reports" / "step20_uncertainty_weighted_eo.md"
MANIFEST = ROOT / "artifacts" / "step15" / "backtest_manifest.csv"
TRAIN_PRED = ROOT / "artifacts" / "step15" / "residual_oof_predictions.parquet"
DEV_PRED = ROOT / "artifacts" / "step17" / "development_selected_predictions.parquet"
FINAL_PRED = ROOT / "artifacts" / "step17" / "walk_forward_predictions.parquet"
STEP15_CONFIG = ROOT / "configs" / "step15_hierarchical_hazard_frozen.yaml"
STEP18_FREEZE = ROOT / "artifacts" / "step18" / "analysis_freeze.json"
STEP12_CONFIG = ROOT / "configs" / "step12_two_stage_final_models.yaml"
STEP12_OOF = ROOT / "artifacts" / "step12" / "oof_predictions.parquet"
STEP12_MODEL_E = ROOT / "artifacts" / "step12" / "models" / "model_E.json"
EMBEDDINGS = ROOT / "artifacts" / "step9" / "v2_full_embeddings.parquet"
FREEZE = OUT / "frozen_model.json"
PRE_FREEZE = OUT / "pre_2022_freeze.json"
FINAL_MARKER = OUT / "final_2022_opened_once.json"

LAMBDA_GRID = [0.25, 0.50, 0.75, 1.00, 1.50]
KAPPA_GRID = [0.5, 1.0, 2.0]
ALPHA_GRID = [0.25, 0.50, 0.75, 1.00]
QUINTILES = ["Q1", "Q2", "Q3", "Q4", "Q5"]
TIERS = ["Very Low", "Low", "Moderate", "High", "Very High"]
EPS = 1e-6
SEED = 20262001
BOOTSTRAP_REPLICATES = 2000
PERMUTATION_REPLICATES = 200


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_hash(frame: pd.DataFrame) -> str:
    values = np.sort(frame.source_row_id.astype(np.int64).to_numpy())
    return hashlib.sha256(values.tobytes()).hexdigest()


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


def clipped_logit(values: Iterable[float]) -> np.ndarray:
    return logit(np.clip(np.asarray(values, dtype=float), EPS, 1 - EPS))


def probability_metrics(y: Iterable[int], probability: Iterable[float]) -> dict[str, float]:
    target = np.asarray(y, dtype=np.int8)
    p = np.clip(np.asarray(probability, dtype=float), EPS, 1 - EPS)
    if len(target) == 0:
        return {"log_loss": np.nan, "brier_score": np.nan, "pr_auc": np.nan, "roc_auc": np.nan}
    result = {
        "log_loss": float(log_loss(target, p, labels=[0, 1])),
        "brier_score": float(brier_score_loss(target, p)),
        "pr_auc": np.nan,
        "roc_auc": np.nan,
    }
    if np.unique(target).size == 2:
        result["pr_auc"] = float(average_precision_score(target, p))
        result["roc_auc"] = float(roc_auc_score(target, p))
    return result


def assign(values: Iterable[float], cutoffs: list[float], labels: list[str]) -> pd.Categorical:
    codes = np.searchsorted(np.asarray(cutoffs, dtype=float), np.asarray(values, dtype=float), side="right")
    return pd.Categorical.from_codes(codes, labels, ordered=True)


def uncertainty(p_g: Iterable[float]) -> np.ndarray:
    p = np.clip(np.asarray(p_g, dtype=float), EPS, 1 - EPS)
    return 4.0 * p * (1.0 - p)


def normalized_entropy(p_g: Iterable[float]) -> np.ndarray:
    p = np.clip(np.asarray(p_g, dtype=float), EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2.0)


def candidate_probability(frame: pd.DataFrame, family: str, parameter: float,
                          kappa: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    u = frame.u_G.to_numpy(float)
    if family == "U1":
        multiplier = float(parameter) * np.power(u, float(kappa))
        probability = expit(frame.z_G.to_numpy(float) + multiplier * frame.r_E.to_numpy(float))
    elif family == "U2":
        multiplier = np.clip(float(parameter) * u, 0.0, 1.0)
        probability = (1.0 - multiplier) * frame.p_G.to_numpy(float) + multiplier * frame.p_E.to_numpy(float)
    elif family == "U3":
        eo_confidence = 2.0 * np.abs(frame.p_E.to_numpy(float) - 0.5)
        multiplier = float(parameter) * np.power(u, float(kappa)) * eo_confidence
        probability = expit(frame.z_G.to_numpy(float) + multiplier * frame.r_E.to_numpy(float))
    else:
        raise ValueError(f"unknown family {family}")
    return np.clip(probability, EPS, 1 - EPS), multiplier


def candidate_grid() -> list[dict]:
    rows = []
    for family in ["U1", "U3"]:
        for lam in LAMBDA_GRID:
            for kappa in KAPPA_GRID:
                rows.append({"family": family, "lambda": lam, "alpha": np.nan, "kappa": kappa})
    for alpha in ALPHA_GRID:
        rows.append({"family": "U2", "lambda": np.nan, "alpha": alpha, "kappa": np.nan})
    return rows


def load_manifest() -> pd.DataFrame:
    frame = pd.read_csv(MANIFEST)
    frame.target_date = pd.to_datetime(frame.target_date)
    return frame


def frozen_cutoffs() -> tuple[list[float], list[float]]:
    step18 = json.loads(STEP18_FREEZE.read_text())
    step15 = yaml.safe_load(STEP15_CONFIG.read_text())
    return (list(map(float, step18["certainty_internal_cutoffs"])),
            list(map(float, step15["susceptibility_tier_cutoffs"])))


def standalone_p_e(ids: Iterable[int]) -> pd.DataFrame:
    wanted = pd.DataFrame({"source_row_id": np.asarray(list(ids), dtype=np.int64)})
    table = pd.read_parquet(EMBEDDINGS, columns=["source_row_id", "t4_embedding"])
    table = wanted.merge(table, on="source_row_id", validate="one_to_one")
    matrix = np.stack(table.t4_embedding).astype(np.float32, copy=False)
    if matrix.shape != (len(table), 192) or not np.isfinite(matrix).all():
        raise RuntimeError("existing embedding artifact failed exact shape/finite check")
    config = yaml.safe_load(STEP12_CONFIG.read_text())
    names = list(config["base_models"]["E"]["feature_names"])
    if len(names) != 192:
        raise RuntimeError("frozen standalone E model feature contract changed")
    booster = xgb.Booster()
    booster.load_model(STEP12_MODEL_E)
    probability = booster.predict(xgb.DMatrix(matrix, feature_names=names))
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise RuntimeError("standalone Prithvi probability failed validation")
    return pd.DataFrame({"source_row_id": table.source_row_id.astype(np.int64), "p_E": probability.astype(float)})


def decorate(frame: pd.DataFrame, confidence_cutoffs: list[float],
             susceptibility_cutoffs: list[float]) -> pd.DataFrame:
    result = frame.copy()
    result["p_G"] = np.clip(result.p_G.astype(float), EPS, 1 - EPS)
    result["p_GE0"] = np.clip(result.p_GE0.astype(float), EPS, 1 - EPS)
    result["p_E"] = np.clip(result.p_E.astype(float), EPS, 1 - EPS)
    result["z_G"] = clipped_logit(result.p_G)
    result["r_E"] = clipped_logit(result.p_GE0) - result.z_G
    result["u_G"] = uncertainty(result.p_G)
    result["entropy_G"] = normalized_entropy(result.p_G)
    result["confidence_G"] = np.abs(result.p_G - 0.5)
    result["confidence_quintile"] = assign(result.confidence_G, confidence_cutoffs, QUINTILES)
    result["susceptibility_tier"] = assign(result.p_G, susceptibility_cutoffs, TIERS)
    return result


def load_train_development() -> tuple[pd.DataFrame, pd.DataFrame, list[float], list[float]]:
    manifest = load_manifest()
    confidence_cutoffs, susceptibility_cutoffs = frozen_cutoffs()
    oof = pd.read_parquet(TRAIN_PRED).rename(columns={"p_GE_offset": "p_GE0"})
    p_e_oof = pd.read_parquet(STEP12_OOF, columns=["source_row_id", "p_E"])
    train = manifest.loc[manifest.step15_role == "train"].merge(
        oof[["source_row_id", "p_G", "p_GE0"]], on="source_row_id", validate="one_to_one").merge(
        p_e_oof, on="source_row_id", validate="one_to_one")
    development_prediction = pd.read_parquet(DEV_PRED)
    development = manifest.loc[manifest.source_row_id.isin(development_prediction.source_row_id)].merge(
        development_prediction[["source_row_id", "p_G", "p_GE0"]],
        on="source_row_id", validate="one_to_one")
    development = development.merge(standalone_p_e(development.source_row_id),
                                    on="source_row_id", validate="one_to_one")
    if len(train) != 77_916 or len(development) != 12_771:
        raise RuntimeError("Step 20 development population changed")
    if set(train.year) != {2020} or set(development.year) != {2021}:
        raise RuntimeError("Step 20 temporal boundary changed")
    return (decorate(train, confidence_cutoffs, susceptibility_cutoffs),
            decorate(development, confidence_cutoffs, susceptibility_cutoffs),
            confidence_cutoffs, susceptibility_cutoffs)


def selected_probability(frame: pd.DataFrame, selected: dict) -> tuple[np.ndarray, np.ndarray]:
    parameter = selected["alpha"] if selected["family"] == "U2" else selected["lambda"]
    return candidate_probability(frame, selected["family"], float(parameter), selected.get("kappa"))


def development() -> None:
    if FINAL_MARKER.exists():
        raise SystemExit("STOP: Step 20 final 2022 has already been evaluated")
    if FREEZE.exists() or PRE_FREEZE.exists():
        raise SystemExit("STOP: Step 20 development is already frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    train, dev, confidence_cutoffs, susceptibility_cutoffs = load_train_development()
    g_metrics = probability_metrics(dev.is_fire, dev.p_G)
    ge_metrics = probability_metrics(dev.is_fire, dev.p_GE0)
    records = []
    periods = dev.target_date.dt.to_period("M")
    for candidate in candidate_grid():
        parameter = candidate["alpha"] if candidate["family"] == "U2" else candidate["lambda"]
        p, multiplier = candidate_probability(dev, candidate["family"], float(parameter), candidate["kappa"])
        result = probability_metrics(dev.is_fire, p)
        monthly_delta = []
        for period in sorted(periods.unique()):
            mask = periods == period
            monthly_delta.append(probability_metrics(dev.loc[mask, "is_fire"], p[mask])["log_loss"] -
                                 probability_metrics(dev.loc[mask, "is_fire"], dev.loc[mask, "p_G"])["log_loss"])
        records.append({**candidate, "rows": len(dev), **result,
                        "delta_log_loss_vs_G": result["log_loss"] - g_metrics["log_loss"],
                        "delta_brier_vs_G": result["brier_score"] - g_metrics["brier_score"],
                        "delta_log_loss_vs_GE0": result["log_loss"] - ge_metrics["log_loss"],
                        "delta_brier_vs_GE0": result["brier_score"] - ge_metrics["brier_score"],
                        "mean_effective_multiplier": float(multiplier.mean()),
                        "months_better_than_G": int((np.asarray(monthly_delta) < 0).sum()),
                        "months_harmed_vs_G": int((np.asarray(monthly_delta) > 0).sum())})
    grid = pd.DataFrame(records).sort_values(
        ["log_loss", "brier_score", "family", "lambda", "alpha", "kappa"], na_position="last").reset_index(drop=True)
    atomic_frame(OUT / "model_grid.csv", grid)
    winner = grid.iloc[0]
    selected = {
        "family": str(winner.family),
        "lambda": None if pd.isna(winner["lambda"]) else float(winner["lambda"]),
        "alpha": None if pd.isna(winner.alpha) else float(winner.alpha),
        "kappa": None if pd.isna(winner.kappa) else float(winner.kappa),
        "development_metrics": {key: float(winner[key]) for key in ["log_loss", "brier_score", "pr_auc", "roc_auc"]},
    }
    p_selected, multiplier = selected_probability(dev, selected)
    dev_output = dev[["source_row_id", "target_date", "is_fire", "component_id", "coarse_cell",
                      "p_G", "p_GE0", "p_E", "z_G", "r_E", "u_G", "entropy_G",
                      "confidence_quintile", "susceptibility_tier"]].copy()
    dev_output["effective_eo_multiplier"] = multiplier
    dev_output["p_U_FINAL"] = p_selected
    atomic_frame(OUT / "development_predictions.parquet", dev_output)

    shrink_rows = []
    for level in QUINTILES:
        part = dev.loc[dev.confidence_quintile == level]
        if len(part):
            objective = lambda gamma: probability_metrics(
                part.is_fire, expit(part.z_G + gamma * part.r_E))["log_loss"]
            optimum = minimize_scalar(objective, bounds=(0.0, 1.5), method="bounded")
            gamma, optimum_loss = float(optimum.x), float(optimum.fun)
        else:
            gamma = optimum_loss = np.nan
        shrink_rows.append({"confidence_quintile": level, "rows": len(part),
                            "mean_u_G": part.u_G.mean(), "optimal_gamma": gamma,
                            "optimal_log_loss": optimum_loss})
    atomic_frame(OUT / "closed_form_shrinkage.csv", pd.DataFrame(shrink_rows))

    freeze = {
        "status": "frozen_before_final_2022", "final_2022_opened": False,
        "random_seed": SEED, "selected": selected,
        "formulae": {
            "u_G": "4*p_G*(1-p_G)",
            "U1": "sigmoid(logit(p_G)+lambda*u_G**kappa*r_E)",
            "U2": "(1-alpha*u_G)*p_G+(alpha*u_G)*p_E",
            "U3": "sigmoid(logit(p_G)+lambda*u_G**kappa*(2*abs(p_E-0.5))*r_E)",
        },
        "candidate_grid": {"lambda": LAMBDA_GRID, "kappa": KAPPA_GRID, "alpha": ALPHA_GRID,
                           "total_candidates": len(grid)},
        "selection": "minimum pooled 2021 past-only log loss; Brier, family, and numeric parameter tie-breaks",
        "confidence_quintile_cutoffs": confidence_cutoffs,
        "susceptibility_tier_cutoffs": susceptibility_cutoffs,
        "success_rules": {
            "strong": "2022 U beats G on log loss and Brier; PR/ROC drops <=0.02; >6 months improve; Q1-Q3 benefit and Q5 harm reduction are positive",
            "partial": "otherwise, U improves GE0 log loss by >=0.01, preserves positive Q1-Q3 benefit versus G, and reduces Q5 harm versus GE0",
            "failure": "neither strong nor partial",
        },
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": SEED + 10,
                      "unit": "spatiotemporal component"},
        "permutation": {"replicates": PERMUTATION_REPLICATES, "seed": SEED + 20,
                        "period": "2021 development", "strata": ["year_month", "coarse_cell"],
                        "alignment": "p_E and r_E permuted as a pair"},
        "counts": {"train_2020": len(train), "development_2021": len(dev)},
        "row_hashes": {"train_2020": row_hash(train), "development_2021": row_hash(dev)},
        "input_hashes": {
            "manifest": sha256(MANIFEST), "train_predictions": sha256(TRAIN_PRED),
            "development_predictions": sha256(DEV_PRED), "standalone_E_model": sha256(STEP12_MODEL_E),
            "step12_oof": sha256(STEP12_OOF), "embeddings": sha256(EMBEDDINGS),
            "step18_freeze": sha256(STEP18_FREEZE),
        },
        "new_eo_retrieval": False, "new_embeddings": False, "prithvi_finetuned": False,
    }
    atomic_json(FREEZE, freeze)
    atomic_json(PRE_FREEZE, {"status": freeze["status"], "config_sha256": sha256(FREEZE),
                             "selected": selected, "development_row_hash": row_hash(dev)})
    print(json.dumps({"status": freeze["status"], "selected": selected,
                      "best_candidates": grid.head(8).to_dict("records")}, indent=2, default=float))


def load_final(freeze: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = load_manifest()
    prediction = pd.read_parquet(FINAL_PRED)
    final = manifest.loc[manifest.source_row_id.isin(prediction.source_row_id)].merge(
        prediction[["source_row_id", "p_G", "p_GE0"]], on="source_row_id", validate="one_to_one")
    final = final.merge(standalone_p_e(final.source_row_id), on="source_row_id", validate="one_to_one")
    if len(final) != 10_122 or set(final.year) != {2022}:
        raise RuntimeError("Step 20 final population changed")
    final = decorate(final, freeze["confidence_quintile_cutoffs"], freeze["susceptibility_tier_cutoffs"])
    probability, multiplier = selected_probability(final, freeze["selected"])
    final["effective_eo_multiplier"] = multiplier
    final["p_U_FINAL"] = probability
    development_frame = pd.read_parquet(OUT / "development_predictions.parquet")
    return final, development_frame


def model_metrics(frame: pd.DataFrame, period: str) -> pd.DataFrame:
    rows = []
    for model, column in [("G", "p_G"), ("GE0", "p_GE0"), ("U_FINAL", "p_U_FINAL")]:
        rows.append({"period": period, "model": model, "rows": len(frame),
                     "positives": int(frame.is_fire.sum()), **probability_metrics(frame.is_fire, frame[column])})
    return pd.DataFrame(rows)


def stratified_metrics(frame: pd.DataFrame, period: str, group_column: str,
                       levels: list[str]) -> pd.DataFrame:
    rows = []
    for level in levels:
        part = frame.loc[frame[group_column].astype(str) == level]
        record = {"period": period, group_column: level, "rows": len(part),
                  "positives": int(part.is_fire.sum()), "prevalence": float(part.is_fire.mean()),
                  "mean_u_G": float(part.u_G.mean()),
                  "mean_effective_eo_multiplier": float(part.effective_eo_multiplier.mean())}
        for model, column in [("G", "p_G"), ("GE0", "p_GE0"), ("U_FINAL", "p_U_FINAL")]:
            for key, value in probability_metrics(part.is_fire, part[column]).items():
                record[f"{model}_{key}"] = value
        for key in ["log_loss", "brier_score", "pr_auc", "roc_auc"]:
            record[f"U_FINAL_minus_G_{key}"] = record[f"U_FINAL_{key}"] - record[f"G_{key}"]
            record[f"U_FINAL_minus_GE0_{key}"] = record[f"U_FINAL_{key}"] - record[f"GE0_{key}"]
        rows.append(record)
    return pd.DataFrame(rows)


def temporal_metrics(development_frame: pd.DataFrame, final: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, frame in [("2021", development_frame), ("2022", final)]:
        record = {"period": label, "granularity": "year", "rows": len(frame),
                  "positives": int(frame.is_fire.sum())}
        for model, column in [("G", "p_G"), ("GE0", "p_GE0"), ("U_FINAL", "p_U_FINAL")]:
            for key, value in probability_metrics(frame.is_fire, frame[column]).items():
                record[f"{model}_{key}"] = value
        for key in ["log_loss", "brier_score", "pr_auc", "roc_auc"]:
            record[f"U_FINAL_minus_G_{key}"] = record[f"U_FINAL_{key}"] - record[f"G_{key}"]
            record[f"U_FINAL_minus_GE0_{key}"] = record[f"U_FINAL_{key}"] - record[f"GE0_{key}"]
        rows.append(record)
    final = final.copy()
    final["period"] = pd.to_datetime(final.target_date).dt.to_period("M").astype(str)
    for period, part in final.groupby("period", sort=True):
        record = {"period": period, "granularity": "month", "rows": len(part),
                  "positives": int(part.is_fire.sum())}
        for model, column in [("G", "p_G"), ("GE0", "p_GE0"), ("U_FINAL", "p_U_FINAL")]:
            for key, value in probability_metrics(part.is_fire, part[column]).items():
                record[f"{model}_{key}"] = value
        for key in ["log_loss", "brier_score", "pr_auc", "roc_auc"]:
            record[f"U_FINAL_minus_G_{key}"] = record[f"U_FINAL_{key}"] - record[f"G_{key}"]
            record[f"U_FINAL_minus_GE0_{key}"] = record[f"U_FINAL_{key}"] - record[f"GE0_{key}"]
        rows.append(record)
    return pd.DataFrame(rows)


def error_rescue(final: pd.DataFrame, confident_threshold: float) -> pd.DataFrame:
    g_correct = (final.p_G.ge(0.5).astype(int) == final.is_fire)
    uncertain = final.p_G.between(0.4, 0.6, inclusive="both")
    confident = final.confidence_G >= confident_threshold
    subsets = {
        "G_uncertain_wrong": uncertain & ~g_correct,
        "G_uncertain_correct": uncertain & g_correct,
        "G_confident_wrong": confident & ~g_correct,
        "G_confident_correct": confident & g_correct,
    }
    rows = []
    for name, mask in subsets.items():
        part = final.loc[mask]
        record = {"subset": name, "rows": len(part), "positives": int(part.is_fire.sum())}
        for model, column in [("G", "p_G"), ("GE0", "p_GE0"), ("U_FINAL", "p_U_FINAL")]:
            correct = part[column].ge(0.5).astype(int) == part.is_fire
            record[f"{model}_correct"] = int(correct.sum())
            record[f"{model}_log_loss"] = probability_metrics(part.is_fire, part[column])["log_loss"]
        record["GE0_errors_rescued"] = int((~g_correct.loc[mask] & (part.p_GE0.ge(0.5).astype(int) == part.is_fire)).sum())
        record["U_FINAL_errors_rescued"] = int((~g_correct.loc[mask] & (part.p_U_FINAL.ge(0.5).astype(int) == part.is_fire)).sum())
        record["GE0_correct_cases_broken"] = int((g_correct.loc[mask] & (part.p_GE0.ge(0.5).astype(int) != part.is_fire)).sum())
        record["U_FINAL_correct_cases_broken"] = int((g_correct.loc[mask] & (part.p_U_FINAL.ge(0.5).astype(int) != part.is_fire)).sum())
        record["U_FINAL_log_loss_improvement_vs_G"] = record["G_log_loss"] - record["U_FINAL_log_loss"]
        record["U_FINAL_harm_reduction_vs_GE0"] = record["GE0_log_loss"] - record["U_FINAL_log_loss"]
        rows.append(record)
    return pd.DataFrame(rows)


def grouped_bootstrap(final: pd.DataFrame, freeze: dict) -> pd.DataFrame:
    groups = sorted(final.component_id.astype(str).unique())
    codes = final.component_id.astype(str).to_numpy()
    indices = {group: np.flatnonzero(codes == group) for group in groups}
    y = final.is_fire.to_numpy(int)
    probability = {name: final[column].to_numpy(float) for name, column in
                   [("G", "p_G"), ("GE0", "p_GE0"), ("U_FINAL", "p_U_FINAL")]}
    observed = {name: probability_metrics(y, values) for name, values in probability.items()}
    rng = np.random.default_rng(freeze["bootstrap"]["seed"])
    comparisons = [("U_FINAL-G", "U_FINAL", "G"), ("U_FINAL-GE0", "U_FINAL", "GE0")]
    samples = {(comparison, key): [] for comparison, _, _ in comparisons
               for key in ["log_loss", "brier_score", "pr_auc", "roc_auc"]}
    for _ in range(freeze["bootstrap"]["replicates"]):
        index = np.concatenate([indices[group] for group in rng.choice(groups, len(groups), replace=True)])
        current = {name: probability_metrics(y[index], values[index]) for name, values in probability.items()}
        for comparison, left, right in comparisons:
            for key in ["log_loss", "brier_score", "pr_auc", "roc_auc"]:
                samples[(comparison, key)].append(current[left][key] - current[right][key])
    rows = []
    for comparison, left, right in comparisons:
        for key in ["log_loss", "brier_score", "pr_auc", "roc_auc"]:
            distribution = np.asarray(samples[(comparison, key)], dtype=float)
            rows.append({"comparison": comparison, "metric": key,
                         "observed": observed[left][key] - observed[right][key],
                         "ci_lower": np.nanquantile(distribution, 0.025),
                         "ci_upper": np.nanquantile(distribution, 0.975),
                         "replicates": len(distribution), "groups": len(groups)})
    return pd.DataFrame(rows)


def permutation_nulls(development_frame: pd.DataFrame, freeze: dict) -> pd.DataFrame:
    frame = development_frame.copy()
    frame.target_date = pd.to_datetime(frame.target_date)
    selected = freeze["selected"]
    y = frame.is_fire.to_numpy(int)
    low = frame.confidence_quintile.astype(str).isin(["Q1", "Q2", "Q3"]).to_numpy()
    high = (frame.confidence_quintile.astype(str) == "Q5").to_numpy()
    real = {
        "delta_log_loss_vs_G": probability_metrics(y, frame.p_U_FINAL)["log_loss"] - probability_metrics(y, frame.p_G)["log_loss"],
        "delta_brier_vs_G": probability_metrics(y, frame.p_U_FINAL)["brier_score"] - probability_metrics(y, frame.p_G)["brier_score"],
        "low_confidence_benefit": probability_metrics(y[low], frame.p_G.to_numpy()[low])["log_loss"] - probability_metrics(y[low], frame.p_U_FINAL.to_numpy()[low])["log_loss"],
        "high_confidence_harm_reduction": probability_metrics(y[high], frame.p_GE0.to_numpy()[high])["log_loss"] - probability_metrics(y[high], frame.p_U_FINAL.to_numpy()[high])["log_loss"],
    }
    strata = frame.target_date.dt.to_period("M").astype(str) + "|" + frame.coarse_cell.astype(str)
    groups = list(frame.groupby(strata, sort=True).indices.values())
    rng = np.random.default_rng(freeze["permutation"]["seed"])
    rows = []
    for repeat in range(freeze["permutation"]["replicates"]):
        null = frame.copy()
        p_e = null.p_E.to_numpy(float).copy()
        r_e = null.r_E.to_numpy(float).copy()
        for index in groups:
            index = np.asarray(index, dtype=int)
            order = rng.permutation(index)
            p_e[index] = frame.p_E.to_numpy(float)[order]
            r_e[index] = frame.r_E.to_numpy(float)[order]
        null["p_E"] = p_e
        null["r_E"] = r_e
        null["p_GE0"] = expit(null.z_G + null.r_E)
        p_null, _ = selected_probability(null, selected)
        rows.append({
            "repeat": repeat,
            "delta_log_loss_vs_G": probability_metrics(y, p_null)["log_loss"] - probability_metrics(y, null.p_G)["log_loss"],
            "delta_brier_vs_G": probability_metrics(y, p_null)["brier_score"] - probability_metrics(y, null.p_G)["brier_score"],
            "low_confidence_benefit": probability_metrics(y[low], null.p_G.to_numpy()[low])["log_loss"] - probability_metrics(y[low], p_null[low])["log_loss"],
            "high_confidence_harm_reduction": probability_metrics(y[high], null.p_GE0.to_numpy()[high])["log_loss"] - probability_metrics(y[high], p_null[high])["log_loss"],
        })
    result = pd.DataFrame(rows)
    for key, value in real.items():
        result[f"observed_{key}"] = value
        if not np.isfinite(value) or not np.isfinite(result[key]).any():
            empirical = np.nan
        elif key.startswith("delta_"):
            count = int((result[key] <= value).sum())
            empirical = (1 + count) / (1 + result[key].notna().sum())
        else:
            count = int((result[key] >= value).sum())
            empirical = (1 + count) / (1 + result[key].notna().sum())
        result[f"empirical_p_{key}"] = empirical
    return result


def longest_streak(values: Iterable[bool]) -> int:
    best = current = 0
    for value in values:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def md_table(frame: pd.DataFrame, digits: int = 5) -> str:
    display = frame.copy()
    for column in display.select_dtypes(include=[np.number]).columns:
        display[column] = display[column].map(lambda value: "NA" if pd.isna(value) else f"{value:.{digits}f}")
    columns = list(display.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in display.itertuples(index=False, name=None):
        lines.append("| " + " | ".join("NA" if pd.isna(value) else str(value) for value in row) + " |")
    return "\n".join(lines)


def render_report(freeze: dict, cumulative: pd.DataFrame, bootstrap: pd.DataFrame,
                  confidence: pd.DataFrame, susceptibility: pd.DataFrame,
                  temporal: pd.DataFrame, rescue: pd.DataFrame, nulls: pd.DataFrame,
                  summary: dict) -> str:
    selected = freeze["selected"]
    null_summary = pd.DataFrame([{
        "real_delta_log_loss_vs_G": nulls.observed_delta_log_loss_vs_G.iloc[0],
        "null_mean_delta_log_loss_vs_G": nulls.delta_log_loss_vs_G.mean(),
        "empirical_p_log_loss": nulls.empirical_p_delta_log_loss_vs_G.iloc[0],
        "real_delta_brier_vs_G": nulls.observed_delta_brier_vs_G.iloc[0],
        "null_mean_delta_brier_vs_G": nulls.delta_brier_vs_G.mean(),
        "empirical_p_brier": nulls.empirical_p_delta_brier_vs_G.iloc[0],
        "real_low_confidence_benefit": nulls.observed_low_confidence_benefit.iloc[0],
        "empirical_p_low_confidence": nulls.empirical_p_low_confidence_benefit.iloc[0],
        "real_high_confidence_harm_reduction": nulls.observed_high_confidence_harm_reduction.iloc[0],
        "empirical_p_high_confidence": nulls.empirical_p_high_confidence_harm_reduction.iloc[0],
    }])
    return f"""# Step 20 — uncertainty-weighted geography + Prithvi fusion

## Executive summary

Step 20 is complete using only existing 2020+ predictions and embeddings. The selected low-capacity formula was frozen from 2021 past-only development predictions before the 10,122-row 2022 evaluation was opened. No EO retrieval, new embedding generation, raw embedding concatenation, Prithvi fine-tuning, or high-capacity gate was used.

Selected model: **{selected['family']}**. Verdict: **{summary['verdict']}**.

## Frozen model

```json
{json.dumps(selected, indent=2)}
```

The primary geographic uncertainty is `u_G = 4 p_G (1-p_G)`. U1 and U3 operate on the existing correctly offset EO residual; U2 uses the standalone frozen Prithvi probability. The complete 34-candidate grid is in `model_grid.csv`. Selection minimized pooled 2021 log loss, with Brier and deterministic identifiers as tie-breakers.

## Cumulative 2022 evaluation

{md_table(cumulative)}

## Paired component bootstrap

{md_table(bootstrap)}

## G-confidence quintiles

{md_table(confidence[confidence.period == '2022'])}

Q1 is the least geographically confident quintile and Q5 the most confident. The effective multiplier is the actual coefficient applied to `r_E` (or the probability-mixture weight for U2).

## Susceptibility tiers

{md_table(susceptibility[susceptibility.period == '2022'])}

## Error rescue and harm

{md_table(rescue)}

## Temporal results

{md_table(temporal)}

The frozen U_FINAL improved G log loss in **{summary['months_improved']}** 2022 months, harmed it in **{summary['months_harmed']}**, tied in **{summary['months_tied']}**, and had a longest improvement streak of **{summary['longest_improvement_streak']}** months.

## Permutation null

{md_table(null_summary)}

The 200 deterministic null replicates permuted the paired EO probability/residual alignment within 2021 year-month × coarse geographic cell while keeping G, outcomes, rows, and the selected formula fixed.

## Closed-form shrinkage diagnostic

{md_table(pd.read_csv(OUT / 'closed_form_shrinkage.csv'))}

These five independently optimized coefficients are diagnostic only and were not deployed.

## Interpretation

The predeclared verdict is **{summary['verdict']}**. This is an uncertainty-weighted multimodal wildfire-risk experiment: static geographic susceptibility plus a frozen Prithvi EO correction weighted by uncertainty in the geographic prior. Results are predictive associations and do not establish causality.

## Reproducibility and safeguards

- 2020: 77,916 frozen OOF rows; 2021: 12,771 past-only development rows; 2022: 10,122 evaluation rows.
- Candidate family/parameters, cutoffs, success criteria, input hashes, and 2021 row hash were frozen before Step 20 read 2022.
- 2022 was evaluated once; the marker and frozen-model hash prevent reopening through this runner.
- Standalone `p_E` came from the existing frozen Step 12 model applied to existing frozen 192-D embeddings.
- `r_E` came from existing offset static+EO predictions; it was not reconstructed from raw embedding concatenation.
- No network or EO service was accessed.
"""


def evaluate() -> None:
    if FINAL_MARKER.exists():
        raise SystemExit("STOP: Step 20 final 2022 has already been evaluated")
    if not FREEZE.exists() or not PRE_FREEZE.exists():
        raise SystemExit("STOP: frozen Step 20 development model required")
    freeze = json.loads(FREEZE.read_text())
    marker = json.loads(PRE_FREEZE.read_text())
    if marker["status"] != "frozen_before_final_2022" or marker["config_sha256"] != sha256(FREEZE):
        raise SystemExit("STOP: Step 20 freeze hash gate failed")
    final, development_frame = load_final(freeze)
    if row_hash(development_frame) != freeze["row_hashes"]["development_2021"]:
        raise RuntimeError("development row identity changed after freeze")
    cumulative = model_metrics(final, "2022")
    confidence = pd.concat([
        stratified_metrics(development_frame, "2021", "confidence_quintile", QUINTILES),
        stratified_metrics(final, "2022", "confidence_quintile", QUINTILES),
    ], ignore_index=True)
    susceptibility = pd.concat([
        stratified_metrics(development_frame, "2021", "susceptibility_tier", TIERS),
        stratified_metrics(final, "2022", "susceptibility_tier", TIERS),
    ], ignore_index=True)
    temporal = temporal_metrics(development_frame, final)
    rescue = error_rescue(final, float(freeze["confidence_quintile_cutoffs"][-1]))
    bootstrap = grouped_bootstrap(final, freeze)
    nulls = permutation_nulls(development_frame, freeze)
    atomic_frame(OUT / "confidence_metrics.csv", confidence)
    atomic_frame(OUT / "susceptibility_metrics.csv", susceptibility)
    atomic_frame(OUT / "temporal_metrics.csv", temporal)
    atomic_frame(OUT / "error_rescue.csv", rescue)
    atomic_frame(OUT / "permutation_nulls.csv", nulls)
    atomic_frame(OUT / "incremental_bootstrap.csv", bootstrap)
    output_columns = ["source_row_id", "target_date", "is_fire", "component_id", "coarse_cell",
                      "p_G", "p_GE0", "p_E", "z_G", "r_E", "u_G", "entropy_G",
                      "confidence_G", "confidence_quintile", "susceptibility_tier",
                      "effective_eo_multiplier", "p_U_FINAL"]
    atomic_frame(OUT / "final_predictions.parquet", final[output_columns])

    monthly = temporal.loc[temporal.granularity == "month"].sort_values("period")
    improvements = monthly.U_FINAL_minus_G_log_loss.to_numpy(float) < 0
    harms = monthly.U_FINAL_minus_G_log_loss.to_numpy(float) > 0
    cumulative_index = cumulative.set_index("model")
    confidence_2022 = confidence.loc[confidence.period == "2022"].set_index("confidence_quintile")
    low_benefit = float(
        ((confidence_2022.loc[["Q1", "Q2", "Q3"], "G_log_loss"] *
          confidence_2022.loc[["Q1", "Q2", "Q3"], "rows"]).sum() -
         (confidence_2022.loc[["Q1", "Q2", "Q3"], "U_FINAL_log_loss"] *
          confidence_2022.loc[["Q1", "Q2", "Q3"], "rows"]).sum()) /
        confidence_2022.loc[["Q1", "Q2", "Q3"], "rows"].sum()
    )
    high_reduction = float(confidence_2022.loc["Q5", "GE0_log_loss"] -
                           confidence_2022.loc["Q5", "U_FINAL_log_loss"])
    u = cumulative_index.loc["U_FINAL"]
    g = cumulative_index.loc["G"]
    ge = cumulative_index.loc["GE0"]
    strong = bool(u.log_loss < g.log_loss and u.brier_score < g.brier_score and
                  u.pr_auc >= g.pr_auc - 0.02 and u.roc_auc >= g.roc_auc - 0.02 and
                  improvements.sum() > len(monthly) / 2 and low_benefit > 0 and high_reduction > 0)
    partial = bool(not strong and u.log_loss <= ge.log_loss - 0.01 and low_benefit > 0 and high_reduction > 0)
    verdict = "STRONG SUCCESS" if strong else "PARTIAL SUCCESS" if partial else "FAILURE"
    summary = {
        "verdict": verdict, "selected": freeze["selected"],
        "months_improved": int(improvements.sum()), "months_harmed": int(harms.sum()),
        "months_tied": int((~improvements & ~harms).sum()),
        "longest_improvement_streak": longest_streak(improvements),
        "low_confidence_log_loss_benefit": low_benefit,
        "high_confidence_harm_reduction": high_reduction,
        "cumulative_2022": cumulative.to_dict("records"),
        "bootstrap": bootstrap.to_dict("records"),
        "permutation": {
            "observed_delta_log_loss_vs_G": float(nulls.observed_delta_log_loss_vs_G.iloc[0]),
            "null_mean_delta_log_loss_vs_G": float(nulls.delta_log_loss_vs_G.mean()),
            "empirical_p_log_loss": float(nulls.empirical_p_delta_log_loss_vs_G.iloc[0]),
            "observed_delta_brier_vs_G": float(nulls.observed_delta_brier_vs_G.iloc[0]),
            "null_mean_delta_brier_vs_G": float(nulls.delta_brier_vs_G.mean()),
            "empirical_p_brier": float(nulls.empirical_p_delta_brier_vs_G.iloc[0]),
        },
    }
    atomic_json(OUT / "result_summary.json", summary)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT.with_suffix(REPORT.suffix + ".tmp")
    temporary.write_text(render_report(freeze, cumulative, bootstrap, confidence,
                                       susceptibility, temporal, rescue, nulls, summary))
    temporary.replace(REPORT)
    atomic_json(FINAL_MARKER, {"status": "final_2022_evaluated_once", "frozen_model_sha256": sha256(FREEZE),
                               "final_row_hash": row_hash(final), "rows": len(final), "verdict": verdict})
    print(json.dumps(summary, indent=2, default=float))


def refresh_report() -> None:
    """Repair derived reporting only; never read raw 2022 inputs or recompute predictions."""
    if not FINAL_MARKER.exists() or not FREEZE.exists():
        raise SystemExit("STOP: completed Step 20 evaluation required")
    freeze = json.loads(FREEZE.read_text())
    development_frame = pd.read_parquet(OUT / "development_predictions.parquet")
    nulls = permutation_nulls(development_frame, freeze)
    atomic_frame(OUT / "permutation_nulls.csv", nulls)
    summary = json.loads((OUT / "result_summary.json").read_text())
    summary["permutation"] = {
        "observed_delta_log_loss_vs_G": float(nulls.observed_delta_log_loss_vs_G.iloc[0]),
        "null_mean_delta_log_loss_vs_G": float(nulls.delta_log_loss_vs_G.mean()),
        "empirical_p_log_loss": float(nulls.empirical_p_delta_log_loss_vs_G.iloc[0]),
        "observed_delta_brier_vs_G": float(nulls.observed_delta_brier_vs_G.iloc[0]),
        "null_mean_delta_brier_vs_G": float(nulls.delta_brier_vs_G.mean()),
        "empirical_p_brier": float(nulls.empirical_p_delta_brier_vs_G.iloc[0]),
        "high_confidence_permutation_status": "not estimable: no 2021 rows in TRAIN-defined Q5",
    }
    atomic_json(OUT / "result_summary.json", summary)
    cumulative = pd.DataFrame(summary["cumulative_2022"])
    bootstrap = pd.read_csv(OUT / "incremental_bootstrap.csv")
    confidence = pd.read_csv(OUT / "confidence_metrics.csv")
    susceptibility = pd.read_csv(OUT / "susceptibility_metrics.csv")
    temporal = pd.read_csv(OUT / "temporal_metrics.csv")
    rescue = pd.read_csv(OUT / "error_rescue.csv")
    temporary = REPORT.with_suffix(REPORT.suffix + ".tmp")
    temporary.write_text(render_report(freeze, cumulative, bootstrap, confidence,
                                       susceptibility, temporal, rescue, nulls, summary))
    temporary.replace(REPORT)
    print(json.dumps({"status": "report_refreshed_from_frozen_artifacts",
                      "final_predictions_recomputed": False,
                      "high_confidence_permutation_status": summary["permutation"]["high_confidence_permutation_status"]},
                     indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["develop", "evaluate", "refresh-report"])
    arguments = parser.parse_args()
    if arguments.phase == "develop":
        development()
    elif arguments.phase == "evaluate":
        evaluate()
    else:
        refresh_report()


if __name__ == "__main__":
    main()
