#!/usr/bin/env python3
"""Local-only Step 11 fusion redesign and fresh one-time confirmatory holdout."""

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
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_step10_confirmatory as s10  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import (  # noqa: E402
    calibration_bins,
    file_sha256,
    load_embeddings,
    load_tabular,
    probability_metrics,
    select_f1_threshold,
    threshold_metrics,
)

OUT = ROOT / "artifacts/step11"
MODELS = OUT / "models"
SOURCE = ROOT / "fire_dataset_v1.0.0.parquet"
EMBEDDINGS = ROOT / "artifacts/step9/v2_full_embeddings.parquet"
PROVENANCE = ROOT / "artifacts/step9/v2_full_provenance.parquet"
STEP10_COHORT = ROOT / "artifacts/step10/matched_cohort.csv"
STEP10_CONFIG = ROOT / "configs/step10_confirmatory_models.yaml"
OLD_COHORT = ROOT / "artifacts/step6/model_benchmark/matched_cohort.csv"
EO_CONTRACT = ROOT / "configs/eo_contract_v2.yaml"
FEATURE_POLICY = ROOT / "configs/feature_policy.yaml"
FUSION_FREEZE = OUT / "fusion_development_freeze.json"
DESIGN_FREEZE = OUT / "fresh_design_freeze.json"
FINAL_CONFIG = ROOT / "configs/step11_confirmatory_models.yaml"
MODEL_FREEZE = OUT / "fresh_model_freeze.json"
TEST_MARKER = OUT / "fresh_test_opened_once.json"
SEED = 20260819

DYNAMIC = s10.DYNAMIC
STATIC = s10.STATIC
RISK_BANDS = s10.RISK_BANDS

# Metadata-only allocations frozen before any new holdout model output is opened.
TEST_GROUPS = {
    "h42_-10", "h46_-8", "h44_-9", "h47_-8", "h46_-9",
    "h45_-8", "h47_-9", "h44_-8", "h45_-7", "h44_-7",
}
TRAIN_GROUPS = {
    "h46_-6", "h45_-9", "h40_-13", "h42_-6", "h43_-5",
    "h41_-13", "h37_-16", "h46_-5", "h45_-10",
}
VALIDATION_GROUPS = {
    "h42_-9", "h46_-7", "h44_-11", "h43_-9", "h41_-6",
    "h43_-13", "h42_-12", "h38_-14", "h41_-7", "h47_-7",
}
TRAIN_END = pd.Timestamp("2020-08-31")
VALIDATION_START = pd.Timestamp("2020-09-15")
VALIDATION_END = pd.Timestamp("2020-12-31")
TEST_START = pd.Timestamp("2021-01-01")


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
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def row_hash(frame: pd.DataFrame) -> str:
    payload = "\n".join(map(str, frame.source_row_id.sort_values().astype(int))).encode()
    return hashlib.sha256(payload).hexdigest()


def load_step10_development() -> pd.DataFrame:
    metadata = pd.read_csv(STEP10_COHORT)
    metadata = metadata[metadata.split.isin(["train", "validation"])].copy()
    metadata["target_date"] = pd.to_datetime(metadata.target_date)
    tabular = load_tabular(SOURCE, metadata.source_row_id)
    embeddings = load_embeddings(EMBEDDINGS, metadata.source_row_id)
    metadata = metadata.drop(columns=[column for column in DYNAMIC + STATIC if column in metadata.columns])
    return metadata.merge(tabular, on="source_row_id", validate="one_to_one").merge(
        embeddings, on="source_row_id", validate="one_to_one"
    )


def fixed_parameters(definition: dict[str, Any], backend_parameters: dict[str, Any]) -> dict[str, Any]:
    parameters = dict(definition["hyperparameters"])
    parameters.update(backend_parameters)
    parameters["seed"] = SEED
    parameters["objective"] = "binary:logistic"
    parameters["eval_metric"] = ["logloss", "aucpr"]
    return parameters


def train_fixed(
    matrix: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    names: list[str],
    definition: dict[str, Any],
    backend_parameters: dict[str, Any],
) -> xgb.Booster:
    return xgb.train(
        fixed_parameters(definition, backend_parameters),
        xgb.DMatrix(matrix, label=labels, weight=weights, feature_names=names),
        num_boost_round=int(definition["best_iteration"]) + 1,
        verbose_eval=False,
    )


def permute_within(values: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    result = values.copy()
    for group in sorted(set(groups)):
        index = np.flatnonzero(groups == group)
        result[index] = rng.permutation(result[index])
    return result


def permutation_audit(data: pd.DataFrame, config: dict[str, Any], backend_parameters: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    train = data[data.split == "train"].sort_values("source_row_id").reset_index(drop=True)
    validation = data[data.split == "validation"].sort_values("source_row_id").reset_index(drop=True)
    x_train = np.stack(train.embedding).astype(np.float32)
    x_validation = np.stack(validation.embedding).astype(np.float32)
    y_train = train.is_fire.to_numpy(np.int8)
    y_validation = validation.is_fire.to_numpy(np.int8)
    density = train.density_weight.to_numpy(float)
    groups = train.supergroup.astype(str).to_numpy()
    names = list(config["base_models"]["B"]["feature_names"])
    definition = config["base_models"]["B"]
    records: list[dict[str, Any]] = []
    designs = [("global_density", 20), ("within_group_density", 20), ("global_uniform", 10)]
    for mode, repeats in designs:
        for repeat in range(repeats):
            rng = np.random.default_rng(SEED + 1000 * (designs.index((mode, repeats)) + 1) + repeat)
            shuffled = permute_within(y_train, groups, rng) if mode == "within_group_density" else rng.permutation(y_train)
            weights = np.ones(len(train), dtype=float) if mode == "global_uniform" else density
            booster = train_fixed(x_train, shuffled, weights, names, definition, backend_parameters)
            probability = booster.predict(xgb.DMatrix(x_validation, feature_names=names))
            metrics = probability_metrics(y_validation, probability)
            records.append({
                "mode": mode, "repeat": repeat, "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"], "seed": SEED + 1000 * (designs.index((mode, repeats)) + 1) + repeat,
            })
    frame = pd.DataFrame(records)
    summary_rows = []
    for mode, part in frame.groupby("mode", sort=True):
        summary_rows.append({
            "mode": mode, "repeats": len(part),
            "mean_pr_auc": float(part.pr_auc.mean()), "sd_pr_auc": float(part.pr_auc.std(ddof=1)),
            "p05_pr_auc": float(part.pr_auc.quantile(.05)), "p95_pr_auc": float(part.pr_auc.quantile(.95)),
            "mean_roc_auc": float(part.roc_auc.mean()), "sd_roc_auc": float(part.roc_auc.std(ddof=1)),
            "p05_roc_auc": float(part.roc_auc.quantile(.05)), "p95_roc_auc": float(part.roc_auc.quantile(.95)),
        })
    summary = pd.DataFrame(summary_rows)
    clean = bool(
        summary.mean_roc_auc.between(.45, .55).all()
        and ((summary.p05_roc_auc <= .5) & (summary.p95_roc_auc >= .5)).all()
    )
    return frame, summary, clean


def grouped_base_oof(data: pd.DataFrame, config: dict[str, Any], backend_parameters: dict[str, Any]) -> pd.DataFrame:
    work = data.sort_values("source_row_id").reset_index(drop=True)
    labels = work.is_fire.to_numpy(np.int8)
    weights = work.density_weight.to_numpy(float)
    groups = work.supergroup.astype(str).to_numpy()
    embedding = np.stack(work.embedding).astype(np.float32)
    names_b = list(config["base_models"]["B"]["feature_names"])
    prediction_a = np.full(len(work), np.nan)
    prediction_b = np.full(len(work), np.nan)
    fold_id = np.full(len(work), -1)
    splitter = GroupKFold(n_splits=6)
    for fold, (fit, hold) in enumerate(splitter.split(work, labels, groups)):
        fold_id[hold] = fold
        prep = s10.dynamic_preprocessor()
        fit_a = np.asarray(prep.fit_transform(work.loc[fit, DYNAMIC]), dtype=np.float32)
        hold_a = np.asarray(prep.transform(work.loc[hold, DYNAMIC]), dtype=np.float32)
        names_a = list(prep.get_feature_names_out())
        booster_a = train_fixed(fit_a, labels[fit], weights[fit], names_a, config["base_models"]["A"], backend_parameters)
        booster_b = train_fixed(embedding[fit], labels[fit], weights[fit], names_b, config["base_models"]["B"], backend_parameters)
        prediction_a[hold] = booster_a.predict(xgb.DMatrix(hold_a, feature_names=names_a))
        prediction_b[hold] = booster_b.predict(xgb.DMatrix(embedding[hold], feature_names=names_b))
    if not np.isfinite(prediction_a).all() or not np.isfinite(prediction_b).all():
        raise RuntimeError("Grouped A/B OOF predictions incomplete")
    return work[[
        "source_row_id", "is_fire", "year", "supergroup", "component_id", "density_weight",
    ]].assign(fold=fold_id, p_A=prediction_a, p_B=prediction_b)


def complementarity(oof: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    labels = oof.is_fire.to_numpy(np.int8)
    p_a = oof.p_A.to_numpy(float)
    p_b = oof.p_B.to_numpy(float)
    pred_a = p_a >= .5
    pred_b = p_b >= .5
    correct_a = pred_a == labels
    correct_b = pred_b == labels
    summary = {
        "probability_correlation": float(np.corrcoef(p_a, p_b)[0, 1]),
        "logit_correlation": float(np.corrcoef(logit(np.clip(p_a, 1e-6, 1 - 1e-6)), logit(np.clip(p_b, 1e-6, 1 - 1e-6)))[0, 1]),
        "rank_correlation": float(spearmanr(p_a, p_b).statistic),
        "disagreement_rate": float((pred_a != pred_b).mean()),
        "A_correct_B_wrong": int((correct_a & ~correct_b).sum()),
        "B_correct_A_wrong": int((correct_b & ~correct_a).sum()),
        "both_wrong": int((~correct_a & ~correct_b).sum()),
        "both_correct": int((correct_a & correct_b).sum()),
    }
    rows: list[dict[str, Any]] = []
    diagnostics = oof.copy()
    diagnostics["A_confidence_decile"] = pd.qcut(abs(diagnostics.p_A - .5), 10, labels=False, duplicates="drop")
    diagnostics["B_confidence_decile"] = pd.qcut(abs(diagnostics.p_B - .5), 10, labels=False, duplicates="drop")
    diagnostics["disagree"] = pred_a != pred_b
    for grouping in ["A_confidence_decile", "B_confidence_decile", "disagree", "year", "supergroup"]:
        for value, part in diagnostics.groupby(grouping, sort=True):
            y = part.is_fire.to_numpy(np.int8)
            for model in ["A", "B"]:
                probability = part[f"p_{model}"].to_numpy(float)
                metric = probability_metrics(y, probability) if len(np.unique(y)) == 2 else {"pr_auc": np.nan, "roc_auc": np.nan, "log_loss": np.nan, "brier_score": np.nan}
                rows.append({"grouping": grouping, "group": str(value), "model": model, "rows": len(part), "positives": int(y.sum()), **metric})
    return summary, pd.DataFrame(rows)


def meta_features(kind: str, p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    z_a = logit(np.clip(p_a, 1e-6, 1 - 1e-6))
    z_b = logit(np.clip(p_b, 1e-6, 1 - 1e-6))
    if kind == "F2":
        return np.column_stack([z_a, z_b])
    if kind == "F3":
        return np.column_stack([z_a, z_b, abs(z_a), abs(z_b), abs(p_a - p_b), (p_a >= .5) == (p_b >= .5)])
    if kind == "F6":
        return np.column_stack([p_a, p_b, abs(p_a - p_b), abs(p_a - .5), abs(p_b - .5), (p_a >= .5) == (p_b >= .5)])
    raise ValueError(kind)


def percentile_map(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    ordered = np.sort(reference)
    return np.searchsorted(ordered, values, side="right") / max(len(ordered), 1)


def add_fusion_candidate(
    records: list[dict[str, Any]], predictions: dict[str, np.ndarray], oof: pd.DataFrame,
    family: str, key: str, parameters: dict[str, Any], probability: np.ndarray,
) -> None:
    labels = oof.is_fire.to_numpy(np.int8)
    fold_values = []
    for fold, part in oof.assign(probability=probability).groupby("fold", sort=True):
        metrics = probability_metrics(part.is_fire.to_numpy(np.int8), part.probability.to_numpy(float))
        fold_values.append({"fold": int(fold), **metrics})
    groups = []
    for group, part in oof.assign(probability=probability).groupby("supergroup", sort=True):
        if part.is_fire.nunique() == 2:
            metric = probability_metrics(part.is_fire.to_numpy(np.int8), part.probability.to_numpy(float))
            groups.append(metric)
    metrics = probability_metrics(labels, probability)
    records.append({
        "family": family, "key": key, "parameters_json": json.dumps(parameters, sort_keys=True),
        "mean_fold_pr_auc": float(np.mean([row["pr_auc"] for row in fold_values])),
        "sd_fold_pr_auc": float(np.std([row["pr_auc"] for row in fold_values], ddof=1)),
        "mean_fold_roc_auc": float(np.mean([row["roc_auc"] for row in fold_values])),
        "sd_fold_roc_auc": float(np.std([row["roc_auc"] for row in fold_values], ddof=1)),
        "worst_group_pr_auc": float(min(row["pr_auc"] for row in groups)),
        "worst_group_roc_auc": float(min(row["roc_auc"] for row in groups)),
        "pooled_pr_auc": metrics["pr_auc"], "pooled_roc_auc": metrics["roc_auc"],
        "fold_metrics_json": json.dumps(fold_values, sort_keys=True),
    })
    predictions[key] = probability


def fusion_development(oof: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    labels = oof.is_fire.to_numpy(np.int8)
    weights = oof.density_weight.to_numpy(float)
    folds = oof.fold.to_numpy(int)
    p_a = oof.p_A.to_numpy(float)
    p_b = oof.p_B.to_numpy(float)
    records: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}
    alphas = np.arange(0, 1.0001, .05)

    for alpha in alphas:
        add_fusion_candidate(records, predictions, oof, "F1_probability_blend", f"F1_a{alpha:.2f}", {"alpha": float(alpha)}, alpha * p_b + (1 - alpha) * p_a)

    for family in ["F2", "F3", "F6"]:
        matrix = meta_features(family, p_a, p_b)
        for regularization in [.01, .1, 1.0, 10.0]:
            probability = np.full(len(oof), np.nan)
            for fold in sorted(set(folds)):
                fit = folds != fold; hold = ~fit
                model = LogisticRegression(C=regularization, max_iter=5000, random_state=SEED)
                model.fit(matrix[fit], labels[fit], sample_weight=weights[fit])
                probability[hold] = model.predict_proba(matrix[hold])[:, 1]
            add_fusion_candidate(records, predictions, oof, {"F2": "F2_logit_blend", "F3": "F3_logistic_stacking", "F6": "F6_disagreement_gate"}[family], f"{family}_C{regularization:g}", {"C": regularization, "feature_kind": family}, probability)

    for alpha in alphas:
        probability = np.full(len(oof), np.nan)
        for fold in sorted(set(folds)):
            fit = folds != fold; hold = ~fit
            rank_a = percentile_map(p_a[fit], p_a[hold]); rank_b = percentile_map(p_b[fit], p_b[hold])
            probability[hold] = alpha * rank_b + (1 - alpha) * rank_a
        add_fusion_candidate(records, predictions, oof, "F4_rank_fusion", f"F4_a{alpha:.2f}", {"alpha": float(alpha)}, probability)

    for tau in [.05, .10, .15, .20, .25]:
        uncertain = abs(p_b - .5) < tau
        for rule in ["use_A", "mean_AB"]:
            probability = p_b.copy()
            probability[uncertain] = p_a[uncertain] if rule == "use_A" else .5 * (p_a[uncertain] + p_b[uncertain])
            add_fusion_candidate(records, predictions, oof, "F5_confidence_cascade", f"F5_t{tau:.2f}_{rule}", {"tau": tau, "rule": rule, "routing_fraction": float(uncertain.mean())}, probability)

    # F7: fold-clean Platt calibration, followed by bounded blends or logit stack.
    calibrated_a = np.full(len(oof), np.nan); calibrated_b = np.full(len(oof), np.nan)
    z_a = logit(np.clip(p_a, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    z_b = logit(np.clip(p_b, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    for fold in sorted(set(folds)):
        fit = folds != fold; hold = ~fit
        model_a = LogisticRegression(C=.1, max_iter=5000, random_state=SEED).fit(z_a[fit], labels[fit], sample_weight=weights[fit])
        model_b = LogisticRegression(C=.1, max_iter=5000, random_state=SEED).fit(z_b[fit], labels[fit], sample_weight=weights[fit])
        calibrated_a[hold] = model_a.predict_proba(z_a[hold])[:, 1]
        calibrated_b[hold] = model_b.predict_proba(z_b[hold])[:, 1]
    for alpha in alphas:
        probability = alpha * calibrated_b + (1 - alpha) * calibrated_a
        add_fusion_candidate(records, predictions, oof, "F7_calibrated_blend", f"F7_blend_a{alpha:.2f}", {"alpha": float(alpha), "calibration_C": .1}, probability)
    calibrated_meta = np.column_stack([
        logit(np.clip(calibrated_a, 1e-6, 1 - 1e-6)),
        logit(np.clip(calibrated_b, 1e-6, 1 - 1e-6)),
    ])
    for regularization in [.01, .1, 1.0]:
        probability = np.full(len(oof), np.nan)
        for fold in sorted(set(folds)):
            fit = folds != fold; hold = ~fit
            model = LogisticRegression(C=regularization, max_iter=5000, random_state=SEED).fit(calibrated_meta[fit], labels[fit], sample_weight=weights[fit])
            probability[hold] = model.predict_proba(calibrated_meta[hold])[:, 1]
        add_fusion_candidate(records, predictions, oof, "F7_calibrated_stack", f"F7_stack_C{regularization:g}", {"C": regularization, "calibration_C": .1}, probability)

    frame = pd.DataFrame(records)
    # Predeclared stability-aware selection: improvement, fold consistency, worst-group protection, simplicity.
    base_fold = []
    for fold, part in oof.groupby("fold", sort=True):
        row = {"fold": int(fold)}
        for model in ["A", "B"]:
            metric = probability_metrics(part.is_fire.to_numpy(np.int8), part[f"p_{model}"].to_numpy(float))
            row[f"{model}_pr"] = metric["pr_auc"]; row[f"{model}_roc"] = metric["roc_auc"]
        base_fold.append(row)
    base_fold_frame = pd.DataFrame(base_fold)
    best_base_mean = max(base_fold_frame.A_pr.mean(), base_fold_frame.B_pr.mean())
    base_worst_group_roc: dict[str, float] = {}
    for model in ["A", "B"]:
        values = []
        for _, part in oof.groupby("supergroup", sort=True):
            if part.is_fire.nunique() == 2:
                values.append(roc_auc_score(part.is_fire, part[f"p_{model}"]))
        base_worst_group_roc[model] = float(min(values))
    worst_group_floor = max(base_worst_group_roc.values()) - .02
    complexity = {
        "F1_probability_blend": 0, "F4_rank_fusion": 1, "F5_confidence_cascade": 2,
        "F2_logit_blend": 3, "F7_calibrated_blend": 4, "F7_calibrated_stack": 5,
        "F3_logistic_stacking": 6, "F6_disagreement_gate": 7,
    }
    improvements = []
    stability_rows = []
    for _, row in frame.iterrows():
        fold_metrics = pd.DataFrame(json.loads(row.fold_metrics_json))
        improved = int(sum(fold_metrics.pr_auc.to_numpy() > np.maximum(base_fold_frame.A_pr.to_numpy(), base_fold_frame.B_pr.to_numpy())))
        improvements.append(improved)
    frame["folds_improved_over_best_base"] = improvements
    frame["complexity_rank"] = frame.family.map(complexity)
    for family, part in frame.groupby("family", sort=True):
        winners = []
        for fold in range(6):
            scores = []
            for _, row in part.iterrows():
                metric = next(value for value in json.loads(row.fold_metrics_json) if value["fold"] == fold)
                scores.append((metric["pr_auc"], -row.complexity_rank, str(row.key)))
            winners.append(max(scores)[2])
        mode = pd.Series(winners).mode().iloc[0]
        stability_rows.append({"family": family, "modal_fold_winner": mode, "modal_fraction": float((pd.Series(winners) == mode).mean()), "fold_winners_json": json.dumps(winners)})
    stability = pd.DataFrame(stability_rows)
    frame = frame.merge(stability[["family", "modal_fraction"]], on="family", validate="many_to_one")
    eligible = frame[
        (frame.mean_fold_pr_auc >= best_base_mean + .002)
        & (frame.folds_improved_over_best_base >= 4)
        & (frame.modal_fraction >= .50)
        & (frame.worst_group_roc_auc >= worst_group_floor)
    ].copy()
    pool = eligible if len(eligible) else frame.copy()
    pool["robust_score"] = pool.mean_fold_pr_auc - .5 * pool.sd_fold_pr_auc
    selected = pool.sort_values(["robust_score", "worst_group_roc_auc", "complexity_rank", "key"], ascending=[False, False, True, True]).iloc[0]
    selection = {
        "family": str(selected.family), "key": str(selected.key),
        "parameters": json.loads(selected.parameters_json),
        "mean_pr_auc": float(selected.mean_fold_pr_auc), "sd_pr_auc": float(selected.sd_fold_pr_auc),
        "mean_roc_auc": float(selected.mean_fold_roc_auc), "sd_roc_auc": float(selected.sd_fold_roc_auc),
        "worst_group_pr_auc": float(selected.worst_group_pr_auc), "worst_group_roc_auc": float(selected.worst_group_roc_auc),
        "folds_improved_over_best_base": int(selected.folds_improved_over_best_base),
        "modal_fraction": float(selected.modal_fraction), "strict_eligibility_pool_nonempty": bool(len(eligible)),
        "selection_rule": "maximize mean fold PR-AUC - 0.5*SD among candidates improving >=0.002, >=4/6 folds, modal hyperparameter >=0.5, worst-group ROC within 0.02 of best base; then worst-group ROC and simplicity",
        "base_worst_group_roc": base_worst_group_roc,
        "candidate_worst_group_roc_floor": worst_group_floor,
    }
    return frame.drop(columns="complexity_rank"), predictions, {"selection": selection, "stability": stability.to_dict("records"), "base_fold_metrics": base_fold_frame.to_dict("records")}


def develop() -> None:
    if FUSION_FREEZE.exists() or DESIGN_FREEZE.exists() or TEST_MARKER.exists():
        raise SystemExit("STOP: Step 11 fusion development already frozen/evaluated")
    OUT.mkdir(parents=True, exist_ok=True); MODELS.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(STEP10_CONFIG.read_text())
    data = load_step10_development()
    backend_name, backend_parameters = s10.backend()
    permutation, permutation_summary, clean = permutation_audit(data, config, backend_parameters)
    write_frame(OUT / "permutation_repeats.csv", permutation)
    write_frame(OUT / "permutation_summary.csv", permutation_summary)
    if not clean:
        write_json(OUT / "permutation_stop.json", {"status": "STOPPED_IMPLEMENTATION_LEAKAGE_SUSPECTED", "summary": permutation_summary.to_dict("records")})
        raise SystemExit("STOP: repeated permutation null is not clean")
    oof = grouped_base_oof(data, config, backend_parameters)
    write_frame(OUT / "development_oof_predictions.parquet", oof)
    complement, conditional = complementarity(oof)
    write_json(OUT / "complementarity_summary.json", complement)
    write_frame(OUT / "complementarity_conditionals.csv", conditional)
    trials, candidate_predictions, selection = fusion_development(oof)
    write_frame(OUT / "fusion_family_trials.csv", trials)
    selected_key = selection["selection"]["key"]
    selected_predictions = oof[["source_row_id", "is_fire", "fold", "supergroup", "component_id"]].copy()
    selected_predictions["p_A"] = oof.p_A; selected_predictions["p_B"] = oof.p_B
    selected_predictions["p_F"] = candidate_predictions[selected_key]
    write_frame(OUT / "selected_fusion_development_predictions.parquet", selected_predictions)
    payload = {
        "status": "fusion_family_frozen_before_fresh_holdout_design",
        "test_rows_used_for_selection": 0,
        "spent_step10_test_metrics_used_for_selection": False,
        "backend": backend_name,
        "permutation_clean": True,
        "permutation_summary": permutation_summary.to_dict("records"),
        "complementarity": complement,
        **selection,
        "step10_development_row_hash": row_hash(data),
        "step10_config_sha256": file_sha256(STEP10_CONFIG),
        "eo_contract_sha256": file_sha256(EO_CONTRACT),
        "embedding_sha256": file_sha256(EMBEDDINGS),
    }
    write_json(OUT / "fusion_development_summary.json", payload)
    atomic_json(FUSION_FREEZE, {"status": payload["status"], "summary_sha256": file_sha256(OUT / "fusion_development_summary.json"), "fresh_test_opened": False})
    print(json.dumps(payload, sort_keys=True, default=str))


def fresh_population() -> tuple[pd.DataFrame, set[int]]:
    embedding_meta = pd.read_parquet(EMBEDDINGS, columns=["source_row_id", "target_date", "sensor_composition", "embedding_sha256"])
    prior = set(pd.read_csv(OLD_COHORT, usecols=["source_row_id"]).source_row_id.astype(int))
    prior |= set(pd.read_csv(STEP10_COHORT, usecols=["source_row_id"]).source_row_id.astype(int))
    fresh = embedding_meta[~embedding_meta.source_row_id.isin(prior)].copy()
    tabular = load_tabular(SOURCE, fresh.source_row_id)
    labels = pd.read_parquet(SOURCE, columns=["is_fire"])
    labels.insert(0, "source_row_id", np.arange(len(labels), dtype=np.int64))
    fresh = fresh.merge(tabular, on="source_row_id", validate="one_to_one")
    fresh = fresh.merge(labels[labels.source_row_id.isin(set(fresh.source_row_id.astype(int)))], on="source_row_id", validate="one_to_one")
    fresh["target_date"] = pd.to_datetime(fresh.target_date)
    return fresh, prior


def fine_supergroup(frame: pd.DataFrame) -> pd.Series:
    return pd.Series([f"h{math.floor(float(a)/.75)}_{math.floor(float(o)/.75)}" for a, o in zip(frame.latitude, frame.longitude)], index=frame.index)


def candidate_split(frame: pd.DataFrame) -> pd.Series:
    values = np.full(len(frame), "excluded_design", dtype=object)
    group = frame.supergroup.astype(str); date = frame.target_date
    values[group.isin(TRAIN_GROUPS) & date.le(TRAIN_END)] = "train"
    values[group.isin(VALIDATION_GROUPS) & date.between(VALIDATION_START, VALIDATION_END)] = "validation"
    values[group.isin(TEST_GROUPS) & date.ge(TEST_START)] = "test"
    return pd.Series(values, index=frame.index)


def design() -> None:
    if not FUSION_FREEZE.exists():
        raise SystemExit("STOP: fusion family must be frozen first")
    if DESIGN_FREEZE.exists() or MODEL_FREEZE.exists() or TEST_MARKER.exists():
        raise SystemExit("STOP: fresh design already frozen/evaluated")
    fresh, prior = fresh_population()
    fresh["supergroup"] = fine_supergroup(fresh)
    fresh["candidate_split"] = candidate_split(fresh)
    train_candidates = fresh[fresh.candidate_split == "train"]
    edges = np.unique(np.quantile(train_candidates.sea_distance.astype(float), [0, .25, .5, .75, 1]))
    objects = {"sea_edges": edges.tolist(), "static_scaler": s10.StandardScaler().fit(train_candidates[STATIC])}
    joblib.dump(objects, OUT / "fresh_matching_objects.joblib")
    # Strata remain the frozen 1.5-degree grid + TRAIN sea quartile; supergroups are finer holdout units.
    coarse = pd.Series([f"g{math.floor(float(a)/1.5)}_{math.floor(float(o)/1.5)}" for a, o in zip(fresh.latitude, fresh.longitude)], index=fresh.index)
    bins = np.clip(np.digitize(fresh.sea_distance.to_numpy(float), edges[1:-1]), 0, len(edges)-2)
    fresh["stratum"] = [f"{group}_q{int(q)}" for group, q in zip(coarse, bins)]
    pairs = s10.greedy_match(fresh, objects)
    ids = set(pairs.fire_source_row_id.astype(int)) | set(pairs.background_source_row_id.astype(int))
    cohort = fresh[fresh.source_row_id.isin(ids)].copy().rename(columns={"candidate_split": "split"})
    pair_map = pd.concat([
        pairs[["pair_id", "fire_source_row_id"]].rename(columns={"fire_source_row_id": "source_row_id"}),
        pairs[["pair_id", "background_source_row_id"]].rename(columns={"background_source_row_id": "source_row_id"}),
    ], ignore_index=True)
    cohort = cohort.merge(pair_map, on="source_row_id", validate="one_to_one")
    weights = s10.component_weights(cohort)
    cohort = cohort.merge(weights, on="source_row_id", validate="one_to_one")
    if set(cohort.source_row_id.astype(int)) & prior:
        raise RuntimeError("Prior exploratory row leaked into fresh cohort")
    if cohort.groupby("component_id").split.nunique().max() != 1:
        raise RuntimeError("Fresh component crosses splits")
    split_group = {split: set(part.supergroup.astype(str)) for split, part in cohort.groupby("split")}
    if split_group["train"] & split_group["validation"] or split_group["test"] & (split_group["train"] | split_group["validation"]):
        raise RuntimeError("Fresh geographic supergroups cross splits")
    columns = [
        "source_row_id", "split", "is_fire", "target_date", "year", "month", "season",
        "latitude", "longitude", "sea_distance", "stratum", "supergroup", "pair_id",
        "component_id", "component_size", "density_weight", "sensor_composition", "embedding_sha256",
    ]
    cohort = cohort[columns].sort_values(["split", "source_row_id"]).reset_index(drop=True)
    write_frame(OUT / "fresh_matched_cohort.csv", cohort)
    write_frame(OUT / "fresh_confirmatory_split.csv", cohort)
    write_frame(OUT / "fresh_matching_pairs.csv", pairs)
    counts = cohort.groupby("split").agg(rows=("source_row_id", "size"), positives=("is_fire", "sum"), groups=("supergroup", "nunique"), components=("component_id", "nunique")).to_dict("index")
    summary = {
        "status": "fresh_holdout_frozen_before_model_training",
        "fresh_rows_before_design": len(fresh), "prior_rows_excluded": len(prior),
        "counts": counts, "row_hashes": {split: row_hash(part) for split, part in cohort.groupby("split")},
        "test_groups": sorted(split_group["test"]), "train_groups": sorted(split_group["train"]), "validation_groups": sorted(split_group["validation"]),
        "time_windows": {"train_end": str(TRAIN_END.date()), "validation": [str(VALIDATION_START.date()), str(VALIDATION_END.date())], "test_start": str(TEST_START.date())},
        "cross_split_components": 0, "prior_test_rows": 0, "test_metrics_opened": False,
        "fusion_freeze_sha256": file_sha256(FUSION_FREEZE), "eo_contract_sha256": file_sha256(EO_CONTRACT), "embedding_sha256": file_sha256(EMBEDDINGS),
    }
    write_json(OUT / "fresh_design_summary.json", summary)
    atomic_json(DESIGN_FREEZE, {"status": summary["status"], "summary_sha256": file_sha256(OUT / "fresh_design_summary.json"), "row_hashes": summary["row_hashes"], "test_metrics_opened": False})
    print(json.dumps(summary, sort_keys=True, default=str))


def load_fresh(include_embeddings: bool = True) -> pd.DataFrame:
    metadata = pd.read_csv(OUT / "fresh_matched_cohort.csv")
    metadata["target_date"] = pd.to_datetime(metadata.target_date)
    tabular = load_tabular(SOURCE, metadata.source_row_id)
    metadata = metadata.drop(columns=[column for column in DYNAMIC + STATIC if column in metadata.columns])
    result = metadata.merge(tabular, on="source_row_id", validate="one_to_one")
    if include_embeddings:
        result = result.merge(load_embeddings(EMBEDDINGS, result.source_row_id), on="source_row_id", validate="one_to_one")
    return result


def fit_selected_fusion(selection: dict[str, Any], oof: pd.DataFrame, weights: np.ndarray) -> dict[str, Any]:
    family = selection["family"]; parameters = selection["parameters"]
    labels = oof.is_fire.to_numpy(np.int8); p_a = oof.p_A.to_numpy(float); p_b = oof.p_B.to_numpy(float)
    artifact: dict[str, Any] = {"family": family, "parameters": parameters}
    if family in {"F2_logit_blend", "F3_logistic_stacking", "F6_disagreement_gate"}:
        kind = parameters["feature_kind"]
        model = LogisticRegression(C=float(parameters["C"]), max_iter=5000, random_state=SEED).fit(meta_features(kind, p_a, p_b), labels, sample_weight=weights)
        path = MODELS / "fresh_fusion_meta.joblib"; joblib.dump(model, path)
        artifact.update({"model_path": str(path.relative_to(ROOT)), "model_sha256": file_sha256(path)})
    elif family == "F4_rank_fusion":
        path = MODELS / "fresh_rank_maps.joblib"; joblib.dump({"A": np.sort(p_a), "B": np.sort(p_b)}, path)
        artifact.update({"rank_path": str(path.relative_to(ROOT)), "rank_sha256": file_sha256(path)})
    elif family.startswith("F7_"):
        z_a = logit(np.clip(p_a, 1e-6, 1-1e-6)).reshape(-1, 1); z_b = logit(np.clip(p_b, 1e-6, 1-1e-6)).reshape(-1, 1)
        cal_a = LogisticRegression(C=.1, max_iter=5000, random_state=SEED).fit(z_a, labels, sample_weight=weights)
        cal_b = LogisticRegression(C=.1, max_iter=5000, random_state=SEED).fit(z_b, labels, sample_weight=weights)
        value: dict[str, Any] = {"cal_A": cal_a, "cal_B": cal_b}
        if family == "F7_calibrated_stack":
            ca = cal_a.predict_proba(z_a)[:, 1]; cb = cal_b.predict_proba(z_b)[:, 1]
            matrix = np.column_stack([logit(np.clip(ca,1e-6,1-1e-6)), logit(np.clip(cb,1e-6,1-1e-6))])
            value["meta"] = LogisticRegression(C=float(parameters["C"]), max_iter=5000, random_state=SEED).fit(matrix, labels, sample_weight=weights)
        path = MODELS / "fresh_calibrated_fusion.joblib"; joblib.dump(value, path)
        artifact.update({"model_path": str(path.relative_to(ROOT)), "model_sha256": file_sha256(path)})
    return artifact


def predict_selected_fusion(artifact: dict[str, Any], p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    family = artifact["family"]; parameters = artifact["parameters"]
    if family == "F1_probability_blend":
        alpha = float(parameters["alpha"]); return alpha*p_b + (1-alpha)*p_a
    if family in {"F2_logit_blend", "F3_logistic_stacking", "F6_disagreement_gate"}:
        model = joblib.load(ROOT / artifact["model_path"]); return model.predict_proba(meta_features(parameters["feature_kind"], p_a, p_b))[:, 1]
    if family == "F4_rank_fusion":
        maps = joblib.load(ROOT / artifact["rank_path"]); alpha=float(parameters["alpha"])
        return alpha*percentile_map(maps["B"],p_b)+(1-alpha)*percentile_map(maps["A"],p_a)
    if family == "F5_confidence_cascade":
        result=p_b.copy(); mask=abs(p_b-.5)<float(parameters["tau"])
        result[mask]=p_a[mask] if parameters["rule"]=="use_A" else .5*(p_a[mask]+p_b[mask]); return result
    value=joblib.load(ROOT / artifact["model_path"])
    za=logit(np.clip(p_a,1e-6,1-1e-6)).reshape(-1,1); zb=logit(np.clip(p_b,1e-6,1-1e-6)).reshape(-1,1)
    ca=value["cal_A"].predict_proba(za)[:,1]; cb=value["cal_B"].predict_proba(zb)[:,1]
    if family=="F7_calibrated_blend":
        alpha=float(parameters["alpha"]); return alpha*cb+(1-alpha)*ca
    matrix=np.column_stack([logit(np.clip(ca,1e-6,1-1e-6)),logit(np.clip(cb,1e-6,1-1e-6))])
    return value["meta"].predict_proba(matrix)[:,1]


def fresh_oof(train: pd.DataFrame, config: dict[str, Any], backend_parameters: dict[str, Any]) -> pd.DataFrame:
    work=train.sort_values("source_row_id").reset_index(drop=True); labels=work.is_fire.to_numpy(np.int8); weights=work.density_weight.to_numpy(float)
    groups=work.supergroup.astype(str).to_numpy(); embedding=np.stack(work.embedding).astype(np.float32)
    pa=np.full(len(work),np.nan); pb=np.full(len(work),np.nan); fold_ids=np.full(len(work),-1)
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    for fold,(fit,hold) in enumerate(splitter.split(work,labels,groups)):
        fold_ids[hold]=fold; prep=s10.dynamic_preprocessor(); xa=np.asarray(prep.fit_transform(work.loc[fit,DYNAMIC]),np.float32); ha=np.asarray(prep.transform(work.loc[hold,DYNAMIC]),np.float32); names_a=list(prep.get_feature_names_out())
        ba=train_fixed(xa,labels[fit],weights[fit],names_a,config["base_models"]["A"],backend_parameters); bb=train_fixed(embedding[fit],labels[fit],weights[fit],config["base_models"]["B"]["feature_names"],config["base_models"]["B"],backend_parameters)
        pa[hold]=ba.predict(xgb.DMatrix(ha,feature_names=names_a)); pb[hold]=bb.predict(xgb.DMatrix(embedding[hold],feature_names=config["base_models"]["B"]["feature_names"]))
    return work[["source_row_id","is_fire","density_weight","supergroup","component_id"]].assign(fold=fold_ids,p_A=pa,p_B=pb)


def train() -> None:
    if not DESIGN_FREEZE.exists() or not FUSION_FREEZE.exists(): raise SystemExit("STOP: fusion and fresh design freezes required")
    if MODEL_FREEZE.exists() or FINAL_CONFIG.exists() or TEST_MARKER.exists(): raise SystemExit("STOP: fresh models already frozen/evaluated")
    fusion_summary=json.loads((OUT/"fusion_development_summary.json").read_text()); selection=fusion_summary["selection"]
    step10=yaml.safe_load(STEP10_CONFIG.read_text()); design_freeze=json.loads(DESIGN_FREEZE.read_text()); data=load_fresh(True)
    train=data[data.split=="train"].sort_values("source_row_id").reset_index(drop=True); validation=data[data.split=="validation"].sort_values("source_row_id").reset_index(drop=True)
    backend_name,backend_parameters=s10.backend(); yt=train.is_fire.to_numpy(np.int8); yv=validation.is_fire.to_numpy(np.int8); weights=train.density_weight.to_numpy(float)
    prep=s10.dynamic_preprocessor(); xta=np.asarray(prep.fit_transform(train[DYNAMIC]),np.float32); xva=np.asarray(prep.transform(validation[DYNAMIC]),np.float32); names_a=list(prep.get_feature_names_out()); joblib.dump(prep,MODELS/"fresh_dynamic_preprocessor.joblib")
    xtb=np.stack(train.embedding).astype(np.float32); xvb=np.stack(validation.embedding).astype(np.float32); names_b=list(step10["base_models"]["B"]["feature_names"])
    probabilities={}; base_defs={}
    for model,xt,xv,names in [("A",xta,xva,names_a),("B",xtb,xvb,names_b)]:
        booster=train_fixed(xt,yt,weights,names,step10["base_models"][model],backend_parameters); path=MODELS/f"fresh_{model}.json"; booster.save_model(path); probability=booster.predict(xgb.DMatrix(xv,feature_names=names)); probabilities[model]=probability
        base_defs[model]={"model_path":str(path.relative_to(ROOT)),"model_sha256":file_sha256(path),"feature_names":names,"hyperparameters":fixed_parameters(step10["base_models"][model],backend_parameters),"rounds":int(step10["base_models"][model]["best_iteration"])+1,"threshold":select_f1_threshold(yv,probability),"validation_metrics":probability_metrics(yv,probability)}
    oof=fresh_oof(train,step10,backend_parameters); write_frame(OUT/"fresh_train_oof.parquet",oof)
    fusion_artifact=fit_selected_fusion(selection,oof,oof.density_weight.to_numpy(float)); p_f=predict_selected_fusion(fusion_artifact,probabilities["A"],probabilities["B"])
    # Fresh geography diagnostic and hard pre-TEST stop.
    diagnostic_search={"max_depth":3,"learning_rate":.04,"min_child_weight":12,"subsample":.8,"colsample_bytree":.8,"reg_alpha":.25,"reg_lambda":12.0,"n_estimators":800}
    gprep=s10.diagnostic_preprocessor(["latitude","longitude"],False); xgt=np.asarray(gprep.fit_transform(train),np.float32); xgv=np.asarray(gprep.transform(validation),np.float32); gnames=list(gprep.get_feature_names_out())
    gbooster,_,pg,git,gparams=s10.fit_one(xgt,yt,xgv,yv,gnames,diagnostic_search,backend_parameters,weights,early_stopping=50); gpath=MODELS/"fresh_G.json"; gbooster.save_model(gpath); gpreppath=MODELS/"fresh_G_preprocessor.joblib"; joblib.dump(gprep,gpreppath); gmetric=probability_metrics(yv,pg)
    write_frame(OUT/"fresh_geography_validation.csv",pd.DataFrame([{"model":"G_coordinates","split":"validation",**gmetric}]))
    if gmetric["roc_auc"]>.75:
        write_json(OUT/"fresh_geography_stop.json",{"status":"STOPPED_GEOGRAPHY_FAILED","validation_roc_auc":gmetric["roc_auc"]}); raise SystemExit("STOP: fresh geography diagnostic exceeds 0.75")
    thresholds={"G":select_f1_threshold(yv,pg),"A":base_defs["A"]["threshold"],"B":base_defs["B"]["threshold"],"F":select_f1_threshold(yv,p_f)}
    risk=np.quantile(p_f,[.2,.4,.6,.8]).tolist()
    val=validation[["source_row_id","is_fire","split","supergroup","component_id"]].copy(); val["prob_G"]=pg; val["prob_A"]=probabilities["A"]; val["prob_B"]=probabilities["B"]; val["prob_F"]=p_f; write_frame(OUT/"fresh_validation_predictions.parquet",val)
    config={"status":"frozen_before_fresh_confirmatory_test","test_opened":False,"random_seed":SEED,"backend":backend_name,"row_hashes":design_freeze["row_hashes"],"split_sha256":file_sha256(OUT/"fresh_confirmatory_split.csv"),"base_models":base_defs,"dynamic_preprocessor_path":"artifacts/step11/models/fresh_dynamic_preprocessor.joblib","dynamic_preprocessor_sha256":file_sha256(MODELS/"fresh_dynamic_preprocessor.joblib"),"fusion":fusion_artifact,"selected_fusion_development":selection,"diagnostic":{"model_path":str(gpath.relative_to(ROOT)),"model_sha256":file_sha256(gpath),"preprocessor_path":str(gpreppath.relative_to(ROOT)),"preprocessor_sha256":file_sha256(gpreppath),"feature_names":gnames,"best_iteration":git,"hyperparameters":gparams,"validation_metrics":gmetric},"thresholds":thresholds,"risk_band_cutoffs":risk,"bootstrap":{"method":"paired spatiotemporal-component bootstrap","replicates":2000,"seed":SEED+500},"dynamic_features":DYNAMIC,"geography_features_excluded_from_primary":STATIC+["station","supergroup","stratum"],"eo_contract_sha256":file_sha256(EO_CONTRACT),"embedding_sha256":file_sha256(EMBEDDINGS),"fusion_freeze_sha256":file_sha256(FUSION_FREEZE),"design_freeze_sha256":file_sha256(DESIGN_FREEZE)}
    temporary=FINAL_CONFIG.with_suffix(FINAL_CONFIG.suffix+".tmp"); temporary.write_text(yaml.safe_dump(config,sort_keys=False)); temporary.replace(FINAL_CONFIG)
    atomic_json(MODEL_FREEZE,{"status":config["status"],"config_sha256":file_sha256(FINAL_CONFIG),"test_opened":False})
    print(json.dumps({"status":config["status"],"train_rows":len(train),"validation_rows":len(validation),"geography_validation":gmetric,"fusion_validation":probability_metrics(yv,p_f),"selected_fusion":selection},sort_keys=True,default=str))


def grouped_bootstrap(predictions: pd.DataFrame, config: dict[str,Any]) -> pd.DataFrame:
    groups=sorted(predictions.component_id.astype(str).unique()); parts={g:predictions[predictions.component_id.astype(str)==g] for g in groups}; rng=np.random.default_rng(config["bootstrap"]["seed"]); records=[]
    observed={m:probability_metrics(predictions.is_fire.to_numpy(np.int8),predictions[f"prob_{m}"].to_numpy(float)) for m in ["G","A","B","F"]}
    distributions={metric:{m:[] for m in ["G","A","B","F"]} for metric in ["pr_auc","roc_auc"]}
    for replicate in range(config["bootstrap"]["replicates"]):
        boot=pd.concat([parts[g] for g in rng.choice(groups,size=len(groups),replace=True)],ignore_index=True); y=boot.is_fire.to_numpy(np.int8)
        if len(np.unique(y))<2: continue
        for m in ["G","A","B","F"]:
            metric=probability_metrics(y,boot[f"prob_{m}"].to_numpy(float))
            for name in distributions: distributions[name][m].append(metric[name])
    for metric in ["pr_auc","roc_auc"]:
        for left,right in [("B","A"),("F","A"),("F","B"),("B","G"),("F","G")]:
            values=np.asarray(distributions[metric][left])-np.asarray(distributions[metric][right]); records.append({"metric":metric,"comparison":f"{left}-{right}","observed":observed[left][metric]-observed[right][metric],"ci_lower":float(np.quantile(values,.025)),"ci_upper":float(np.quantile(values,.975)),"valid_replicates":len(values),"bootstrap_groups":len(groups)})
    return pd.DataFrame(records)


def fresh_timing_audit(test: pd.DataFrame) -> dict[str, Any]:
    provenance = pd.read_parquet(PROVENANCE)
    provenance = provenance[provenance.source_row_id.isin(set(test.source_row_id.astype(int)))].copy()
    provenance["acquisition_date"] = pd.to_datetime(provenance.acquisition_date)
    target = test.set_index("source_row_id").target_date
    failures: list[str] = []
    all_days: list[int] = []
    for source_row_id, frames in provenance.groupby("source_row_id", sort=True):
        frames = frames.sort_values(["acquisition_date", "frame_index"])
        dates = frames.acquisition_date.dt.normalize().to_numpy(dtype="datetime64[D]")
        target_date = pd.Timestamp(target.loc[int(source_row_id)]).normalize().to_datetime64().astype("datetime64[D]")
        days = (target_date - dates).astype(int)
        all_days.extend(days.tolist())
        if len(frames) != 4:
            failures.append(f"{source_row_id}:frame_count")
        if len(np.unique(dates)) != 4 or frames.product_id.nunique() != 4:
            failures.append(f"{source_row_id}:duplicate")
        if not np.all((days >= 1) & (days <= 90)):
            failures.append(f"{source_row_id}:cutoff")
        if len(dates) == 4 and not np.all(np.diff(dates).astype("timedelta64[D]").astype(int) >= 5):
            failures.append(f"{source_row_id}:spacing")
    missing = set(test.source_row_id.astype(int)) - set(provenance.source_row_id.astype(int))
    if missing:
        failures.append(f"missing_rows:{len(missing)}")
    return {
        "rows": len(test), "frames": len(provenance), "failures": len(failures),
        "failure_examples": failures[:20], "days_before_target_min": int(np.min(all_days)),
        "days_before_target_median": float(np.median(all_days)), "days_before_target_max": int(np.max(all_days)),
        "passed": len(failures) == 0,
    }


def evaluate() -> None:
    if TEST_MARKER.exists(): raise SystemExit("STOP: fresh TEST already opened")
    if not FINAL_CONFIG.exists() or not MODEL_FREEZE.exists(): raise SystemExit("STOP: fresh models not frozen")
    config=yaml.safe_load(FINAL_CONFIG.read_text()); marker=json.loads(MODEL_FREEZE.read_text())
    if marker!={"status":"frozen_before_fresh_confirmatory_test","config_sha256":file_sha256(FINAL_CONFIG),"test_opened":False}: raise SystemExit("STOP: fresh config hash gate failed")
    data=load_fresh(True); test=data[data.split=="test"].sort_values("source_row_id").reset_index(drop=True)
    if row_hash(test)!=config["row_hashes"]["test"]: raise RuntimeError("fresh TEST identity changed")
    timing=fresh_timing_audit(test)
    write_json(OUT/"fresh_eo_timing_audit.json",timing)
    if not timing["passed"]: raise SystemExit("STOP: fresh EO timing audit failed")
    y=test.is_fire.to_numpy(np.int8); probabilities={}
    # Open the predeclared TEST geography diagnostic first; hard-stop before A/B/F if control failed.
    gdef=config["diagnostic"]
    if file_sha256(ROOT/gdef["model_path"])!=gdef["model_sha256"] or file_sha256(ROOT/gdef["preprocessor_path"])!=gdef["preprocessor_sha256"]: raise RuntimeError("frozen geography diagnostic changed")
    gprep=joblib.load(ROOT/gdef["preprocessor_path"]); gb=xgb.Booster(); gb.load_model(ROOT/gdef["model_path"])
    probabilities["G"]=gb.predict(xgb.DMatrix(np.asarray(gprep.transform(test),np.float32),feature_names=gdef["feature_names"]),iteration_range=(0,int(gdef["best_iteration"])+1))
    geography_test=probability_metrics(y,probabilities["G"])
    if geography_test["roc_auc"]>.75:
        write_json(OUT/"fresh_geography_test_stop.json",{"status":"STOPPED_GEOGRAPHY_FAILED_BEFORE_PRIMARY_TEST","metrics":geography_test,"primary_models_opened":False})
        atomic_json(TEST_MARKER,{"status":"fresh_test_geography_failed_primary_unopened","config_sha256":file_sha256(FINAL_CONFIG),"test_row_hash":row_hash(test)})
        raise SystemExit("STOP: fresh TEST geography ROC-AUC exceeds 0.75; A/B/F remain unopened")
    prep=joblib.load(ROOT/config["dynamic_preprocessor_path"]); xa=np.asarray(prep.transform(test[DYNAMIC]),np.float32); xb=np.stack(test.embedding).astype(np.float32)
    for m,x in [("A",xa),("B",xb)]:
        definition=config["base_models"][m]
        if file_sha256(ROOT/definition["model_path"])!=definition["model_sha256"]: raise RuntimeError(f"frozen Model {m} changed")
        booster=xgb.Booster(); booster.load_model(ROOT/definition["model_path"]); probabilities[m]=booster.predict(xgb.DMatrix(x,feature_names=definition["feature_names"]))
    probabilities["F"]=predict_selected_fusion(config["fusion"],probabilities["A"],probabilities["B"])
    predictions=test[["source_row_id","is_fire","split","target_date","stratum","supergroup","component_id"]].copy(); metrics=[]
    for m in ["G","A","B","F"]:
        predictions[f"prob_{m}"]=probabilities[m]; metrics.append({"model":m,"rows":len(y),"positives":int(y.sum()),"negatives":int((y==0).sum()),"prevalence":float(y.mean()),**probability_metrics(y,probabilities[m]),**threshold_metrics(y,probabilities[m],float(config["thresholds"][m]))})
    write_frame(OUT/"fresh_test_predictions.parquet",predictions); metric_frame=pd.DataFrame(metrics); write_frame(OUT/"fresh_test_metrics.csv",metric_frame)
    paired=grouped_bootstrap(predictions,config); write_frame(OUT/"fresh_paired_bootstrap.csv",paired)
    edges=[-np.inf,*config["risk_band_cutoffs"],np.inf]; assignment=pd.cut(predictions.prob_F,bins=edges,labels=RISK_BANDS,include_lowest=True,ordered=True); rows=[]
    for band in RISK_BANDS:
        part=predictions[assignment==band]; lower,upper=s10.wilson_interval(int(part.is_fire.sum()),len(part)); rows.append({"risk_band":band,"rows":len(part),"positives":int(part.is_fire.sum()),"observed_fire_fraction":float(part.is_fire.mean()) if len(part) else np.nan,"ci_lower":lower,"ci_upper":upper})
    risk=pd.DataFrame(rows); monotonic=bool(np.all(np.diff(risk.observed_fire_fraction.to_numpy(float))>=0)); risk["monotonic"]=monotonic; write_frame(OUT/"fresh_risk_bands.csv",risk)
    calibration=pd.concat([calibration_bins(y,probabilities[m],10).assign(model=m) for m in ["G","A","B","F"]],ignore_index=True); write_frame(OUT/"fresh_calibration.csv",calibration)
    summary={"status":"complete","local_only":True,"new_eo_retrieval":False,"test_rows":len(test),"test_groups":int(test.supergroup.nunique()),"test_prevalence":float(y.mean()),"metrics":metric_frame.set_index("model").to_dict("index"),"paired":paired.to_dict("records"),"risk_rates":dict(zip(risk.risk_band,risk.observed_fire_fraction)),"risk_monotonic":monotonic,"selected_fusion":config["selected_fusion_development"],"timing_audit":timing,"contains_credentials":False,"contains_signed_urls":False}
    b_a=paired[(paired.comparison=="B-A")&(paired.metric=="pr_auc")].iloc[0]; f_a=paired[(paired.comparison=="F-A")&(paired.metric=="pr_auc")].iloc[0]; f_b=paired[(paired.comparison=="F-B")&(paired.metric=="pr_auc")].iloc[0]
    if f_a.ci_lower>0 and f_b.ci_lower>0: verdict="LATE FUSION CONFIRMED"
    elif metric_frame.set_index("model").loc["B","pr_auc"]>metric_frame.set_index("model").loc["A","pr_auc"] and b_a.ci_lower>0: verdict="PRITHVI SIGNAL ONLY"
    elif (f_a.observed>0 or f_b.observed>0): verdict="COMPLEMENTARY SIGNAL BUT FUSION UNSTABLE"
    else: verdict="NO DYNAMIC SIGNAL"
    summary["verdict"]=verdict; write_json(OUT/"result_summary.json",summary)
    report=f"""# Step 11 — Exploratory fusion redesign and fresh confirmatory holdout

This analysis was entirely local. Repeated permutation controls preceded fusion development, and no previous TEST row entered the fresh cohort. Fusion `{config['selected_fusion_development']['family']}` was selected by six-fold geographic development resampling and frozen before the fresh TEST was opened once.

Fresh TEST rows: {len(test):,} across {test.supergroup.nunique()} held-out geographic groups. G PR/ROC {metric_frame.set_index('model').loc['G','pr_auc']:.6f}/{metric_frame.set_index('model').loc['G','roc_auc']:.6f}; A {metric_frame.set_index('model').loc['A','pr_auc']:.6f}/{metric_frame.set_index('model').loc['A','roc_auc']:.6f}; B {metric_frame.set_index('model').loc['B','pr_auc']:.6f}/{metric_frame.set_index('model').loc['B','roc_auc']:.6f}; F {metric_frame.set_index('model').loc['F','pr_auc']:.6f}/{metric_frame.set_index('model').loc['F','roc_auc']:.6f}.

Verdict: **{verdict}**. Relative-risk bands are descriptive within an artificial matched cohort, not population probabilities.
"""; (ROOT/"reports/step11_fusion_redesign_confirmatory.md").write_text(report)
    atomic_json(TEST_MARKER,{"status":"fresh_confirmatory_test_evaluated_exactly_once","config_sha256":file_sha256(FINAL_CONFIG),"test_row_hash":row_hash(test),"test_rows":len(test),"summary_sha256":file_sha256(OUT/"result_summary.json")})
    print(json.dumps(summary,sort_keys=True,default=str))


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--phase",choices=["develop","design","train","evaluate"],required=True); args=parser.parse_args(); {"develop":develop,"design":design,"train":train,"evaluate":evaluate}[args.phase]()


if __name__=="__main__": main()
