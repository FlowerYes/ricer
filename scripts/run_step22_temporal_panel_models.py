#!/usr/bin/env python3
"""Step 22: matched temporal-panel A/B/C modeling and frozen 2022 evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
import yaml
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "fire_dataset_v1.0.0.parquet"
EMBEDDINGS = ROOT / "artifacts" / "step9" / "v2_full_embeddings.parquet"
PANEL_SOURCE = ROOT / "artifacts" / "step21_revised" / "panel_rows.csv"
PAIR_SOURCE = ROOT / "artifacts" / "step21_revised" / "valid_temporal_case_control_pairs.csv"
GEO_MODEL = ROOT / "artifacts" / "step21_revised" / "models" / "geo_xgboost.json"
GEO_PREPROCESSOR = ROOT / "artifacts" / "step21_revised" / "models" / "geo_preprocessor.joblib"
FEATURE_POLICY = ROOT / "configs" / "feature_policy.yaml"
EO_CONTRACT = ROOT / "configs" / "eo_contract_v2.yaml"
OUT = ROOT / "artifacts" / "step22"
MODELS = OUT / "models"
FIGURES = OUT / "figures"
CONFIG = ROOT / "configs" / "step22_temporal_models_frozen.yaml"
REPORT = ROOT / "reports" / "step22_temporal_panel_models.md"
FREEZE = OUT / "pre_test_freeze.json"
TEST_MARKER = OUT / "test_2022_opened_once.json"
SOURCE_SHA256 = "266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e"
SEED = 20262201
BOOTSTRAP_REPLICATES = 2000
PERMUTATION_REPLICATES = 50
DYNAMIC = ["day_of_week", "day_of_year", "is_holiday", "is_weekend", "month", "season", "year"]
CATEGORICAL = ["day_of_week", "month", "season"]
NUMERIC = ["day_of_year", "is_holiday", "is_weekend", "year"]
MODELS_EVALUATED = ["GEO", "CAL", "A", "B", "C"]
EPS = 1e-8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False, compression="zstd")
    else:
        frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=float) + "\n")
    temporary.replace(path)


def row_hash(frame: pd.DataFrame) -> str:
    values = frame.sort_values("panel_row_id").panel_row_id.astype(np.int64).to_numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def dynamic_preprocessor(scale: bool = False) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
        ]), CATEGORICAL),
        ("numeric", Pipeline(numeric_steps), NUMERIC),
    ], remainder="drop", verbose_feature_names_out=True)


def freeze_panel() -> pd.DataFrame:
    if sha256(SOURCE) != SOURCE_SHA256:
        raise RuntimeError("immutable source hash changed")
    policy = yaml.safe_load(FEATURE_POLICY.read_text())
    if policy["groups"]["ALLOWED_DYNAMIC"]["features"] != DYNAMIC:
        raise RuntimeError("approved dynamic feature policy changed")
    panel = pd.read_csv(PANEL_SOURCE)
    panel.prediction_date = pd.to_datetime(panel.prediction_date)
    if len(panel) != 1613 or panel.risk_set_id.nunique() != 347:
        raise RuntimeError("revised temporal panel count changed")
    expected = {"train": (1042, 224), "validation": (479, 100), "test": (92, 23)}
    for split, (rows, sets) in expected.items():
        part = panel.loc[panel.split == split]
        if len(part) != rows or part.risk_set_id.nunique() != sets:
            raise RuntimeError(f"{split} panel count changed")
    if panel.groupby("risk_set_id").split.nunique().max() != 1 or panel.groupby("event_id").split.nunique().max() != 1:
        raise RuntimeError("risk set or event crosses temporal split")
    source = pd.read_parquet(SOURCE, columns=DYNAMIC)
    source.insert(0, "source_row_id", np.arange(len(source), dtype=np.int64))
    panel = panel.merge(source, on="source_row_id", validate="many_to_one")
    metadata = pd.read_parquet(EMBEDDINGS, columns=["source_row_id", "embedding_sha256"])
    panel = panel.merge(metadata, on="source_row_id", validate="many_to_one")
    panel["dynamic_feature_sha256"] = [
        hashlib.sha256("|".join(map(str, values)).encode()).hexdigest()
        for values in panel[DYNAMIC].itertuples(index=False, name=None)
    ]
    columns = ["panel_row_id", "risk_set_id", "event_id", "cell_id", "source_row_id", "prediction_date",
               "target", "case_year", "matching_tier", "risk_set_weight", "row_role", "split",
               "cell_latitude", "cell_longitude", "source_latitude", "source_longitude",
               *DYNAMIC, "dynamic_feature_sha256", "embedding_sha256", "label_semantics"]
    panel = panel[columns].sort_values(["split", "risk_set_id", "target", "source_row_id"],
                                      ascending=[True, True, False, True]).reset_index(drop=True)
    atomic_frame(OUT / "frozen_temporal_panel.csv", panel)
    atomic_frame(OUT / "split_manifest.csv", panel[[
        "panel_row_id", "risk_set_id", "event_id", "cell_id", "source_row_id", "prediction_date",
        "target", "case_year", "matching_tier", "risk_set_weight", "split", "embedding_sha256",
        "dynamic_feature_sha256",
    ]])
    return panel


def load_embeddings(frame: pd.DataFrame) -> np.ndarray:
    wanted = set(frame.source_row_id.astype(int))
    table = pq.read_table(EMBEDDINGS, columns=["source_row_id", "t4_embedding"]).to_pandas()
    table = table.loc[table.source_row_id.isin(wanted)]
    lookup = dict(zip(table.source_row_id.astype(int), table.t4_embedding))
    matrix = np.stack([lookup[int(value)] for value in frame.source_row_id]).astype(np.float32)
    if matrix.shape != (len(frame), 192) or not np.isfinite(matrix).all():
        raise RuntimeError("embedding join failed shape/finite contract")
    return matrix


def rank_trial_grid() -> list[dict[str, Any]]:
    rows = []
    for depth in [2, 3, 4]:
        for eta in [.02, .05]:
            for child in [1, 5]:
                for subsample in [.8, 1.0]:
                    rows.append({"max_depth": depth, "eta": eta, "min_child_weight": child,
                                 "subsample": subsample, "colsample_bytree": .8,
                                 "reg_alpha": .05, "reg_lambda": 3.0})
    return rows


def group_order(frame: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    order = np.argsort(frame.risk_set_id.astype(str).to_numpy(), kind="stable")
    ordered = frame.iloc[order]
    sizes = ordered.groupby("risk_set_id", sort=False).size().astype(int).tolist()
    return order, sizes


def rank_dmatrix(matrix: np.ndarray, frame: pd.DataFrame, labels: np.ndarray | None = None) -> tuple[xgb.DMatrix, np.ndarray]:
    order, sizes = group_order(frame)
    target = frame.target.to_numpy(np.float32) if labels is None else np.asarray(labels, np.float32)
    data = xgb.DMatrix(matrix[order], label=target[order])
    data.set_group(sizes)
    return data, order


def unorder(values: np.ndarray, order: np.ndarray) -> np.ndarray:
    result = np.empty(len(values), dtype=float)
    result[order] = values
    return result


def rank_parameters(trial: dict[str, Any], seed: int = SEED) -> dict[str, Any]:
    return {"objective": "rank:pairwise", "eval_metric": "ndcg@1", "tree_method": "hist",
            "device": "cuda", "seed": seed, **trial}


def fit_ranker(train_x: np.ndarray, train: pd.DataFrame, trial: dict[str, Any], rounds: int,
               validation_x: np.ndarray | None = None, validation: pd.DataFrame | None = None,
               labels: np.ndarray | None = None, seed: int = SEED) -> tuple[xgb.Booster, int]:
    dtrain, _ = rank_dmatrix(train_x, train, labels)
    if validation_x is not None and validation is not None:
        dvalid, _ = rank_dmatrix(validation_x, validation)
        booster = xgb.train(rank_parameters(trial, seed), dtrain, num_boost_round=rounds,
                            evals=[(dvalid, "validation")], early_stopping_rounds=40, verbose_eval=False)
        return booster, int(booster.best_iteration)
    booster = xgb.train(rank_parameters(trial, seed), dtrain, num_boost_round=rounds, verbose_eval=False)
    return booster, rounds - 1


def rank_predict(booster: xgb.Booster, matrix: np.ndarray, frame: pd.DataFrame, iteration: int) -> np.ndarray:
    data, order = rank_dmatrix(matrix, frame)
    raw = booster.predict(data, iteration_range=(0, iteration + 1))
    return unorder(raw, order)


def set_metric_rows(frame: pd.DataFrame, score: Iterable[float]) -> pd.DataFrame:
    work = frame[["risk_set_id", "target"]].copy()
    work["score"] = np.asarray(score, dtype=float)
    rows = []
    for risk_set_id, part in work.groupby("risk_set_id", sort=True):
        case_score = float(part.loc[part.target == 1, "score"].iloc[0])
        controls = part.loc[part.target == 0, "score"].to_numpy(float)
        all_scores = part.score.to_numpy(float)
        greater = int((all_scores > case_score + 1e-12).sum())
        tied = int(np.isclose(all_scores, case_score, rtol=0, atol=1e-12).sum())
        at_max = greater == 0
        top1 = (1.0 / tied) if at_max else 0.0
        ranks = np.arange(greater + 1, greater + tied + 1, dtype=float)
        reciprocal = float(np.mean(1.0 / ranks))
        concordance = float(np.mean((case_score > controls).astype(float) + .5 * np.isclose(case_score, controls, rtol=0, atol=1e-12)))
        size = len(part)
        rows.append({"risk_set_id": risk_set_id, "size": size, "controls": size - 1,
                     "top1": top1, "mrr": reciprocal, "concordance": concordance,
                     "random_top1": 1.0 / size,
                     "random_mrr": float(np.sum(1.0 / np.arange(1, size + 1)) / size),
                     "random_concordance": .5, "case_score": case_score,
                     "max_control_score": float(np.max(controls))})
    return pd.DataFrame(rows)


def matched_metrics(frame: pd.DataFrame, score: Iterable[float]) -> dict[str, float]:
    rows = set_metric_rows(frame, score)
    return {"risk_sets": len(rows), "top1_count": float(rows.top1.sum()),
            "top1": float(rows.top1.mean()), "mrr": float(rows.mrr.mean()),
            "concordance": float(rows.concordance.mean())}


def random_metrics(frame: pd.DataFrame) -> dict[str, float]:
    sizes = frame.groupby("risk_set_id").size().to_numpy(int)
    return {"risk_sets": len(sizes), "top1_count": float(np.sum(1 / sizes)),
            "top1": float(np.mean(1 / sizes)),
            "mrr": float(np.mean([np.sum(1 / np.arange(1, size + 1)) / size for size in sizes])),
            "concordance": .5}


def conditional_probability(frame: pd.DataFrame, score: Iterable[float]) -> np.ndarray:
    work = frame[["risk_set_id"]].copy()
    work["score"] = np.asarray(score, dtype=float)
    result = np.empty(len(work), dtype=float)
    for _, index in work.groupby("risk_set_id", sort=False).indices.items():
        index = np.asarray(index, dtype=int)
        values = work.score.to_numpy(float)[index]
        values = np.exp(np.clip(values - values.max(), -50, 50))
        result[index] = values / values.sum()
    return result


def secondary_metrics(frame: pd.DataFrame, probability: Iterable[float]) -> dict[str, float]:
    y = frame.target.to_numpy(int)
    p = np.clip(np.asarray(probability, dtype=float), EPS, 1 - EPS)
    w = frame.risk_set_weight.to_numpy(float)
    return {"pr_auc": float(average_precision_score(y, p, sample_weight=w)),
            "roc_auc": float(roc_auc_score(y, p, sample_weight=w)),
            "log_loss": float(log_loss(y, p, labels=[0, 1], sample_weight=w)),
            "brier_score": float(brier_score_loss(y, p, sample_weight=w))}


def tune_ranker(name: str, train_x: np.ndarray, train: pd.DataFrame,
                valid_x: np.ndarray, valid: pd.DataFrame) -> tuple[xgb.Booster, dict[str, Any], pd.DataFrame, np.ndarray]:
    records = []
    best = None
    for index, trial in enumerate(rank_trial_grid()):
        booster, iteration = fit_ranker(train_x, train, trial, 600, valid_x, valid, seed=SEED + index)
        score = rank_predict(booster, valid_x, valid, iteration)
        matched = matched_metrics(valid, score)
        probability = conditional_probability(valid, score)
        secondary = secondary_metrics(valid, probability)
        record = {"model": name, "trial": index, "best_iteration": iteration, **trial, **matched, **secondary}
        records.append(record)
        rank = (matched["top1"], matched["concordance"], matched["mrr"], -index)
        if best is None or rank > best[0]:
            best = (rank, booster, record, score)
    _, booster, record, score = best
    return booster, record, pd.DataFrame(records), score


def tune_calendar(train_x: np.ndarray, train: pd.DataFrame, valid_x: np.ndarray,
                  valid: pd.DataFrame) -> tuple[LogisticRegression, dict[str, Any], pd.DataFrame, np.ndarray]:
    records = []
    best = None
    for index, regularization in enumerate([.001, .01, .1, 1., 10., 100.]):
        model = LogisticRegression(C=regularization, max_iter=5000, random_state=SEED).fit(
            train_x, train.target, sample_weight=train.risk_set_weight)
        score = model.predict_proba(valid_x)[:, 1]
        matched = matched_metrics(valid, score)
        secondary = secondary_metrics(valid, conditional_probability(valid, logit(np.clip(score, 1e-6, 1-1e-6))))
        record = {"model": "CAL", "trial": index, "C": regularization, **matched, **secondary}
        records.append(record)
        rank = (matched["top1"], matched["concordance"], matched["mrr"], -index)
        if best is None or rank > best[0]:
            best = (rank, model, record, score)
    _, model, record, score = best
    return model, record, pd.DataFrame(records), score


def oof_rank_predictions(matrix: np.ndarray, train: pd.DataFrame, selected: dict[str, Any]) -> np.ndarray:
    groups = np.asarray(sorted(train.risk_set_id.unique()))
    splitter = KFold(n_splits=5, shuffle=True, random_state=SEED + 50)
    output = np.full(len(train), np.nan)
    for fold, (fit_groups, hold_groups) in enumerate(splitter.split(groups)):
        fit_mask = train.risk_set_id.isin(groups[fit_groups]).to_numpy()
        hold_mask = train.risk_set_id.isin(groups[hold_groups]).to_numpy()
        booster, _ = fit_ranker(matrix[fit_mask], train.loc[fit_mask].reset_index(drop=True),
                                {key: selected[key] for key in rank_trial_grid()[0] if key in selected},
                                int(selected["best_iteration"]) + 1, seed=SEED + 100 + fold)
        output[hold_mask] = rank_predict(booster, matrix[hold_mask],
                                        train.loc[hold_mask].reset_index(drop=True),
                                        int(selected["best_iteration"]))
    if not np.isfinite(output).all():
        raise RuntimeError("OOF ranking prediction incomplete")
    return output


def normalized_logit_blend(frame: pd.DataFrame, p_a: np.ndarray, p_b: np.ndarray, alpha: float) -> np.ndarray:
    raw = expit((1 - alpha) * logit(np.clip(p_a, 1e-6, 1 - 1e-6)) +
                 alpha * logit(np.clip(p_b, 1e-6, 1 - 1e-6)))
    return conditional_probability(frame, np.log(np.clip(raw, EPS, None)))


def tune_fusion(train: pd.DataFrame, valid: pd.DataFrame, train_a: np.ndarray, train_b: np.ndarray,
                valid_a: np.ndarray, valid_b: np.ndarray) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray]:
    records = []
    candidates: dict[tuple[str, float], np.ndarray] = {}
    for family in ["probability_blend", "logit_blend"]:
        for alpha in np.linspace(0, 1, 11):
            if family == "probability_blend":
                probability = (1 - alpha) * valid_a + alpha * valid_b
            else:
                probability = normalized_logit_blend(valid, valid_a, valid_b, float(alpha))
            matched = matched_metrics(valid, probability)
            secondary = secondary_metrics(valid, probability)
            records.append({"model": "C", "family": family, "alpha": alpha, "C": np.nan,
                            **matched, **secondary})
            candidates[(family, float(alpha))] = probability
    train_meta = np.column_stack([logit(np.clip(train_a, 1e-6, 1-1e-6)),
                                  logit(np.clip(train_b, 1e-6, 1-1e-6))])
    valid_meta = np.column_stack([logit(np.clip(valid_a, 1e-6, 1-1e-6)),
                                  logit(np.clip(valid_b, 1e-6, 1-1e-6))])
    stack_models = {}
    for regularization in [.001, .01, .1, 1., 10., 100.]:
        model = LogisticRegression(C=regularization, max_iter=5000, random_state=SEED).fit(
            train_meta, train.target, sample_weight=train.risk_set_weight)
        raw = model.predict_proba(valid_meta)[:, 1]
        probability = conditional_probability(valid, logit(np.clip(raw, 1e-6, 1-1e-6)))
        matched = matched_metrics(valid, probability)
        secondary = secondary_metrics(valid, probability)
        records.append({"model": "C", "family": "logistic_stacking", "alpha": np.nan,
                        "C": regularization, **matched, **secondary})
        candidates[("logistic_stacking", float(regularization))] = probability
        stack_models[float(regularization)] = model
    trials = pd.DataFrame(records)
    trials["family_order"] = trials.family.map({"probability_blend": 0, "logit_blend": 1, "logistic_stacking": 2})
    winner = trials.sort_values(["top1", "concordance", "mrr", "family_order", "alpha", "C"],
                                ascending=[False, False, False, True, True, True], na_position="last").iloc[0]
    if winner.family == "logistic_stacking":
        key = (str(winner.family), float(winner.C))
        path = MODELS / "fusion_stacker.joblib"
        joblib.dump(stack_models[float(winner.C)], path)
        selected = {"family": str(winner.family), "C": float(winner.C), "alpha": None,
                    "model_path": str(path.relative_to(ROOT)), "model_sha256": sha256(path)}
    else:
        key = (str(winner.family), float(winner.alpha))
        selected = {"family": str(winner.family), "alpha": float(winner.alpha), "C": None}
    selected["validation_metrics"] = {key_name: float(winner[key_name]) for key_name in
                                      ["top1_count", "top1", "mrr", "concordance", "pr_auc", "roc_auc", "log_loss", "brier_score"]}
    return selected, trials.drop(columns="family_order"), candidates[key]


def fusion_predict(frame: pd.DataFrame, p_a: np.ndarray, p_b: np.ndarray, selected: dict[str, Any]) -> np.ndarray:
    family = selected["family"]
    if family == "probability_blend":
        return (1 - selected["alpha"]) * p_a + selected["alpha"] * p_b
    if family == "logit_blend":
        return normalized_logit_blend(frame, p_a, p_b, selected["alpha"])
    model = joblib.load(ROOT / selected["model_path"])
    matrix = np.column_stack([logit(np.clip(p_a, 1e-6, 1-1e-6)),
                              logit(np.clip(p_b, 1e-6, 1-1e-6))])
    raw = model.predict_proba(matrix)[:, 1]
    return conditional_probability(frame, logit(np.clip(raw, 1e-6, 1-1e-6)))


def geo_scores(frame: pd.DataFrame) -> np.ndarray:
    prep = joblib.load(GEO_PREPROCESSOR)
    matrix = np.asarray(prep.transform(frame[["cell_latitude", "cell_longitude"]]), dtype=np.float32)
    booster = xgb.Booster()
    booster.load_model(GEO_MODEL)
    return booster.predict(xgb.DMatrix(matrix, feature_names=list(prep.get_feature_names_out())))


def permutation_nulls(train: pd.DataFrame, valid: pd.DataFrame, train_a_x: np.ndarray,
                      valid_a_x: np.ndarray, train_b_x: np.ndarray, valid_b_x: np.ndarray,
                      selected_a: dict[str, Any], selected_b: dict[str, Any],
                      real_a: dict[str, float], real_b: dict[str, float]) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 500)
    group_indices = list(train.groupby("risk_set_id", sort=True).indices.values())
    rows = []
    for repeat in range(PERMUTATION_REPLICATES):
        labels = np.zeros(len(train), dtype=np.float32)
        for index in group_indices:
            labels[int(rng.choice(np.asarray(index, dtype=int)))] = 1.0
        for name, tx, vx, selected, real in [
            ("A", train_a_x, valid_a_x, selected_a, real_a),
            ("B", train_b_x, valid_b_x, selected_b, real_b),
        ]:
            trial = {key: selected[key] for key in rank_trial_grid()[0] if key in selected}
            booster, _ = fit_ranker(tx, train, trial, int(selected["best_iteration"]) + 1,
                                    labels=labels, seed=SEED + 1000 + repeat)
            score = rank_predict(booster, vx, valid, int(selected["best_iteration"]))
            metric = matched_metrics(valid, score)
            rows.append({"repeat": repeat, "model": name,
                         "top1": metric["top1"], "mrr": metric["mrr"],
                         "concordance": metric["concordance"],
                         "real_top1": real["top1"], "real_mrr": real["mrr"],
                         "real_concordance": real["concordance"]})
    output = pd.DataFrame(rows)
    for model, part in output.groupby("model"):
        index = output.model == model
        for key in ["top1", "mrr", "concordance"]:
            real = float(part[f"real_{key}"].iloc[0])
            p = (1 + int((part[key] >= real).sum())) / (1 + len(part))
            output.loc[index, f"empirical_p_{key}"] = p
    return output


def pairwise_frame(panel: pd.DataFrame, embeddings: np.ndarray, split_names: list[str]) -> pd.DataFrame:
    selected = panel.loc[panel.split.isin(split_names)].copy().reset_index(drop=True)
    emb_lookup = {int(row.panel_row_id): embeddings[index] for index, row in selected.iterrows()}
    rows = []
    rng = np.random.default_rng(SEED + 700)
    for risk_set_id, part in selected.groupby("risk_set_id", sort=True):
        case = part.loc[part.target == 1].iloc[0]
        for _, control in part.loc[part.target == 0].iterrows():
            delta = emb_lookup[int(case.panel_row_id)] - emb_lookup[int(control.panel_row_id)]
            sign = 1 if rng.integers(0, 2) else -1
            rows.append({"risk_set_id": risk_set_id, "event_id": case.event_id, "cell_id": case.cell_id,
                         "split": case.split, "case_source_row_id": int(case.source_row_id),
                         "control_source_row_id": int(control.source_row_id),
                         "orientation_label": 1 if sign == 1 else 0, "orientation_sign": sign,
                         "delta_day_of_year": sign * (float(case.day_of_year) - float(control.day_of_year)),
                         "delta_month": sign * (float(case.month) - float(control.month)),
                         "delta_day_of_week": sign * (float(case.day_of_week) - float(control.day_of_week)),
                         "delta_is_holiday": sign * (float(case.is_holiday) - float(control.is_holiday)),
                         "delta_is_weekend": sign * (float(case.is_weekend) - float(control.is_weekend)),
                         "embedding_distance": float(np.linalg.norm(delta)),
                         "delta_embedding": (sign * delta).astype(np.float32)})
    return pd.DataFrame(rows)


def pairwise_diagnostic(frame: pd.DataFrame) -> pd.DataFrame:
    train = frame.loc[frame.split == "train"].reset_index(drop=True)
    valid = frame.loc[frame.split == "validation"].reset_index(drop=True)
    rows = []
    for name in ["A", "B"]:
        if name == "A":
            columns = ["delta_day_of_year", "delta_month", "delta_day_of_week", "delta_is_holiday", "delta_is_weekend"]
            xt = train[columns].to_numpy(np.float32)
            xv = valid[columns].to_numpy(np.float32)
        else:
            xt = np.stack(train.delta_embedding).astype(np.float32)
            xv = np.stack(valid.delta_embedding).astype(np.float32)
        best = None
        for regularization in [.001, .01, .1, 1., 10.]:
            model = LogisticRegression(C=regularization, max_iter=5000, random_state=SEED).fit(
                xt, train.orientation_label)
            probability = model.predict_proba(xv)[:, 1]
            roc = roc_auc_score(valid.orientation_label, probability)
            record = {"model": name, "C": regularization, "validation_roc_auc": roc,
                      "validation_accuracy": float(((probability >= .5) == valid.orientation_label).mean())}
            if best is None or (roc, -regularization) > (best[0]["validation_roc_auc"], -best[0]["C"]):
                best = (record, model)
        record, model = best
        path = MODELS / f"pairwise_{name}.joblib"
        joblib.dump(model, path)
        rows.append({**record, "model_path": str(path.relative_to(ROOT)), "model_sha256": sha256(path)})
    return pd.DataFrame(rows)


def development() -> None:
    if OUT.exists() or CONFIG.exists() or REPORT.exists():
        raise SystemExit("STOP: Step 22 outputs already exist")
    OUT.mkdir(parents=True)
    MODELS.mkdir(parents=True)
    FIGURES.mkdir(parents=True)
    panel = freeze_panel()
    train = panel.loc[panel.split == "train"].reset_index(drop=True)
    valid = panel.loc[panel.split == "validation"].reset_index(drop=True)

    prep_a = dynamic_preprocessor()
    train_a_x = np.asarray(prep_a.fit_transform(train[DYNAMIC]), dtype=np.float32)
    valid_a_x = np.asarray(prep_a.transform(valid[DYNAMIC]), dtype=np.float32)
    train_b_x = load_embeddings(train)
    valid_b_x = load_embeddings(valid)

    booster_a, selected_a, trials_a, valid_a_score = tune_ranker("A", train_a_x, train, valid_a_x, valid)
    booster_b, selected_b, trials_b, valid_b_score = tune_ranker("B", train_b_x, train, valid_b_x, valid)
    booster_a.save_model(MODELS / "A_temporal_tabular.json")
    booster_b.save_model(MODELS / "B_prithvi_temporal.json")
    joblib.dump(prep_a, MODELS / "A_preprocessor.joblib")

    prep_cal = dynamic_preprocessor(scale=True)
    train_cal_x = np.asarray(prep_cal.fit_transform(train[DYNAMIC]), dtype=np.float32)
    valid_cal_x = np.asarray(prep_cal.transform(valid[DYNAMIC]), dtype=np.float32)
    cal_model, selected_cal, trials_cal, valid_cal_score = tune_calendar(train_cal_x, train, valid_cal_x, valid)
    joblib.dump(prep_cal, MODELS / "CAL_preprocessor.joblib")
    joblib.dump(cal_model, MODELS / "CAL_logistic.joblib")

    train_a_score = oof_rank_predictions(train_a_x, train, selected_a)
    train_b_score = oof_rank_predictions(train_b_x, train, selected_b)
    train_a_prob = conditional_probability(train, train_a_score)
    train_b_prob = conditional_probability(train, train_b_score)
    valid_a_prob = conditional_probability(valid, valid_a_score)
    valid_b_prob = conditional_probability(valid, valid_b_score)
    selected_c, trials_c, valid_c_prob = tune_fusion(
        train, valid, train_a_prob, train_b_prob, valid_a_prob, valid_b_prob)

    valid_geo_score = geo_scores(valid)
    valid_geo_prob = conditional_probability(valid, logit(np.clip(valid_geo_score, 1e-6, 1-1e-6)))
    valid_cal_prob = conditional_probability(valid, logit(np.clip(valid_cal_score, 1e-6, 1-1e-6)))
    predictions = valid[["panel_row_id", "risk_set_id", "event_id", "cell_id", "source_row_id",
                         "prediction_date", "target", "risk_set_weight"]].copy()
    for name, score, probability in [
        ("GEO", valid_geo_score, valid_geo_prob), ("CAL", valid_cal_score, valid_cal_prob),
        ("A", valid_a_score, valid_a_prob), ("B", valid_b_score, valid_b_prob),
        ("C", valid_c_prob, valid_c_prob),
    ]:
        predictions[f"score_{name}"] = score
        predictions[f"probability_{name}"] = probability
    atomic_frame(OUT / "validation_predictions.parquet", predictions)

    trial_table = pd.concat([trials_a, trials_b, trials_cal, trials_c], ignore_index=True, sort=False)
    atomic_frame(OUT / "model_trials.csv", trial_table)
    importance = pd.DataFrame([
        {"feature": key, "gain": value}
        for key, value in booster_a.get_score(importance_type="gain").items()
    ], columns=["feature", "gain"]).sort_values("gain", ascending=False)
    atomic_frame(OUT / "dynamic_feature_importance.csv", importance)

    real_a = matched_metrics(valid, valid_a_score)
    real_b = matched_metrics(valid, valid_b_score)
    nulls = permutation_nulls(train, valid, train_a_x, valid_a_x, train_b_x, valid_b_x,
                              selected_a, selected_b, real_a, real_b)
    atomic_frame(OUT / "permutation_nulls.csv", nulls)

    pair_train = pairwise_frame(pd.concat([train, valid], ignore_index=True),
                                np.vstack([train_b_x, valid_b_x]), ["train", "validation"])
    atomic_frame(OUT / "pairwise_differences.parquet", pair_train)
    pair_diagnostic = pairwise_diagnostic(pair_train)
    atomic_frame(OUT / "pairwise_diagnostic.csv", pair_diagnostic)

    selected_models = {
        "CAL": {**selected_cal, "model_path": "artifacts/step22/models/CAL_logistic.joblib",
                "model_sha256": sha256(MODELS / "CAL_logistic.joblib"),
                "preprocessor_path": "artifacts/step22/models/CAL_preprocessor.joblib",
                "preprocessor_sha256": sha256(MODELS / "CAL_preprocessor.joblib")},
        "A": {**selected_a, "model_path": "artifacts/step22/models/A_temporal_tabular.json",
              "model_sha256": sha256(MODELS / "A_temporal_tabular.json"),
              "preprocessor_path": "artifacts/step22/models/A_preprocessor.joblib",
              "preprocessor_sha256": sha256(MODELS / "A_preprocessor.joblib")},
        "B": {**selected_b, "model_path": "artifacts/step22/models/B_prithvi_temporal.json",
              "model_sha256": sha256(MODELS / "B_prithvi_temporal.json")},
        "C": selected_c,
    }
    config = {
        "status": "FROZEN_BEFORE_2022_TEST", "test_opened": False, "random_seed": SEED,
        "task": "rank recorded fire date above same-cell same-year recorded no-fire dates",
        "counts": {split: {"rows": len(part), "risk_sets": part.risk_set_id.nunique(),
                           "cases": int(part.target.sum())}
                   for split, part in panel.groupby("split")},
        "panel_path": "artifacts/step22/frozen_temporal_panel.csv",
        "panel_sha256": sha256(OUT / "frozen_temporal_panel.csv"),
        "split_path": "artifacts/step22/split_manifest.csv",
        "split_sha256": sha256(OUT / "split_manifest.csv"),
        "dynamic_features": DYNAMIC,
        "dynamic_limitation": "only calendar variables are timing-safe; all weather/environment fields remain excluded",
        "base_objective": "XGBoost rank:pairwise grouped by risk_set_id",
        "selection_order": ["validation_top1", "validation_concordance", "validation_mrr", "trial_index"],
        "selected_models": selected_models,
        "permutation": {"replicates": PERMUTATION_REPLICATES, "scope": "TRAIN labels shuffled within risk sets",
                        "seed": SEED + 500},
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "unit": "risk_set_id", "seed": SEED + 900},
        "verdict_rules": {
            "signal": "validation empirical permutation p(concordance)<0.05, validation concordance>0.5, TEST concordance>0.5, TEST top1>random",
            "multimodal": "C meets signal and exceeds both A/B on at least two of TEST top1/MRR/concordance",
        },
        "input_hashes": {"source": sha256(SOURCE), "embeddings": sha256(EMBEDDINGS),
                         "feature_policy": sha256(FEATURE_POLICY), "eo_contract": sha256(EO_CONTRACT),
                         "revised_panel": sha256(PANEL_SOURCE), "revised_pairs": sha256(PAIR_SOURCE)},
        "environment": {"python": platform.python_version(), "xgboost": xgb.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__},
        "new_eo_retrieval": False, "new_embeddings": False, "prithvi_finetuned": False,
    }
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    temporary = CONFIG.with_suffix(CONFIG.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    temporary.replace(CONFIG)
    atomic_json(FREEZE, {"status": config["status"], "config_sha256": sha256(CONFIG),
                         "panel_sha256": config["panel_sha256"], "test_opened": False})
    print(json.dumps({"status": config["status"], "selected_models": selected_models,
                      "validation": {name: matched_metrics(valid, predictions[f"score_{name}"])
                                     for name in MODELS_EVALUATED},
                      "permutation_summary": nulls.groupby("model").agg(
                          null_top1=("top1", "mean"), null_mrr=("mrr", "mean"),
                          null_concordance=("concordance", "mean"), p_concordance=("empirical_p_concordance", "first")
                      ).to_dict("index")}, indent=2, default=float))


def load_test(config: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    panel = pd.read_csv(OUT / "frozen_temporal_panel.csv")
    panel.prediction_date = pd.to_datetime(panel.prediction_date)
    test = panel.loc[panel.split == "test"].reset_index(drop=True)
    if len(test) != 92 or test.risk_set_id.nunique() != 23:
        raise RuntimeError("frozen TEST count changed")
    prep_a = joblib.load(ROOT / config["selected_models"]["A"]["preprocessor_path"])
    test_a_x = np.asarray(prep_a.transform(test[DYNAMIC]), dtype=np.float32)
    test_b_x = load_embeddings(test)
    return test, test_a_x, test_b_x


def bootstrap(test: pd.DataFrame) -> pd.DataFrame:
    per_model = {name: set_metric_rows(test, test[f"score_{name}"]) for name in ["A", "B", "C"]}
    base = set_metric_rows(test, np.zeros(len(test)))
    for key in ["top1", "mrr", "concordance"]:
        base[key] = base[f"random_{key}"]
    groups = sorted(test.risk_set_id.unique())
    lookup = {name: frame.set_index("risk_set_id") for name, frame in {**per_model, "RANDOM": base}.items()}
    rng = np.random.default_rng(SEED + 900)
    comparisons = [("B-A", "B", "A"), ("C-A", "C", "A"), ("C-B", "C", "B"),
                   ("A-RANDOM", "A", "RANDOM"), ("B-RANDOM", "B", "RANDOM"),
                   ("C-RANDOM", "C", "RANDOM")]
    samples = {(label, metric): [] for label, _, _ in comparisons for metric in ["top1", "mrr", "concordance"]}
    for _ in range(BOOTSTRAP_REPLICATES):
        chosen = rng.choice(groups, len(groups), replace=True)
        for label, left, right in comparisons:
            for metric in ["top1", "mrr", "concordance"]:
                samples[(label, metric)].append(float(lookup[left].loc[chosen, metric].mean() -
                                                             lookup[right].loc[chosen, metric].mean()))
    rows = []
    for label, left, right in comparisons:
        for metric in ["top1", "mrr", "concordance"]:
            distribution = np.asarray(samples[(label, metric)])
            observed = float(lookup[left][metric].mean() - lookup[right][metric].mean())
            rows.append({"comparison": label, "metric": metric, "observed": observed,
                         "ci_lower": np.quantile(distribution, .025), "ci_upper": np.quantile(distribution, .975),
                         "replicates": BOOTSTRAP_REPLICATES, "risk_sets": len(groups)})
    return pd.DataFrame(rows)


def all_metrics(validation: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, frame in [("validation", validation), ("test", test)]:
        random = random_metrics(frame)
        rows.append({"split": split, "model": "RANDOM", **random,
                     "pr_auc": np.nan, "roc_auc": .5, "log_loss": np.nan, "brier_score": np.nan})
        for name in MODELS_EVALUATED:
            matched = matched_metrics(frame, frame[f"score_{name}"])
            secondary = secondary_metrics(frame, frame[f"probability_{name}"])
            rows.append({"split": split, "model": name, **matched, **secondary})
    return pd.DataFrame(rows)


def event_metrics(metrics_frame: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = []
    for model in MODELS_EVALUATED:
        score = metrics_frame[f"score_{model}"].to_numpy(float)
        work = metrics_frame[["risk_set_id", "target"]].copy()
        work["score"] = score
        for fraction in [.05, .10, .20]:
            hits = []
            for _, part in work.groupby("risk_set_id"):
                rank = 1 + int((part.score > part.loc[part.target == 1, "score"].iloc[0] + 1e-12).sum())
                hits.append(rank <= max(1, int(math.ceil(fraction * len(part)))))
            rows.append({"split": split, "model": model, "top_fraction": fraction,
                         "risk_sets": len(hits), "event_hit_count": int(np.sum(hits)),
                         "event_hit_rate": float(np.mean(hits))})
    return pd.DataFrame(rows)


def examples(test: pd.DataFrame) -> pd.DataFrame:
    per_b = set_metric_rows(test, test.score_B).set_index("risk_set_id")
    per_c = set_metric_rows(test, test.score_C).set_index("risk_set_id")
    per_a = set_metric_rows(test, test.score_A).set_index("risk_set_id")
    margin = per_b.case_score - per_b.max_control_score
    chosen: list[tuple[str, str]] = []
    correct = margin[margin > 0]
    incorrect = margin[margin <= 0]
    if len(correct): chosen.append((str(correct.idxmax()), "strongest_correct_B"))
    if len(incorrect): chosen.append((str(incorrect.idxmin()), "strongest_incorrect_B"))
    rescue = per_b.index[(per_b.top1 == 0) & (per_c.top1 > 0)]
    if len(rescue): chosen.append((str(sorted(rescue)[0]), "fusion_rescue"))
    disagreement = (per_a.mrr - per_b.mrr).abs().sort_values(ascending=False)
    if len(disagreement): chosen.append((str(disagreement.index[0]), "largest_A_B_rank_disagreement"))
    unique = []
    seen = set()
    for risk_set_id, kind in chosen:
        if risk_set_id not in seen:
            unique.append((risk_set_id, kind)); seen.add(risk_set_id)
    rows = []
    for risk_set_id, kind in unique[:5]:
        part = test.loc[test.risk_set_id == risk_set_id].sort_values(["target", "prediction_date"], ascending=[False, True])
        case = part.loc[part.target == 1].iloc[0]
        record = {"example_type": kind, "risk_set_id": risk_set_id, "cell_id": case.cell_id,
                  "fire_date": str(pd.Timestamp(case.prediction_date).date()),
                  "control_dates": json.dumps([str(pd.Timestamp(value).date()) for value in part.loc[part.target == 0, "prediction_date"]])}
        for model in ["A", "B", "C"]:
            record[f"scores_{model}"] = json.dumps(part[f"score_{model}"].round(8).tolist())
            record[f"case_rank_{model}"] = int(1 + (part[f"score_{model}"] > case[f"score_{model}"] + 1e-12).sum())
        rows.append(record)
    return pd.DataFrame(rows)


def plot_results(metrics: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    test = metrics.loc[metrics.split == "test"].set_index("model")
    names = ["RANDOM", "GEO", "CAL", "A", "B", "C"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, metric in zip(axes, ["top1", "mrr", "concordance"]):
        axis.bar(names, [test.loc[name, metric] for name in names], color="#477998")
        axis.set_title(metric.upper())
        axis.tick_params(axis="x", rotation=35)
        axis.grid(axis="y", alpha=.25)
    fig.suptitle("Frozen 2022 matched temporal-panel metrics")
    fig.tight_layout()
    fig.savefig(FIGURES / "test_matched_metrics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    selected = metrics.loc[metrics.model.isin(["A", "B", "C"])]
    fig, axis = plt.subplots(figsize=(8, 4.5))
    width = .25
    x = np.arange(3)
    for offset, split in zip([-.125, .125], ["validation", "test"]):
        part = selected.loc[selected.split == split].set_index("model").reindex(["A", "B", "C"])
        axis.bar(x + offset, part.concordance, width, label=split)
    axis.set_xticks(x, ["A", "B", "C"])
    axis.axhline(.5, color="black", linestyle="--", linewidth=1)
    axis.set(ylabel="Pairwise concordance", title="2021 validation vs 2022 TEST")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "validation_test_concordance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def md_table(frame: pd.DataFrame, digits: int = 5) -> str:
    display = frame.copy()
    for column in display.select_dtypes(include=[np.number]).columns:
        display[column] = display[column].map(lambda value: "NA" if pd.isna(value) else f"{value:.{digits}f}")
    columns = list(display.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in display.itertuples(index=False, name=None):
        lines.append("| " + " | ".join("NA" if pd.isna(value) else str(value) for value in row) + " |")
    return "\n".join(lines)


def report_text(config: dict[str, Any], metrics: pd.DataFrame, bootstrap_frame: pd.DataFrame,
                nulls: pd.DataFrame, pairwise: pd.DataFrame, examples_frame: pd.DataFrame,
                event: pd.DataFrame, verdict: str) -> str:
    null_summary = nulls.groupby("model").agg(
        null_top1_mean=("top1", "mean"), null_mrr_mean=("mrr", "mean"),
        null_concordance_mean=("concordance", "mean"), real_top1=("real_top1", "first"),
        real_mrr=("real_mrr", "first"), real_concordance=("real_concordance", "first"),
        p_top1=("empirical_p_top1", "first"), p_mrr=("empirical_p_mrr", "first"),
        p_concordance=("empirical_p_concordance", "first"),
    ).reset_index()
    return f"""# Step 22 — temporal panel models

## Executive summary

The frozen same-cell temporal experiment is complete. Models were selected using 224 TRAIN risk sets from 2020 and 100 VALIDATION risk sets from 2021 before the 23-risk-set 2022 TEST was opened once. No EO retrieval, new embedding generation, Prithvi fine-tuning, static geography, or timing-uncertain weather feature entered A/B/C.

Final verdict: **{verdict}**.

## Task and data

The task is to rank one recorded fire date above same-cell, same-year recorded no-fire controls. The frozen cohort contains 347 risk sets and 1,613 rows. Each case has weight 1 and its controls share total weight 1. All risk sets and fire components are split atomically by year.

## Feature limitation

A_TEMPORAL_TABULAR uses only `{', '.join(DYNAMIC)}`. These are the only features currently marked timing-safe; all 170 weather/environment variables remain excluded because their prediction-time anchor is unresolved. CAL uses the same calendar inputs in a lower-capacity logistic model. B uses only the frozen eo_contract_v2 192-D Prithvi T4 embedding.

## Matched metrics

{md_table(metrics[["split", "model", "risk_sets", "top1_count", "top1", "mrr", "concordance", "pr_auc", "roc_auc", "log_loss", "brier_score"]])}

![Matched metrics](../artifacts/step22/figures/test_matched_metrics.png)

Random expected top-1 is computed per set as `1 / set_size`; ties receive random-order expected credit. Matched top-1, MRR, and pairwise concordance are primary. Global probability metrics use risk-set-balanced weights and within-set normalized scores.

## Risk-set bootstrap

{md_table(bootstrap_frame)}

The paired bootstrap resampled the 23 TEST risk sets 2,000 times. Wide intervals are expected and constrain interpretation.

## Permutation controls

{md_table(null_summary)}

Each null selects a random TRAIN case within every fixed risk set, retrains the frozen A/B configuration, and evaluates against unchanged 2021 labels. Geography, dates, features, and membership remain fixed.

## 2021 versus 2022

![Validation vs TEST](../artifacts/step22/figures/validation_test_concordance.png)

Validation provides the larger development result; TEST is a small out-of-time confirmation and is not pooled with validation.

## Pairwise signed-orientation diagnostic

{md_table(pairwise)}

The case-control difference orientation was deterministically randomized before fitting. B dimensions are not assigned physical meaning. Euclidean embedding distance is descriptive only.

## Event capture

{md_table(event)}

## Examples

{md_table(examples_frame)}

Examples were selected after metrics were frozen by deterministic rules spanning strongest B success, strongest B failure, fusion rescue when available, and maximum A/B disagreement.

## Frozen model definitions

```json
{json.dumps(config['selected_models'], indent=2)}
```

## Scientific interpretation

The verdict is **{verdict}** under predeclared rules. This is conditional discrimination within sampled matched risk sets, not calibrated population ignition probability. The 2022 result contains only 23 fire cases and must not support strong claims when intervals include chance or model differences include zero.

## Reproducibility

- Frozen panel and split hashes were written before TEST.
- TEST was evaluated once by a hash-gated runner.
- Source SHA-256 remained `{SOURCE_SHA256}`.
- No new EO data, credentials, signed URLs, or raster caches were used.
"""


def evaluation() -> None:
    if TEST_MARKER.exists():
        raise SystemExit("STOP: Step 22 TEST already evaluated")
    config = yaml.safe_load(CONFIG.read_text())
    gate = json.loads(FREEZE.read_text())
    if gate != {"status": "FROZEN_BEFORE_2022_TEST", "config_sha256": sha256(CONFIG),
                "panel_sha256": config["panel_sha256"], "test_opened": False}:
        raise SystemExit("STOP: Step 22 freeze hash gate failed")
    test, test_a_x, test_b_x = load_test(config)
    validation = pd.read_parquet(OUT / "validation_predictions.parquet")

    selected_a = config["selected_models"]["A"]
    selected_b = config["selected_models"]["B"]
    booster_a = xgb.Booster(); booster_a.load_model(ROOT / selected_a["model_path"])
    booster_b = xgb.Booster(); booster_b.load_model(ROOT / selected_b["model_path"])
    test_a_score = rank_predict(booster_a, test_a_x, test, int(selected_a["best_iteration"]))
    test_b_score = rank_predict(booster_b, test_b_x, test, int(selected_b["best_iteration"]))
    test_a_prob = conditional_probability(test, test_a_score)
    test_b_prob = conditional_probability(test, test_b_score)

    prep_cal = joblib.load(ROOT / config["selected_models"]["CAL"]["preprocessor_path"])
    cal_model = joblib.load(ROOT / config["selected_models"]["CAL"]["model_path"])
    test_cal_x = np.asarray(prep_cal.transform(test[DYNAMIC]), dtype=np.float32)
    test_cal_score = cal_model.predict_proba(test_cal_x)[:, 1]
    test_cal_prob = conditional_probability(test, logit(np.clip(test_cal_score, 1e-6, 1-1e-6)))
    test_geo_score = geo_scores(test)
    test_geo_prob = conditional_probability(test, logit(np.clip(test_geo_score, 1e-6, 1-1e-6)))
    test_c_prob = fusion_predict(test, test_a_prob, test_b_prob, config["selected_models"]["C"])

    predictions = test[["panel_row_id", "risk_set_id", "event_id", "cell_id", "source_row_id",
                        "prediction_date", "target", "risk_set_weight"]].copy()
    for name, score, probability in [
        ("GEO", test_geo_score, test_geo_prob), ("CAL", test_cal_score, test_cal_prob),
        ("A", test_a_score, test_a_prob), ("B", test_b_score, test_b_prob), ("C", test_c_prob, test_c_prob),
    ]:
        predictions[f"score_{name}"] = score
        predictions[f"probability_{name}"] = probability
    atomic_frame(OUT / "test_predictions.parquet", predictions)

    metrics = all_metrics(validation, predictions)
    atomic_frame(OUT / "matched_metrics.csv", metrics)
    bootstrap_frame = bootstrap(predictions)
    atomic_frame(OUT / "bootstrap.csv", bootstrap_frame)
    event = pd.concat([event_metrics(validation, "validation"), event_metrics(predictions, "test")], ignore_index=True)
    atomic_frame(OUT / "event_metrics.csv", event)

    pair_existing = pd.read_parquet(OUT / "pairwise_differences.parquet")
    pair_test = pairwise_frame(test, test_b_x, ["test"])
    pair_all = pd.concat([pair_existing, pair_test], ignore_index=True)
    atomic_frame(OUT / "pairwise_differences.parquet", pair_all)
    pair_diag = pd.read_csv(OUT / "pairwise_diagnostic.csv")
    test_diag = []
    for row in pair_diag.itertuples():
        part = pair_test
        if row.model == "A":
            columns = ["delta_day_of_year", "delta_month", "delta_day_of_week", "delta_is_holiday", "delta_is_weekend"]
            matrix = part[columns].to_numpy(np.float32)
        else:
            matrix = np.stack(part.delta_embedding).astype(np.float32)
        model = joblib.load(ROOT / row.model_path)
        probability = model.predict_proba(matrix)[:, 1]
        test_diag.append({"model": row.model, "validation_roc_auc": row.validation_roc_auc,
                          "validation_accuracy": row.validation_accuracy,
                          "test_roc_auc": roc_auc_score(part.orientation_label, probability),
                          "test_accuracy": float(((probability >= .5) == part.orientation_label).mean()),
                          "mean_embedding_distance": float(part.embedding_distance.mean()) if row.model == "B" else np.nan})
    pairwise_summary = pd.DataFrame(test_diag)
    atomic_frame(OUT / "pairwise_diagnostic_metrics.csv", pairwise_summary)

    examples_frame = examples(predictions)
    atomic_frame(OUT / "example_risk_sets.csv", examples_frame)
    nulls = pd.read_csv(OUT / "permutation_nulls.csv")
    test_index = metrics.loc[metrics.split == "test"].set_index("model")
    validation_index = metrics.loc[metrics.split == "validation"].set_index("model")
    null_p = nulls.groupby("model").empirical_p_concordance.first().to_dict()
    random_top1 = test_index.loc["RANDOM", "top1"]
    signal_a = bool(null_p["A"] < .05 and validation_index.loc["A", "concordance"] > .5 and
                    test_index.loc["A", "concordance"] > .5 and test_index.loc["A", "top1"] > random_top1)
    signal_b = bool(null_p["B"] < .05 and validation_index.loc["B", "concordance"] > .5 and
                    test_index.loc["B", "concordance"] > .5 and test_index.loc["B", "top1"] > random_top1)
    c_better = sum(test_index.loc["C", key] > max(test_index.loc["A", key], test_index.loc["B", key])
                   for key in ["top1", "mrr", "concordance"])
    if (signal_a or signal_b) and c_better >= 2:
        verdict = "MULTIMODAL TEMPORAL SIGNAL"
    elif signal_b:
        verdict = "PRITHVI TEMPORAL SIGNAL"
    elif signal_a:
        verdict = "TABULAR TEMPORAL SIGNAL"
    else:
        verdict = "NO TEMPORAL SIGNAL"
    plot_results(metrics)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT.with_suffix(REPORT.suffix + ".tmp")
    temporary.write_text(report_text(config, metrics, bootstrap_frame, nulls, pairwise_summary,
                                     examples_frame, event, verdict))
    temporary.replace(REPORT)
    summary = {"status": "STEP22_COMPLETE", "verdict": verdict,
               "counts": config["counts"], "metrics": metrics.to_dict("records"),
               "bootstrap": bootstrap_frame.to_dict("records"),
               "permutation": nulls.groupby("model").agg(
                   null_top1=("top1", "mean"), null_mrr=("mrr", "mean"),
                   null_concordance=("concordance", "mean"), p_top1=("empirical_p_top1", "first"),
                   p_mrr=("empirical_p_mrr", "first"), p_concordance=("empirical_p_concordance", "first")
               ).to_dict("index"), "temporal_models_run": True, "new_eo_retrieval": False}
    atomic_json(OUT / "result_summary.json", summary)
    atomic_json(TEST_MARKER, {"status": "TEST_2022_EVALUATED_ONCE", "config_sha256": sha256(CONFIG),
                              "test_rows": len(test), "test_risk_sets": test.risk_set_id.nunique(),
                              "verdict": verdict})
    print(json.dumps(summary, indent=2, default=float))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["develop", "evaluate"])
    phase = parser.parse_args().phase
    development() if phase == "develop" else evaluation()


if __name__ == "__main__":
    main()
