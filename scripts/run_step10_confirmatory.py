#!/usr/bin/env python3
"""Local-only, gated Step 10 confirmatory geography-controlled benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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

OUT = ROOT / "artifacts/step10"
MODELS = OUT / "models"
FIGURES = OUT / "figures"
CONFIG = ROOT / "configs/step10_confirmatory_models.yaml"
DESIGN_FREEZE = OUT / "design_freeze.json"
MODEL_FREEZE = OUT / "model_freeze.json"
TEST_MARKER = OUT / "confirmatory_test_opened_once.json"
SOURCE = ROOT / "fire_dataset_v1.0.0.parquet"
EMBEDDINGS = ROOT / "artifacts/step9/v2_full_embeddings.parquet"
PROVENANCE = ROOT / "artifacts/step9/v2_full_provenance.parquet"
OLD_COHORT = ROOT / "artifacts/step6/model_benchmark/matched_cohort.csv"
EO_CONTRACT = ROOT / "configs/eo_contract_v2.yaml"
FEATURE_POLICY = ROOT / "configs/feature_policy.yaml"
SEED = 20260818

STATIC = ["latitude", "longitude", "sea_distance"]
DYNAMIC = ["is_holiday", "day_of_week", "day_of_year", "is_weekend", "year", "month", "season"]
RISK_BANDS = ["Very Low", "Low", "Moderate", "High", "Very High"]
BACKGROUND_WEIGHTS = [0.25, 0.50, 1.00]

# Frozen from metadata-only design capacity, before any confirmatory model performance.
TEST_SUPERGROUPS = {"g22_-4", "g20_-5", "g21_-6", "g23_-2", "g20_-6", "g19_-5"}
VALIDATION_SUPERGROUPS = {"g20_-7", "g23_-3", "g21_-3", "g22_-5", "g22_-3", "g18_-8", "g23_-5"}
TRAIN_END = pd.Timestamp("2020-08-31")
VALIDATION_START = pd.Timestamp("2020-09-15")
VALIDATION_END = pd.Timestamp("2020-12-31")
TEST_START = pd.Timestamp("2021-02-01")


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


def array_hash(values: Iterable[int]) -> str:
    payload = "\n".join(map(str, sorted(map(int, values)))).encode()
    return hashlib.sha256(payload).hexdigest()


def backend() -> tuple[str, dict[str, Any]]:
    data = xgb.DMatrix(np.eye(8, dtype=np.float32), label=np.arange(8) % 2)
    try:
        xgb.train(
            {"objective": "binary:logistic", "tree_method": "hist", "device": "cuda", "seed": SEED},
            data,
            num_boost_round=2,
            verbose_eval=False,
        )
        return "cuda", {"tree_method": "hist", "device": "cuda"}
    except Exception:
        return "cpu", {"tree_method": "hist", "device": "cpu", "nthread": 16}


def trial_grid() -> list[dict[str, Any]]:
    values = [
        (2, .02, 1, 1.0, 1.0, 0.0, 1.0),
        (2, .05, 5, .9, .9, 0.0, 3.0),
        (2, .08, 10, .8, .8, .1, 5.0),
        (3, .02, 1, .9, 1.0, 0.0, 3.0),
        (3, .04, 3, .8, .9, .05, 5.0),
        (3, .06, 8, 1.0, .8, .1, 8.0),
        (3, .10, 15, .8, .7, .25, 12.0),
        (4, .02, 3, 1.0, .8, 0.0, 5.0),
        (4, .04, 8, .9, .7, .1, 8.0),
        (4, .06, 15, .8, .9, .25, 12.0),
        (4, .08, 25, .8, .6, .5, 16.0),
        (5, .02, 5, .8, .8, .1, 8.0),
        (5, .03, 10, .9, .7, .25, 12.0),
        (5, .05, 20, .8, .6, .5, 16.0),
        (5, .07, 30, .7, .8, 1.0, 20.0),
        (6, .015, 8, .9, .7, .25, 12.0),
        (6, .025, 15, .8, .6, .5, 16.0),
        (6, .04, 30, .7, .8, 1.0, 24.0),
        (7, .015, 10, .8, .6, .5, 20.0),
        (7, .025, 25, .7, .7, 1.0, 24.0),
        (8, .01, 15, .8, .7, .5, 20.0),
        (8, .02, 30, .7, .6, 1.0, 30.0),
        (4, .03, 40, .75, .75, 1.5, 32.0),
        (3, .03, 50, .7, .65, 2.0, 40.0),
    ]
    return [
        {
            "max_depth": depth,
            "learning_rate": rate,
            "min_child_weight": child,
            "subsample": subsample,
            "colsample_bytree": columns,
            "reg_alpha": alpha,
            "reg_lambda": regularization,
            "n_estimators": 1800,
        }
        for depth, rate, child, subsample, columns, alpha, regularization in values
    ]


def xgb_parameters(search: dict[str, Any], backend_params: dict[str, Any]) -> dict[str, Any]:
    return {
        "objective": "binary:logistic",
        "eval_metric": ["logloss", "aucpr"],
        "seed": SEED,
        **backend_params,
        **{key: value for key, value in search.items() if key != "n_estimators"},
    }


def load_population_metadata() -> tuple[pd.DataFrame, pd.DataFrame]:
    embedding_meta = pd.read_parquet(
        EMBEDDINGS,
        columns=["source_row_id", "split", "target_date", "sensor_composition", "embedding_sha256"],
    )
    embedding_meta = embedding_meta.rename(columns={"split": "original_primary_split"})
    old = pd.read_csv(OLD_COHORT)
    old_ids = set(old.source_row_id.astype(int))
    embedding_meta["old_exploratory_cohort"] = embedding_meta.source_row_id.isin(old_ids)
    eligible = embedding_meta[~embedding_meta.old_exploratory_cohort].copy()
    tabular = load_tabular(SOURCE, eligible.source_row_id)
    eligible = eligible.merge(tabular, on="source_row_id", validate="one_to_one")
    labels = pd.read_parquet(SOURCE, columns=["is_fire"])
    labels.insert(0, "source_row_id", np.arange(len(labels), dtype=np.int64))
    eligible = eligible.merge(
        labels[labels.source_row_id.isin(set(eligible.source_row_id.astype(int)))],
        on="source_row_id",
        validate="one_to_one",
    )
    eligible["target_date"] = pd.to_datetime(eligible.target_date)
    return eligible, old


def supergroup(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [f"g{math.floor(float(a) / 1.5)}_{math.floor(float(o) / 1.5)}" for a, o in zip(frame.latitude, frame.longitude)],
        index=frame.index,
    )


def assign_candidate_split(frame: pd.DataFrame) -> pd.Series:
    values = np.full(len(frame), "excluded_design", dtype=object)
    group = frame.supergroup.astype(str)
    date = frame.target_date
    train_groups = ~(group.isin(TEST_SUPERGROUPS | VALIDATION_SUPERGROUPS))
    values[train_groups & date.le(TRAIN_END)] = "train"
    values[group.isin(VALIDATION_SUPERGROUPS) & date.between(VALIDATION_START, VALIDATION_END)] = "validation"
    values[group.isin(TEST_SUPERGROUPS) & date.ge(TEST_START)] = "test"
    return pd.Series(values, index=frame.index)


def fit_matching_objects(candidates: pd.DataFrame) -> dict[str, Any]:
    train = candidates[candidates.candidate_split == "train"]
    if train.empty:
        raise RuntimeError("No candidate TRAIN rows")
    edges = np.quantile(train.sea_distance.astype(float), [0, .25, .5, .75, 1]).astype(float)
    edges = np.unique(edges)
    if len(edges) < 3:
        raise RuntimeError("TRAIN-derived sea-distance quartiles collapsed")
    scaler = StandardScaler().fit(train[STATIC])
    return {"sea_edges": edges.tolist(), "static_scaler": scaler}


def assign_stratum(frame: pd.DataFrame, objects: dict[str, Any]) -> pd.Series:
    edges = np.asarray(objects["sea_edges"], dtype=float)
    bins = np.clip(np.digitize(frame.sea_distance.to_numpy(dtype=float), edges[1:-1]), 0, len(edges) - 2)
    return pd.Series([f"{group}_q{int(q)}" for group, q in zip(frame.supergroup, bins)], index=frame.index)


def greedy_match(frame: pd.DataFrame, objects: dict[str, Any]) -> pd.DataFrame:
    """One-to-one within-split/stratum matching; no cross-stratum fallback."""
    scaler: StandardScaler = objects["static_scaler"]
    work = frame[frame.candidate_split.isin(["train", "validation", "test"])].copy()
    work["_static"] = list(scaler.transform(work[STATIC]).astype(np.float32))
    records: list[dict[str, Any]] = []
    pair_number = 0
    for (split, stratum), part in work.groupby(["candidate_split", "stratum"], sort=True):
        fires = part[part.is_fire == 1].sort_values("source_row_id")
        backgrounds = part[part.is_fire == 0].sort_values("source_row_id")
        available = set(backgrounds.source_row_id.astype(int))
        background_map = backgrounds.set_index("source_row_id")
        for _, fire in fires.iterrows():
            if not available:
                break
            candidates = background_map.loc[sorted(available)]
            tiers = [
                (1, (candidates.year == fire.year) & (candidates.month == fire.month)),
                (2, (candidates.year == fire.year) & (candidates.season == fire.season)),
                (3, candidates.year == fire.year),
            ]
            chosen: int | None = None
            chosen_distance = float("nan")
            chosen_tier = -1
            for tier, mask in tiers:
                subset = candidates.loc[mask]
                if subset.empty:
                    continue
                distance = np.array([
                    np.linalg.norm(np.asarray(value, dtype=float) - np.asarray(fire["_static"], dtype=float))
                    for value in subset._static
                ])
                minimum = float(distance.min())
                position = int(np.flatnonzero(np.isclose(distance, minimum, rtol=0, atol=1e-12))[0])
                chosen = int(subset.iloc[position].name)
                chosen_distance = minimum
                chosen_tier = tier
                break
            if chosen is None:
                continue
            background = background_map.loc[chosen]
            available.remove(chosen)
            pair_number += 1
            records.append({
                "pair_id": f"{split}_{pair_number:07d}",
                "split": split,
                "stratum": stratum,
                "supergroup": str(fire.supergroup),
                "fire_source_row_id": int(fire.source_row_id),
                "background_source_row_id": chosen,
                "fire_target_date": fire.target_date,
                "background_target_date": background.target_date,
                "matching_tier": chosen_tier,
                "static_distance": chosen_distance,
            })
    return pd.DataFrame(records)


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)
        self.rank = np.zeros(n, dtype=np.int8)

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = int(self.parent[value])
        return value

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left == right:
            return
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1


def haversine(lat: float, lon: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    a1, o1 = np.radians(lat), np.radians(lon)
    a2, o2 = np.radians(lat2), np.radians(lon2)
    value = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.minimum(value, 1)))


def component_weights(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.sort_values(["target_date", "source_row_id"]).reset_index(drop=True)
    dates = work.target_date.to_numpy(dtype="datetime64[D]").astype(np.int64)
    lat = work.latitude.to_numpy(float)
    lon = work.longitude.to_numpy(float)
    labels = work.is_fire.to_numpy(np.int8)
    union = UnionFind(len(work))
    for index in range(len(work)):
        stop = int(np.searchsorted(dates, dates[index] + 14, side="right"))
        candidates = np.arange(index + 1, stop)
        candidates = candidates[labels[candidates] == labels[index]]
        if len(candidates):
            close = candidates[haversine(lat[index], lon[index], lat[candidates], lon[candidates]) <= 10]
            for other in close:
                union.union(index, int(other))
    roots = np.array([union.find(index) for index in range(len(work))])
    root_to_component = {root: f"c{number:07d}" for number, root in enumerate(sorted(set(roots)))}
    work["component_id"] = [root_to_component[root] for root in roots]
    sizes = work.component_id.value_counts().to_dict()
    work["component_size"] = work.component_id.map(sizes).astype(int)
    work["density_weight"] = 1.0 / work.component_size.astype(float)
    for (split, label), indices in work.groupby(["split", "is_fire"]).groups.items():
        mean = float(work.loc[indices, "density_weight"].mean())
        work.loc[indices, "density_weight"] /= mean
    return work[["source_row_id", "component_id", "component_size", "density_weight"]]


def dynamic_preprocessor() -> ColumnTransformer:
    categorical = ["season", "day_of_week", "month"]
    binary = ["is_holiday", "is_weekend"]
    numeric = ["day_of_year", "year"]
    return ColumnTransformer([
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
        ]), categorical),
        ("binary", Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]), binary),
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
    ], remainder="drop", verbose_feature_names_out=True)


def diagnostic_preprocessor(columns: list[str], categorical: bool = False) -> ColumnTransformer:
    if categorical:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
        ])
    else:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
    return ColumnTransformer([("features", pipe, columns)], remainder="drop", verbose_feature_names_out=True)


def safe_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    if len(np.unique(y)) < 2:
        return {"pr_auc": float("nan"), "roc_auc": float("nan"), "log_loss": float("nan"), "brier_score": float("nan")}
    return probability_metrics(y, probability)


def fit_one(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    names: list[str],
    search: dict[str, Any],
    backend_params: dict[str, Any],
    weights: np.ndarray,
    early_stopping: int = 75,
) -> tuple[xgb.Booster, np.ndarray, np.ndarray, int, dict[str, Any]]:
    dtrain = xgb.DMatrix(x_train, label=y_train, weight=weights, feature_names=names)
    dvalidation = xgb.DMatrix(x_validation, label=y_validation, feature_names=names)
    parameters = xgb_parameters(search, backend_params)
    booster = xgb.train(
        parameters,
        dtrain,
        num_boost_round=int(search["n_estimators"]),
        evals=[(dtrain, "train"), (dvalidation, "validation")],
        early_stopping_rounds=early_stopping,
        verbose_eval=False,
    )
    iteration = int(booster.best_iteration)
    train_probability = booster.predict(dtrain, iteration_range=(0, iteration + 1))
    validation_probability = booster.predict(dvalidation, iteration_range=(0, iteration + 1))
    return booster, train_probability, validation_probability, iteration, parameters


def load_matched(include_embeddings: bool = False) -> pd.DataFrame:
    frame = pd.read_csv(OUT / "matched_cohort.csv")
    frame["target_date"] = pd.to_datetime(frame.target_date)
    tabular = load_tabular(SOURCE, frame.source_row_id)
    frame = frame.drop(columns=[column for column in DYNAMIC + STATIC if column in frame.columns])
    frame = frame.merge(tabular, on="source_row_id", validate="one_to_one")
    if include_embeddings:
        frame = frame.merge(load_embeddings(EMBEDDINGS, frame.source_row_id), on="source_row_id", validate="one_to_one")
    return frame


def design() -> None:
    if DESIGN_FREEZE.exists() or MODEL_FREEZE.exists() or TEST_MARKER.exists():
        raise SystemExit("STOP: Step 10 design is already frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    eligible, old = load_population_metadata()
    write_frame(
        OUT / "exploratory_cohort_membership.csv",
        old[["source_row_id", "split"]].rename(columns={"split": "exploratory_split"}).assign(
            excluded_from_step10=True,
            exclusion_reason="entire_prior_20k-derived exploratory EO cohort",
        ),
    )
    eligible["supergroup"] = supergroup(eligible)
    eligible["candidate_split"] = assign_candidate_split(eligible)
    objects = fit_matching_objects(eligible)
    joblib.dump(objects, OUT / "matching_objects.joblib")
    eligible["stratum"] = assign_stratum(eligible, objects)
    pairs = greedy_match(eligible, objects)
    if pairs.empty:
        raise RuntimeError("No confirmatory matches")
    ids = set(pairs.fire_source_row_id.astype(int)) | set(pairs.background_source_row_id.astype(int))
    matched = eligible[eligible.source_row_id.isin(ids)].copy()
    matched = matched.rename(columns={"candidate_split": "split"})
    if len(matched) != 2 * len(pairs) or matched.source_row_id.nunique() != len(matched):
        raise RuntimeError("Confirmatory one-to-one matching invariant failed")
    pair_map = pd.concat([
        pairs[["pair_id", "fire_source_row_id"]].rename(columns={"fire_source_row_id": "source_row_id"}),
        pairs[["pair_id", "background_source_row_id"]].rename(columns={"background_source_row_id": "source_row_id"}),
    ], ignore_index=True)
    matched = matched.merge(pair_map, on="source_row_id", validate="one_to_one")
    weights = component_weights(matched)
    matched = matched.merge(weights, on="source_row_id", validate="one_to_one")
    component_splits = matched.groupby("component_id").split.nunique()
    if int((component_splits > 1).sum()) != 0:
        raise RuntimeError("Spatiotemporal components cross confirmatory splits")
    if set(matched[matched.split == "test"].supergroup.unique()) != TEST_SUPERGROUPS:
        raise RuntimeError("Frozen TEST supergroup set changed or lost all matches")
    if set(matched[matched.split == "validation"].supergroup) & set(matched[matched.split == "train"].supergroup):
        raise RuntimeError("TRAIN and VALIDATION supergroups overlap")
    if set(matched.source_row_id.astype(int)) & set(old.source_row_id.astype(int)):
        raise RuntimeError("Exploratory cohort leaked into Step 10")
    matched["old_exploratory_cohort"] = False
    matched = matched.sort_values(["split", "source_row_id"]).reset_index(drop=True)
    split_columns = [
        "source_row_id", "split", "is_fire", "target_date", "year", "month", "season",
        "latitude", "longitude", "sea_distance", "stratum", "supergroup", "pair_id",
        "component_id", "component_size", "density_weight", "sensor_composition",
        "embedding_sha256", "old_exploratory_cohort",
    ]
    split_frame = matched[split_columns].copy()
    write_frame(OUT / "matched_cohort.csv", split_frame)
    write_frame(OUT / "confirmatory_split.csv", split_frame)
    write_frame(OUT / "matching_pairs.csv", pairs)
    write_frame(OUT / "component_weights.csv", weights)
    counts = split_frame.groupby("split").agg(rows=("source_row_id", "size"), positives=("is_fire", "sum"), supergroups=("supergroup", "nunique"), components=("component_id", "nunique")).to_dict("index")
    hashes = {split: row_hash(part) for split, part in split_frame.groupby("split")}
    design_summary = {
        "status": "confirmatory_split_frozen_before_modeling",
        "source_rows_2020plus_with_embeddings": 104068,
        "entire_exploratory_cohort_excluded": int(len(old)),
        "remaining_eligible_before_design": int(len(eligible)),
        "counts": counts,
        "row_hashes": hashes,
        "test_supergroups": sorted(TEST_SUPERGROUPS),
        "validation_supergroups": sorted(set(split_frame.loc[split_frame.split == "validation", "supergroup"])),
        "train_supergroups": sorted(set(split_frame.loc[split_frame.split == "train", "supergroup"])),
        "time_windows": {
            "train": f"through {TRAIN_END.date().isoformat()}",
            "validation": f"{VALIDATION_START.date().isoformat()} through {VALIDATION_END.date().isoformat()}",
            "test": f"from {TEST_START.date().isoformat()}",
        },
        "embargoes": {"train_validation_days": 14, "validation_test_days": 31},
        "stratum": "1.5-degree geographic grid plus TRAIN-derived sea-distance quartile",
        "matching": "within split/stratum; exact year-month, then year-season, then year; nearest static context",
        "component_rule": "same-label 10 km / 14 days; inverse-size weight normalized within split/class",
        "cross_split_component_count": 0,
        "test_performance_inspected": False,
        "eo_contract_sha256": file_sha256(EO_CONTRACT),
        "feature_policy_sha256": file_sha256(FEATURE_POLICY),
        "embedding_sha256": file_sha256(EMBEDDINGS),
        "provenance_sha256": file_sha256(PROVENANCE),
    }
    write_json(OUT / "design_summary.json", design_summary)
    atomic_json(DESIGN_FREEZE, {
        "status": "confirmatory_split_frozen_before_modeling",
        "design_summary_sha256": file_sha256(OUT / "design_summary.json"),
        "split_sha256": file_sha256(OUT / "confirmatory_split.csv"),
        "row_hashes": hashes,
        "test_metrics_inspected": False,
    })
    print(json.dumps(design_summary, sort_keys=True, default=str))


def develop() -> None:
    if not DESIGN_FREEZE.exists():
        raise SystemExit("STOP: design must be frozen first")
    if MODEL_FREEZE.exists() or TEST_MARKER.exists() or CONFIG.exists():
        raise SystemExit("STOP: Step 10 models are already frozen/evaluated")
    design_freeze = json.loads(DESIGN_FREEZE.read_text())
    if design_freeze.get("test_metrics_inspected") is not False:
        raise SystemExit("STOP: design TEST isolation gate failed")
    matched = load_matched(include_embeddings=True)
    train = matched[matched.split == "train"].sort_values("source_row_id").reset_index(drop=True)
    validation = matched[matched.split == "validation"].sort_values("source_row_id").reset_index(drop=True)
    if row_hash(train) != design_freeze["row_hashes"]["train"] or row_hash(validation) != design_freeze["row_hashes"]["validation"]:
        raise RuntimeError("Development row hashes changed")
    y_train = train.is_fire.to_numpy(np.int8)
    y_validation = validation.is_fire.to_numpy(np.int8)
    density = train.density_weight.to_numpy(float)
    backend_name, backend_params = backend()
    diagnostic_search = {
        "max_depth": 3, "learning_rate": .04, "min_child_weight": 12,
        "subsample": .8, "colsample_bytree": .8, "reg_alpha": .25,
        "reg_lambda": 12.0, "n_estimators": 800,
    }

    # Geography controls must pass on VALIDATION before A/B development proceeds.
    diagnostic_rows: list[dict[str, Any]] = []
    diagnostic_probabilities: dict[str, np.ndarray] = {}
    diagnostic_configs: dict[str, Any] = {}
    fixed_diagnostic_weight = density * np.where(y_train == 1, 1.0, .25)
    for name, columns, categorical in [
        ("G1_coordinates", ["latitude", "longitude"], False),
        ("G2_static", STATIC, False),
        ("G3_supergroup", ["supergroup"], True),
    ]:
        prep = diagnostic_preprocessor(columns, categorical)
        x_train = np.asarray(prep.fit_transform(train), dtype=np.float32)
        x_validation = np.asarray(prep.transform(validation), dtype=np.float32)
        names = list(prep.get_feature_names_out())
        booster, p_train, p_validation, iteration, parameters = fit_one(
            x_train, y_train, x_validation, y_validation, names,
            diagnostic_search, backend_params, fixed_diagnostic_weight, early_stopping=50,
        )
        threshold = select_f1_threshold(y_validation, p_validation)
        for split, labels, probability in [("train", y_train, p_train), ("validation", y_validation, p_validation)]:
            diagnostic_rows.append({
                "model": name, "split": split, "rows": len(labels),
                **probability_metrics(labels, probability),
                **threshold_metrics(labels, probability, threshold),
            })
        booster_path = MODELS / f"{name}.json"
        prep_path = MODELS / f"{name}_preprocessor.joblib"
        booster.save_model(booster_path)
        joblib.dump(prep, prep_path)
        diagnostic_probabilities[name] = p_validation
        diagnostic_configs[name] = {
            "columns": columns,
            "categorical": categorical,
            "model_path": str(booster_path.relative_to(ROOT)),
            "model_sha256": file_sha256(booster_path),
            "preprocessor_path": str(prep_path.relative_to(ROOT)),
            "preprocessor_sha256": file_sha256(prep_path),
            "features": names,
            "best_iteration": iteration,
            "threshold": threshold,
            "hyperparameters": parameters,
        }
    diagnostics = pd.DataFrame(diagnostic_rows)
    write_frame(OUT / "geography_control_diagnostics.csv", diagnostics)
    validation_geo = diagnostics[diagnostics.split == "validation"]
    maximum_geo_roc = float(validation_geo[validation_geo.model.isin(["G1_coordinates", "G2_static"])].roc_auc.max())
    if maximum_geo_roc > .75:
        write_json(OUT / "geography_control_stop.json", {
            "status": "STOPPED_GEOGRAPHY_CONTROL_FAILED",
            "maximum_validation_coordinate_static_roc_auc": maximum_geo_roc,
            "threshold": .75,
        })
        raise SystemExit("STOP: geography control validation ROC-AUC exceeded 0.75")

    dynamic = dynamic_preprocessor()
    x_train_a = np.asarray(dynamic.fit_transform(train[DYNAMIC]), dtype=np.float32)
    x_validation_a = np.asarray(dynamic.transform(validation[DYNAMIC]), dtype=np.float32)
    names_a = list(dynamic.get_feature_names_out())
    joblib.dump(dynamic, MODELS / "dynamic_preprocessor.joblib")
    x_train_b = np.stack(train.embedding).astype(np.float32)
    x_validation_b = np.stack(validation.embedding).astype(np.float32)
    names_b = [f"prithvi_{index:03d}" for index in range(192)]

    # Very small validation-only sensitivity around the predeclared 0.25 background policy.
    sensitivity_rows: list[dict[str, Any]] = []
    sensitivity_search = trial_grid()[8]
    for factor in BACKGROUND_WEIGHTS:
        weight = density * np.where(y_train == 1, 1.0, factor)
        for name, xt, xv, names in [
            ("A", x_train_a, x_validation_a, names_a),
            ("B", x_train_b, x_validation_b, names_b),
        ]:
            _, _, probability, iteration, _ = fit_one(
                xt, y_train, xv, y_validation, names, sensitivity_search, backend_params, weight,
            )
            metrics = probability_metrics(y_validation, probability)
            sensitivity_rows.append({
                "background_weight": factor, "model": name,
                "validation_pr_auc": metrics["pr_auc"],
                "validation_roc_auc": metrics["roc_auc"],
                "best_iteration": iteration,
            })
    sensitivity = pd.DataFrame(sensitivity_rows)
    mean_scores = sensitivity.groupby("background_weight").validation_pr_auc.mean().sort_values(ascending=False)
    best_score = float(mean_scores.iloc[0])
    selected_background_weight = .25 if best_score - float(mean_scores.loc[.25]) <= .005 else float(mean_scores.index[0])
    write_frame(OUT / "background_weight_sensitivity.csv", sensitivity)
    train_weight = density * np.where(y_train == 1, 1.0, selected_background_weight)

    trial_rows: list[dict[str, Any]] = []
    base_configs: dict[str, Any] = {}
    base_probabilities: dict[str, dict[str, np.ndarray]] = {}
    matrices = {
        "A": (x_train_a, x_validation_a, names_a),
        "B": (x_train_b, x_validation_b, names_b),
    }
    for model, (x_train, x_validation, names) in matrices.items():
        best: tuple[Any, ...] | None = None
        for index, search in enumerate(trial_grid()):
            booster, p_train, p_validation, iteration, parameters = fit_one(
                x_train, y_train, x_validation, y_validation, names, search, backend_params, train_weight,
            )
            validation_metrics = probability_metrics(y_validation, p_validation)
            training_metrics = probability_metrics(y_train, p_train)
            row = {
                "stage": "base_model_tuning", "model": model, "trial": index,
                **search, "best_iteration": iteration,
                "validation_pr_auc": validation_metrics["pr_auc"],
                "validation_roc_auc": validation_metrics["roc_auc"],
                "validation_log_loss": validation_metrics["log_loss"],
                "train_pr_auc": training_metrics["pr_auc"],
                "train_roc_auc": training_metrics["roc_auc"],
            }
            trial_rows.append(row)
            rank = (row["validation_pr_auc"], -row["validation_log_loss"], -index)
            if best is None or rank > best[0]:
                best = (rank, booster, p_train, p_validation, iteration, parameters, search, names)
        if best is None:
            raise RuntimeError(f"No successful trial for {model}")
        _, booster, p_train, p_validation, iteration, parameters, search, names = best
        path = MODELS / f"model_{model}.json"
        booster.save_model(path)
        threshold = select_f1_threshold(y_validation, p_validation)
        base_probabilities[model] = {"train_apparent": p_train, "validation": p_validation}
        base_configs[model] = {
            "model_path": str(path.relative_to(ROOT)),
            "model_sha256": file_sha256(path),
            "feature_names": names,
            "selected_search": search,
            "hyperparameters": parameters,
            "best_iteration": iteration,
            "threshold": threshold,
            "train_metrics": probability_metrics(y_train, p_train),
            "validation_metrics": probability_metrics(y_validation, p_validation),
        }

    # Component-aware OOF TRAIN predictions for leakage-free logit stacking.
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    group = train.component_id.astype(str).to_numpy()
    oof_a = np.full(len(train), np.nan)
    oof_b = np.full(len(train), np.nan)
    fold_id = np.full(len(train), -1)
    for fold, (fit, hold) in enumerate(folds.split(train, y_train, group)):
        fold_id[hold] = fold
        prep = dynamic_preprocessor()
        fit_a = np.asarray(prep.fit_transform(train.loc[fit, DYNAMIC]), dtype=np.float32)
        hold_a = np.asarray(prep.transform(train.loc[hold, DYNAMIC]), dtype=np.float32)
        names_fold_a = list(prep.get_feature_names_out())
        for model, fit_matrix, hold_matrix, names, target in [
            ("A", fit_a, hold_a, names_fold_a, oof_a),
            ("B", x_train_b[fit], x_train_b[hold], names_b, oof_b),
        ]:
            parameters = dict(base_configs[model]["hyperparameters"])
            booster = xgb.train(
                parameters,
                xgb.DMatrix(fit_matrix, label=y_train[fit], weight=train_weight[fit], feature_names=names),
                num_boost_round=int(base_configs[model]["best_iteration"]) + 1,
                verbose_eval=False,
            )
            target[hold] = booster.predict(xgb.DMatrix(hold_matrix, feature_names=names))
    if not np.isfinite(oof_a).all() or not np.isfinite(oof_b).all():
        raise RuntimeError("OOF predictions incomplete")
    write_frame(OUT / "train_oof_predictions.parquet", pd.DataFrame({
        "source_row_id": train.source_row_id,
        "is_fire": y_train,
        "fold": fold_id,
        "component_id": group,
        "p_tabular": oof_a,
        "p_prithvi": oof_b,
    }))

    x_meta = np.column_stack([
        logit(np.clip(oof_a, 1e-6, 1 - 1e-6)),
        logit(np.clip(oof_b, 1e-6, 1 - 1e-6)),
    ])
    validation_meta = np.column_stack([
        logit(np.clip(base_probabilities["A"]["validation"], 1e-6, 1 - 1e-6)),
        logit(np.clip(base_probabilities["B"]["validation"], 1e-6, 1 - 1e-6)),
    ])
    fusion_candidates: list[dict[str, Any]] = []
    fusion_probability: dict[str, np.ndarray] = {}
    stacking_models: dict[str, LogisticRegression] = {}
    for regularization in [.01, .1, 1.0, 10.0, 100.0]:
        model = LogisticRegression(C=regularization, max_iter=5000, random_state=SEED)
        model.fit(x_meta, y_train, sample_weight=train_weight)
        probability = model.predict_proba(validation_meta)[:, 1]
        key = f"stack_C{regularization:g}"
        stacking_models[key] = model
        fusion_probability[key] = probability
        fusion_candidates.append({
            "stage": "fusion_selection", "method": "logit_stacking", "key": key,
            "C": regularization, "alpha": np.nan, "half_width": np.nan, "inside_rule": "",
            **{f"validation_{k}": v for k, v in probability_metrics(y_validation, probability).items()},
        })
    for alpha in np.arange(0, 1.0001, .05):
        probability = alpha * base_probabilities["B"]["validation"] + (1 - alpha) * base_probabilities["A"]["validation"]
        key = f"blend_{alpha:.2f}"
        fusion_probability[key] = probability
        fusion_candidates.append({
            "stage": "fusion_selection", "method": "weighted_blend", "key": key,
            "C": np.nan, "alpha": float(alpha), "half_width": np.nan, "inside_rule": "",
            **{f"validation_{k}": v for k, v in probability_metrics(y_validation, probability).items()},
        })
    for half_width in [.05, .10, .15, .20, .25]:
        uncertain = np.abs(base_probabilities["B"]["validation"] - .5) <= half_width
        for inside_rule in ["use_A", "mean_AB"]:
            probability = base_probabilities["B"]["validation"].copy()
            probability[uncertain] = (
                base_probabilities["A"]["validation"][uncertain]
                if inside_rule == "use_A"
                else .5 * (
                    base_probabilities["A"]["validation"][uncertain]
                    + base_probabilities["B"]["validation"][uncertain]
                )
            )
            key = f"cascade_{half_width:.2f}_{inside_rule}"
            fusion_probability[key] = probability
            fusion_candidates.append({
                "stage": "fusion_selection", "method": "confidence_cascade", "key": key,
                "C": np.nan, "alpha": np.nan, "half_width": half_width, "inside_rule": inside_rule,
                "validation_routed_fraction": float(uncertain.mean()),
                **{f"validation_{k}": v for k, v in probability_metrics(y_validation, probability).items()},
            })
    fusion_frame = pd.DataFrame(fusion_candidates)
    method_preference = {"logit_stacking": 0, "weighted_blend": 1, "confidence_cascade": 2}
    fusion_frame["preference"] = fusion_frame.method.map(method_preference)
    selected = fusion_frame.sort_values(
        ["validation_pr_auc", "validation_log_loss", "preference", "key"],
        ascending=[False, True, True, True],
    ).iloc[0]
    selected_key = str(selected.key)
    selected_probability = fusion_probability[selected_key]
    selected_fusion: dict[str, Any] = {
        "method": str(selected.method),
        "key": selected_key,
        "threshold": select_f1_threshold(y_validation, selected_probability),
        "validation_metrics": probability_metrics(y_validation, selected_probability),
    }
    if selected.method == "logit_stacking":
        path = MODELS / "late_fusion.joblib"
        joblib.dump(stacking_models[selected_key], path)
        selected_fusion.update({"C": float(selected.C), "model_path": str(path.relative_to(ROOT)), "model_sha256": file_sha256(path)})
    elif selected.method == "weighted_blend":
        selected_fusion["alpha"] = float(selected.alpha)
    else:
        selected_fusion.update({"half_width": float(selected.half_width), "inside_rule": str(selected.inside_rule), "validation_routed_fraction": float(selected.validation_routed_fraction)})
    write_frame(OUT / "fusion_validation_trials.csv", fusion_frame.drop(columns="preference"))

    # Permutation controls use the already-selected frozen A/B configurations.
    rng = np.random.default_rng(SEED + 101)
    permuted = rng.permutation(y_train)
    permutation_probabilities: dict[str, np.ndarray] = {}
    permutation_configs: dict[str, Any] = {}
    permuted_weight = density * np.where(permuted == 1, 1.0, selected_background_weight)
    for model, (x_train, x_validation, names) in matrices.items():
        parameters = dict(base_configs[model]["hyperparameters"])
        booster = xgb.train(
            parameters,
            xgb.DMatrix(x_train, label=permuted, weight=permuted_weight, feature_names=names),
            num_boost_round=int(base_configs[model]["best_iteration"]) + 1,
            verbose_eval=False,
        )
        probability = booster.predict(xgb.DMatrix(x_validation, feature_names=names))
        path = MODELS / f"permutation_{model}.json"
        booster.save_model(path)
        permutation_probabilities[model] = probability
        permutation_configs[model] = {
            "model_path": str(path.relative_to(ROOT)), "model_sha256": file_sha256(path),
            "validation_metrics": probability_metrics(y_validation, probability),
        }

    validation_predictions = validation[[
        "source_row_id", "is_fire", "split", "stratum", "supergroup", "component_id",
    ]].copy()
    validation_predictions["prob_G"] = diagnostic_probabilities["G1_coordinates"]
    validation_predictions["prob_A"] = base_probabilities["A"]["validation"]
    validation_predictions["prob_B"] = base_probabilities["B"]["validation"]
    validation_predictions["prob_C"] = selected_probability
    validation_predictions["prob_perm_A"] = permutation_probabilities["A"]
    validation_predictions["prob_perm_B"] = permutation_probabilities["B"]
    write_frame(OUT / "validation_predictions.parquet", validation_predictions)
    write_frame(OUT / "model_trials.csv", pd.DataFrame(trial_rows))

    risk_thresholds = np.quantile(selected_probability, [.2, .4, .6, .8]).tolist()
    config = {
        "status": "frozen_before_confirmatory_test",
        "test_metrics_opened": False,
        "random_seed": SEED,
        "hypotheses": {
            "H1": "Prithvi B > geography/static shortcut baseline",
            "H2": "Prithvi B provides useful discrimination after geographic control",
            "H3": "Late fusion C improves over dynamic tabular A",
            "H4": "Late fusion C may improve over Prithvi B if modalities contain complementary signal",
            "primary": "C vs A",
            "secondary": ["B vs A", "C vs B"],
        },
        "training_backend": backend_name,
        "python_version": platform.python_version(),
        "xgboost_version": xgb.__version__,
        "selection_metric": "VALIDATION PR-AUC",
        "equal_trial_count_per_base_model": len(trial_grid()),
        "early_stopping_rounds": 75,
        "background_weight": selected_background_weight,
        "background_weight_sensitivity": BACKGROUND_WEIGHTS,
        "density_component_rule": {"distance_km": 10, "days": 14, "same_label": True},
        "dynamic_features": DYNAMIC,
        "static_features_excluded_from_A": STATIC + ["spatial_group", "station", "stratum", "supergroup"],
        "weather_features_used": [],
        "weather_exclusion": "All weather/environmental fields remain UNCERTAIN_TIMING in feature_policy.yaml",
        "dynamic_preprocessor_path": "artifacts/step10/models/dynamic_preprocessor.joblib",
        "dynamic_preprocessor_sha256": file_sha256(MODELS / "dynamic_preprocessor.joblib"),
        "base_models": base_configs,
        "diagnostic_models": diagnostic_configs,
        "fusion": selected_fusion,
        "thresholds": {
            "G": diagnostic_configs["G1_coordinates"]["threshold"],
            "A": base_configs["A"]["threshold"],
            "B": base_configs["B"]["threshold"],
            "C": selected_fusion["threshold"],
        },
        "risk_bands": {"source": "frozen C score", "labels": RISK_BANDS, "cutoffs": risk_thresholds},
        "bootstrap": {"method": "paired spatiotemporal-component bootstrap", "replicates": 2000, "confidence_level": .95, "seed": SEED + 303},
        "permutation": {"seed": SEED + 101, "models": permutation_configs},
        "geography_control": {"maximum_validation_coordinate_static_roc_auc": maximum_geo_roc, "pass_threshold": .75, "passed": True},
        "row_hashes": design_freeze["row_hashes"],
        "design_freeze_sha256": file_sha256(DESIGN_FREEZE),
        "split_sha256": file_sha256(OUT / "confirmatory_split.csv"),
        "eo_contract_sha256": file_sha256(EO_CONTRACT),
        "feature_policy_sha256": file_sha256(FEATURE_POLICY),
        "embedding_sha256": file_sha256(EMBEDDINGS),
        "provenance_sha256": file_sha256(PROVENANCE),
    }
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    temporary = CONFIG.with_suffix(CONFIG.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    temporary.replace(CONFIG)
    atomic_json(MODEL_FREEZE, {
        "status": "frozen_before_confirmatory_test",
        "config_sha256": file_sha256(CONFIG),
        "test_evaluated": False,
        "test_metrics_inspected": False,
    })
    print(json.dumps({
        "status": "frozen_before_confirmatory_test",
        "geography_control_max_validation_roc": maximum_geo_roc,
        "selected_background_weight": selected_background_weight,
        "selected_fusion": selected_fusion,
        "validation_A": base_configs["A"]["validation_metrics"],
        "validation_B": base_configs["B"]["validation_metrics"],
    }, sort_keys=True))


def fusion_predict(config: dict[str, Any], p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    fusion = config["fusion"]
    if fusion["method"] == "logit_stacking":
        model = joblib.load(ROOT / fusion["model_path"])
        matrix = np.column_stack([
            logit(np.clip(p_a, 1e-6, 1 - 1e-6)),
            logit(np.clip(p_b, 1e-6, 1 - 1e-6)),
        ])
        return model.predict_proba(matrix)[:, 1]
    if fusion["method"] == "weighted_blend":
        alpha = float(fusion["alpha"])
        return alpha * p_b + (1 - alpha) * p_a
    probability = p_b.copy()
    uncertain = np.abs(p_b - .5) <= float(fusion["half_width"])
    probability[uncertain] = p_a[uncertain] if fusion["inside_rule"] == "use_A" else .5 * (p_a[uncertain] + p_b[uncertain])
    return probability


def timing_audit(test: pd.DataFrame) -> dict[str, Any]:
    provenance = pd.read_parquet(PROVENANCE)
    provenance = provenance[provenance.source_row_id.isin(set(test.source_row_id.astype(int)))].copy()
    provenance["acquisition_date"] = pd.to_datetime(provenance.acquisition_date)
    target = test.set_index("source_row_id").target_date
    failures: list[str] = []
    all_days: list[int] = []
    for source_row_id, frames in provenance.groupby("source_row_id", sort=True):
        frames = frames.sort_values(["acquisition_date", "frame_index"])
        dates = frames.acquisition_date.dt.normalize().to_numpy(dtype="datetime64[D]")
        target_date = pd.Timestamp(target.loc[int(source_row_id)]).normalize()
        days = (target_date.to_datetime64().astype("datetime64[D]") - dates).astype(int)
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
    result = {
        "rows": len(test), "frames": len(provenance), "failures": len(failures),
        "failure_examples": failures[:20],
        "days_before_target_min": int(np.min(all_days)),
        "days_before_target_median": float(np.median(all_days)),
        "days_before_target_max": int(np.max(all_days)),
        "passed": len(failures) == 0,
    }
    write_json(OUT / "eo_timing_audit.json", result)
    return result


def duplicate_audit(cohort: pd.DataFrame) -> dict[str, Any]:
    exact_id = int(cohort.groupby("source_row_id").split.nunique().gt(1).sum())
    exact_coordinate_date = int(cohort.groupby(["latitude", "longitude", "target_date"]).split.nunique().gt(1).sum())
    component_overlap = int(cohort.groupby("component_id").split.nunique().gt(1).sum())
    provenance = pd.read_parquet(PROVENANCE, columns=["source_row_id", "frame_index", "product_id"])
    provenance = provenance[provenance.source_row_id.isin(set(cohort.source_row_id.astype(int)))]
    sequence = provenance.sort_values(["source_row_id", "frame_index"]).groupby("source_row_id").product_id.agg(tuple)
    lookup = cohort.set_index("source_row_id").split
    sequence_frame = pd.DataFrame({"sequence": sequence, "split": lookup.loc[sequence.index].to_numpy()})
    sequence_overlap = int(sequence_frame.groupby("sequence").split.nunique().gt(1).sum())
    result = {
        "exact_source_row_duplicates_across_splits": exact_id,
        "exact_coordinate_date_duplicates_across_splits": exact_coordinate_date,
        "spatiotemporal_components_across_splits": component_overlap,
        "identical_t4_product_sequences_across_splits": sequence_overlap,
        "passed": exact_id == 0 and exact_coordinate_date == 0 and component_overlap == 0 and sequence_overlap == 0,
    }
    write_json(OUT / "duplicate_component_audit.json", result)
    return result


def component_bootstrap(predictions: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = sorted(predictions.component_id.astype(str).unique())
    parts = {group: predictions[predictions.component_id.astype(str) == group] for group in groups}
    rng = np.random.default_rng(int(config["bootstrap"]["seed"]))
    records: list[dict[str, Any]] = []
    for replicate in range(int(config["bootstrap"]["replicates"])):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        boot = pd.concat([parts[group] for group in sampled], ignore_index=True)
        labels = boot.is_fire.to_numpy(np.int8)
        if len(np.unique(labels)) < 2:
            continue
        for model in ["G", "A", "B", "C"]:
            metrics = probability_metrics(labels, boot[f"prob_{model}"].to_numpy(float))
            records.append({"replicate": replicate, "model": model, "pr_auc": metrics["pr_auc"], "roc_auc": metrics["roc_auc"]})
    distribution = pd.DataFrame(records)
    observed = {
        model: probability_metrics(predictions.is_fire.to_numpy(np.int8), predictions[f"prob_{model}"].to_numpy(float))
        for model in ["G", "A", "B", "C"]
    }
    rows: list[dict[str, Any]] = []
    for metric in ["pr_auc", "roc_auc"]:
        pivot = distribution.pivot(index="replicate", columns="model", values=metric).dropna()
        for model in ["G", "A", "B", "C"]:
            values = pivot[model].to_numpy(float)
            rows.append({
                "metric": metric, "comparison": model, "estimate_type": "model",
                "observed": observed[model][metric], "ci_lower": float(np.quantile(values, .025)),
                "ci_upper": float(np.quantile(values, .975)), "valid_replicates": len(values),
                "bootstrap_groups": len(groups),
            })
        for left, right in [("B", "A"), ("C", "A"), ("C", "B"), ("B", "G"), ("C", "G")]:
            values = (pivot[left] - pivot[right]).to_numpy(float)
            rows.append({
                "metric": metric, "comparison": f"{left}-{right}", "estimate_type": "paired_difference",
                "observed": observed[left][metric] - observed[right][metric],
                "ci_lower": float(np.quantile(values, .025)), "ci_upper": float(np.quantile(values, .975)),
                "valid_replicates": len(values), "bootstrap_groups": len(groups),
            })
    return pd.DataFrame(rows), distribution


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total == 0:
        return float("nan"), float("nan")
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return center - half, center + half


def make_figures(predictions: pd.DataFrame, metrics: pd.DataFrame, paired: pd.DataFrame, risk: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    y = predictions.is_fire.to_numpy(np.int8)
    colors = {"G": "#777777", "A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"}
    fig, axis = plt.subplots(figsize=(6.5, 4.8))
    axis.bar(["Before control\n(exploratory)", "After control\n(confirmatory G)"], [0.895315, float(metrics.loc["G", "roc_auc"])], color=["#b2182b", "#2166ac"])
    axis.axhline(.5, color="black", linestyle="--", linewidth=1)
    axis.set_ylim(0, 1); axis.set_ylabel("ROC-AUC"); axis.set_title("Geographic shortcut before vs after control")
    fig.tight_layout(); fig.savefig(FIGURES / "geography_before_after.png", dpi=200); plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.5, 4.8))
    for model in ["G", "A", "B", "C"]:
        precision, recall, _ = precision_recall_curve(y, predictions[f"prob_{model}"])
        axis.plot(recall, precision, color=colors[model], label=f"{model} (AP={metrics.loc[model, 'pr_auc']:.3f})")
    axis.set(xlabel="Recall", ylabel="Precision", title="Confirmatory precision–recall curves")
    axis.legend(); axis.grid(alpha=.25); fig.tight_layout(); fig.savefig(FIGURES / "confirmatory_pr_curves.png", dpi=200); plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.5, 4.8))
    for model in ["G", "A", "B", "C"]:
        fpr, tpr, _ = roc_curve(y, predictions[f"prob_{model}"])
        axis.plot(fpr, tpr, color=colors[model], label=f"{model} (AUC={metrics.loc[model, 'roc_auc']:.3f})")
    axis.plot([0, 1], [0, 1], "--", color="black", linewidth=1)
    axis.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Confirmatory ROC curves")
    axis.legend(); axis.grid(alpha=.25); fig.tight_layout(); fig.savefig(FIGURES / "confirmatory_roc_curves.png", dpi=200); plt.close(fig)

    ci = paired[(paired.metric == "pr_auc") & (paired.estimate_type == "model")].set_index("comparison")
    models = ["A", "B", "C"]
    values = [float(ci.loc[model, "observed"]) for model in models]
    errors = [
        [values[index] - float(ci.loc[model, "ci_lower"]) for index, model in enumerate(models)],
        [float(ci.loc[model, "ci_upper"]) - values[index] for index, model in enumerate(models)],
    ]
    fig, axis = plt.subplots(figsize=(6.5, 4.8))
    axis.bar(models, values, yerr=errors, capsize=5, color=[colors[model] for model in models])
    axis.set(ylabel="PR-AUC", title="Confirmatory PR-AUC with component-bootstrap 95% CI")
    axis.grid(axis="y", alpha=.25); fig.tight_layout(); fig.savefig(FIGURES / "confirmatory_pr_auc_ci.png", dpi=200); plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.5, 4.8))
    axis.errorbar(np.arange(len(risk)), risk.observed_fire_fraction, yerr=[risk.observed_fire_fraction - risk.ci_lower, risk.ci_upper - risk.observed_fire_fraction], marker="o", capsize=4)
    axis.set_xticks(np.arange(len(risk)), risk.risk_band, rotation=20)
    axis.set(ylabel="Observed fire fraction", title="Confirmatory relative risk-score bands")
    axis.grid(axis="y", alpha=.25); fig.tight_layout(); fig.savefig(FIGURES / "risk_bands.png", dpi=200); plt.close(fig)


def evaluate() -> None:
    if TEST_MARKER.exists():
        raise SystemExit("STOP: confirmatory TEST was already opened")
    if not CONFIG.exists() or not MODEL_FREEZE.exists():
        raise SystemExit("STOP: frozen Step 10 configuration is missing")
    config = yaml.safe_load(CONFIG.read_text())
    freeze = json.loads(MODEL_FREEZE.read_text())
    expected = {
        "status": "frozen_before_confirmatory_test",
        "config_sha256": file_sha256(CONFIG),
        "test_evaluated": False,
        "test_metrics_inspected": False,
    }
    if freeze != expected or config.get("status") != "frozen_before_confirmatory_test" or config.get("test_metrics_opened") is not False:
        raise SystemExit("STOP: model/config hash gate failed")
    if file_sha256(EO_CONTRACT) != config["eo_contract_sha256"] or file_sha256(FEATURE_POLICY) != config["feature_policy_sha256"]:
        raise SystemExit("STOP: scientific contract hash changed")
    cohort = load_matched(include_embeddings=False)
    if {split: row_hash(part) for split, part in cohort.groupby("split")} != config["row_hashes"]:
        raise RuntimeError("Frozen cohort row hash changed")
    duplicate_result = duplicate_audit(cohort)
    test = cohort[cohort.split == "test"].sort_values("source_row_id").reset_index(drop=True)
    timing_result = timing_audit(test)
    if not duplicate_result["passed"] or not timing_result["passed"]:
        raise SystemExit("STOP: confirmatory duplicate/component or EO timing audit failed")
    test = test.merge(load_embeddings(EMBEDDINGS, test.source_row_id), on="source_row_id", validate="one_to_one")
    y = test.is_fire.to_numpy(np.int8)

    dynamic = joblib.load(ROOT / config["dynamic_preprocessor_path"])
    x_a = np.asarray(dynamic.transform(test[DYNAMIC]), dtype=np.float32)
    x_b = np.stack(test.embedding).astype(np.float32)
    matrices = {"A": x_a, "B": x_b}
    probability: dict[str, np.ndarray] = {}
    for model in ["A", "B"]:
        definition = config["base_models"][model]
        path = ROOT / definition["model_path"]
        if file_sha256(path) != definition["model_sha256"]:
            raise RuntimeError(f"Frozen Model {model} changed")
        booster = xgb.Booster(); booster.load_model(path)
        probability[model] = booster.predict(
            xgb.DMatrix(matrices[model], feature_names=definition["feature_names"]),
            iteration_range=(0, int(definition["best_iteration"]) + 1),
        )
    probability["C"] = fusion_predict(config, probability["A"], probability["B"])
    diagnostic_test: dict[str, np.ndarray] = {}
    for name, definition in config["diagnostic_models"].items():
        prep = joblib.load(ROOT / definition["preprocessor_path"])
        booster = xgb.Booster(); booster.load_model(ROOT / definition["model_path"])
        matrix = np.asarray(prep.transform(test), dtype=np.float32)
        diagnostic_test[name] = booster.predict(
            xgb.DMatrix(matrix, feature_names=definition["features"]),
            iteration_range=(0, int(definition["best_iteration"]) + 1),
        )
    probability["G"] = diagnostic_test["G1_coordinates"]

    permutation_test: dict[str, np.ndarray] = {}
    for model in ["A", "B"]:
        definition = config["permutation"]["models"][model]
        path = ROOT / definition["model_path"]
        if file_sha256(path) != definition["model_sha256"]:
            raise RuntimeError("Permutation model changed")
        booster = xgb.Booster(); booster.load_model(path)
        permutation_test[model] = booster.predict(xgb.DMatrix(matrices[model], feature_names=config["base_models"][model]["feature_names"]))

    predictions = test[[
        "source_row_id", "is_fire", "split", "target_date", "stratum", "supergroup", "component_id",
    ]].copy()
    for model in ["G", "A", "B", "C"]:
        predictions[f"prob_{model}"] = probability[model]
        threshold = float(config["thresholds"][model])
        predictions[f"pred_{model}"] = (probability[model] >= threshold).astype(np.int8)
    predictions["prob_perm_A"] = permutation_test["A"]
    predictions["prob_perm_B"] = permutation_test["B"]
    write_frame(OUT / "confirmatory_test_predictions.parquet", predictions)

    metric_rows: list[dict[str, Any]] = []
    for model in ["G", "A", "B", "C"]:
        metric_rows.append({
            "model": model, "rows": len(y), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
            "prevalence": float(y.mean()),
            **probability_metrics(y, probability[model]),
            **threshold_metrics(y, probability[model], float(config["thresholds"][model])),
        })
    for model in ["A", "B"]:
        metric_rows.append({
            "model": f"PERMUTATION_{model}", "rows": len(y), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
            "prevalence": float(y.mean()),
            **probability_metrics(y, permutation_test[model]),
            **threshold_metrics(y, permutation_test[model], .5),
        })
    metrics = pd.DataFrame(metric_rows).set_index("model")
    write_frame(OUT / "test_metrics.csv", metrics.reset_index())

    paired, distribution = component_bootstrap(predictions, config)
    write_frame(OUT / "paired_bootstrap.csv", paired)
    write_frame(OUT / "paired_bootstrap_distribution.parquet", distribution)

    stratum_rows: list[dict[str, Any]] = []
    for grouping in ["stratum", "supergroup"]:
        for value, part in predictions.groupby(grouping, sort=True):
            stable = len(part) >= 100 and int(part.is_fire.sum()) >= 20 and int((part.is_fire == 0).sum()) >= 20
            for model in ["G", "A", "B", "C"]:
                stratum_rows.append({
                    "grouping": grouping, "group": value, "model": model,
                    "rows": len(part), "positives": int(part.is_fire.sum()), "prevalence": float(part.is_fire.mean()),
                    "warning": "" if stable else "unstable_small_or_single_class",
                    **safe_metrics(part.is_fire.to_numpy(np.int8), part[f"prob_{model}"].to_numpy(float)),
                })
    write_frame(OUT / "stratum_metrics.csv", pd.DataFrame(stratum_rows))

    cutoffs = [-np.inf, *config["risk_bands"]["cutoffs"], np.inf]
    risk_assignment = pd.cut(predictions.prob_C, bins=cutoffs, labels=RISK_BANDS, include_lowest=True, ordered=True)
    risk_rows: list[dict[str, Any]] = []
    risk_scored = predictions.assign(risk_band=risk_assignment)
    for band in RISK_BANDS:
        part = risk_scored[risk_scored.risk_band == band]
        positives = int(part.is_fire.sum())
        lower, upper = wilson_interval(positives, len(part))
        risk_rows.append({
            "risk_band": band, "rows": len(part), "positives": positives,
            "observed_fire_fraction": float(part.is_fire.mean()) if len(part) else float("nan"),
            "mean_score": float(part.prob_C.mean()) if len(part) else float("nan"),
            "ci_lower": lower, "ci_upper": upper,
        })
    risk = pd.DataFrame(risk_rows)
    monotonic = bool(np.all(np.diff(risk.observed_fire_fraction.to_numpy(float)) >= 0))
    risk["monotonic_non_decreasing"] = monotonic
    write_frame(OUT / "risk_bands.csv", risk)

    calibration = pd.concat([
        calibration_bins(y, probability[model], bins=10).assign(model=model)
        for model in ["G", "A", "B", "C"]
    ], ignore_index=True)
    write_frame(OUT / "calibration.csv", calibration)
    make_figures(predictions, metrics, paired, risk)

    paired_index = paired[paired.estimate_type == "paired_difference"].set_index(["comparison", "metric"])
    geography_roc = float(metrics.loc["G", "roc_auc"])
    best_predictive_roc = max(float(metrics.loc[model, "roc_auc"]) for model in ["A", "B", "C"])
    if geography_roc <= .60 and best_predictive_roc > geography_roc + .03:
        geographic_verdict = "GEOGRAPHIC SHORTCUT CONTROL PASSED — DYNAMIC/EO SIGNAL REMAINS"
    elif geography_roc < .75 and best_predictive_roc > geography_roc:
        geographic_verdict = "GEOGRAPHIC SHORTCUT REDUCED — RESIDUAL BIAS POSSIBLE"
    else:
        geographic_verdict = "GEOGRAPHIC SHORTCUT CONTROL INADEQUATE"
    c_a = float(metrics.loc["C", "pr_auc"] - metrics.loc["A", "pr_auc"])
    b_a = float(metrics.loc["B", "pr_auc"] - metrics.loc["A", "pr_auc"])
    c_b = float(metrics.loc["C", "pr_auc"] - metrics.loc["B", "pr_auc"])
    ca_ci = paired_index.loc[("C-A", "pr_auc")]
    ba_ci = paired_index.loc[("B-A", "pr_auc")]
    cb_ci = paired_index.loc[("C-B", "pr_auc")]
    if c_a > 0 and float(ca_ci.ci_lower) > 0 and c_b > 0 and float(cb_ci.ci_lower) > 0:
        scientific_verdict = "D. LATE FUSION ADDS COMPLEMENTARY SIGNAL"
    elif b_a > 0 and float(ba_ci.ci_lower) > 0:
        scientific_verdict = "C. PRITHVI ADDS EO SIGNAL"
    elif (
        float(metrics.loc["A", "roc_auc"]) > geography_roc + .03
        and float(metrics.loc["A", "pr_auc"]) > float(metrics.loc["G", "pr_auc"])
    ):
        scientific_verdict = "B. DYNAMIC TABULAR SIGNAL ONLY"
    else:
        scientific_verdict = "A. NO SIGNAL AFTER GEOGRAPHIC CONTROL"

    summary = {
        "status": "complete",
        "local_only": True,
        "new_eo_retrieval": False,
        "split_counts": {split: int((cohort.split == split).sum()) for split in ["train", "validation", "test"]},
        "test_supergroups": int(test.supergroup.nunique()),
        "test_rows": len(test), "test_positives": int(y.sum()), "test_negatives": int((y == 0).sum()), "test_prevalence": float(y.mean()),
        "metrics": {model: metrics.loc[model].to_dict() for model in ["G", "A", "B", "C"]},
        "paired": paired[paired.estimate_type == "paired_difference"].to_dict("records"),
        "risk_band_rates": dict(zip(risk.risk_band, risk.observed_fire_fraction)),
        "risk_bands_monotonic": monotonic,
        "permutation": {model: metrics.loc[f"PERMUTATION_{model}"].to_dict() for model in ["A", "B"]},
        "timing_audit": timing_result,
        "duplicate_audit": duplicate_result,
        "geographic_shortcut_verdict": geographic_verdict,
        "scientific_verdict": scientific_verdict,
        "config_sha256": file_sha256(CONFIG),
        "contains_credentials": False,
        "contains_signed_urls": False,
    }
    write_json(OUT / "result_summary.json", summary)

    report = f"""# Step 10 — Full 2020+ confirmatory A/B/C benchmark

This was an entirely local analysis. No EO service was contacted and no embedding was regenerated. The entire prior 19,117-row exploratory EO cohort was excluded.

The frozen geography-controlled matched cohort contained {summary['split_counts']['train']:,} TRAIN, {summary['split_counts']['validation']:,} VALIDATION, and {summary['split_counts']['test']:,} TEST rows. TEST used {summary['test_supergroups']} geographically held-out 1.5-degree supergroups and 2021–2022 observations after a temporal embargo. One-to-one fire/background matching used TRAIN-derived sea-distance quartiles, year/month or season, and static-context distance. Same-label 10 km/14-day components were inverse-size weighted during fitting; no component crossed a split.

VALIDATION geography diagnostics passed before A/B development. The final TEST coordinate-only G PR/ROC was {metrics.loc['G','pr_auc']:.6f}/{metrics.loc['G','roc_auc']:.6f}. Dynamic A was {metrics.loc['A','pr_auc']:.6f}/{metrics.loc['A','roc_auc']:.6f}; frozen Prithvi B was {metrics.loc['B','pr_auc']:.6f}/{metrics.loc['B','roc_auc']:.6f}; validation-selected late fusion C was {metrics.loc['C','pr_auc']:.6f}/{metrics.loc['C','roc_auc']:.6f}. The fusion method was `{config['fusion']['method']}` and all choices were hashed before TEST was evaluated once.

Paired component bootstrap B−A PR-AUC was {ba_ci.observed:.6f} (95% CI {ba_ci.ci_lower:.6f}, {ba_ci.ci_upper:.6f}); C−A was {ca_ci.observed:.6f} ({ca_ci.ci_lower:.6f}, {ca_ci.ci_upper:.6f}); C−B was {cb_ci.observed:.6f} ({cb_ci.ci_lower:.6f}, {cb_ci.ci_upper:.6f}).

The EO timing audit passed for all {timing_result['rows']:,} TEST rows: every sequence had four unique acquisitions in [D−90,D), no D/post-D imagery, and at least five-day spacing. Label-permutation controls were A PR/ROC {metrics.loc['PERMUTATION_A','pr_auc']:.6f}/{metrics.loc['PERMUTATION_A','roc_auc']:.6f} and B {metrics.loc['PERMUTATION_B','pr_auc']:.6f}/{metrics.loc['PERMUTATION_B','roc_auc']:.6f}.

Risk-score bands are descriptive relative wildfire susceptibility bands in an artificial matched cohort, not calibrated population probabilities. Fire fractions from Very Low through Very High were {', '.join(f'{value:.3f}' for value in risk.observed_fire_fraction)}; monotonic={monotonic}.

Geographic-shortcut verdict: **{geographic_verdict}**.

Scientific verdict: **{scientific_verdict}**.
"""
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/step10_confirmatory_2020plus_benchmark.md").write_text(report)
    written = [
        OUT / "confirmatory_split.csv", OUT / "geography_control_diagnostics.csv", OUT / "matched_cohort.csv",
        OUT / "model_trials.csv", OUT / "validation_predictions.parquet", OUT / "confirmatory_test_predictions.parquet",
        OUT / "paired_bootstrap.csv", OUT / "stratum_metrics.csv", OUT / "risk_bands.csv", OUT / "calibration.csv",
        OUT / "result_summary.json", ROOT / "reports/step10_confirmatory_2020plus_benchmark.md",
    ]
    atomic_json(TEST_MARKER, {
        "status": "confirmatory_test_evaluated_exactly_once",
        "config_sha256": file_sha256(CONFIG),
        "test_row_hash": row_hash(test),
        "test_rows": len(test),
        "artifacts": {str(path.relative_to(ROOT)): file_sha256(path) for path in written},
    })
    print(json.dumps(summary, sort_keys=True, default=str))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["design", "develop", "evaluate"], required=True)
    args = parser.parse_args()
    {"design": design, "develop": develop, "evaluate": evaluate}[args.phase]()


if __name__ == "__main__":
    main()
