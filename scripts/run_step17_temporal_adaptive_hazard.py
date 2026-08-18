#!/usr/bin/env python3
"""Step 17 past-only temporal adaptation for the frozen Prithvi residual."""

from __future__ import annotations

import argparse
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
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_step10_confirmatory as s10  # noqa: E402
import run_step14_residual_hazard as s14  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import calibration_bins, file_sha256  # noqa: E402


OUT = ROOT / "artifacts" / "step17"
MODELS = OUT / "models"
FIGURES = OUT / "figures"
CONFIG = ROOT / "configs" / "step17_temporal_adaptive_hazard_frozen.yaml"
FREEZE = OUT / "model_freeze.json"
MARKER = OUT / "final_2022_opened_once.json"
REPORT = ROOT / "reports" / "step17_temporal_adaptive_hazard.md"
STEP15_CONFIG = ROOT / "configs" / "step15_hierarchical_hazard_frozen.yaml"
STEP15 = ROOT / "artifacts" / "step15"
MANIFEST = STEP15 / "backtest_manifest.csv"
EMBEDDINGS = ROOT / "artifacts" / "step9" / "v2_full_embeddings.parquet"
SEED = 20260825
BACKGROUND_WEIGHT = 0.75
HALF_LIVES: dict[str, int | None] = {"none": None, "365d": 365, "180d": 180, "90d": 90}
GATE_PENALTIES = [0.1, 1.0, 10.0]
CALIBRATORS = ["none", "global_platt", "tier_platt", "isotonic"]
TIERS = ["Very Low", "Low", "Moderate", "High", "Very High"]
BOOTSTRAPS = 2000
PERMUTATIONS = 20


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


def sha_text(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def row_hash(frame: pd.DataFrame) -> str:
    return hashlib.sha256("\n".join(map(str, frame.source_row_id.sort_values().astype(int))).encode()).hexdigest()


def metric(y: np.ndarray, probability: np.ndarray, weight: np.ndarray | None = None) -> dict[str, float]:
    y = np.asarray(y, dtype=np.int8)
    p = np.clip(np.asarray(probability, dtype=float), 1e-8, 1 - 1e-8)
    result = {
        "log_loss": float(log_loss(y, p, labels=[0, 1], sample_weight=weight)),
        "brier_score": float(np.average((p - y) ** 2, weights=weight)),
        "pr_auc": np.nan,
        "roc_auc": np.nan,
    }
    if np.unique(y).size == 2:
        result["pr_auc"] = float(average_precision_score(y, p, sample_weight=weight))
        result["roc_auc"] = float(roc_auc_score(y, p, sample_weight=weight))
    return result


def calibration_summary(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    bins = calibration_bins(y, p, 10)
    valid = bins.loc[bins["count"] > 0]
    ece = float((valid["count"] * (valid.mean_probability - valid.observed_rate).abs()).sum() / valid["count"].sum())
    if np.unique(y).size < 2:
        return {"ece": ece, "calibration_intercept": np.nan, "calibration_slope": np.nan}
    model = LogisticRegression(C=1e6, max_iter=3000).fit(s14.clipped_logit(p).reshape(-1, 1), y)
    return {"ece": ece, "calibration_intercept": float(model.intercept_[0]), "calibration_slope": float(model.coef_[0, 0])}


def tier_codes(probability: np.ndarray, cutoffs: list[float]) -> np.ndarray:
    return np.searchsorted(np.asarray(cutoffs, dtype=float), np.asarray(probability, dtype=float), side="right")


def load_base(include_2022: bool) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    config = yaml.safe_load(STEP15_CONFIG.read_text())
    manifest = pd.read_csv(
        MANIFEST,
        usecols=["source_row_id", "step15_role", "target_date", "year", "is_fire", "component_id", "component_weight"],
    )
    manifest.target_date = pd.to_datetime(manifest.target_date)
    train = pd.read_parquet(STEP15 / "residual_oof_predictions.parquet").rename(columns={"r_E": "raw_eo", "p_GE_offset": "p_GE0"})
    train = train[["source_row_id", "p_G", "logit_G", "raw_eo", "p_GE0"]]
    validation = pd.read_parquet(STEP15 / "validation_predictions.parquet").rename(columns={"r_E": "raw_eo", "p_GE_offset": "p_GE0"})
    validation = validation[["source_row_id", "p_G", "raw_eo", "p_GE0"]]
    validation["logit_G"] = s14.clipped_logit(validation.p_G)
    test = pd.read_parquet(
        STEP15 / "temporal_backtest_predictions.parquet",
        columns=["source_row_id", "year", "p_G", "logit_G", "eo_residual", "p_GE"],
        filters=None if include_2022 else [("year", "=", 2021)],
    ).rename(columns={"eo_residual": "raw_eo", "p_GE": "p_GE0"})
    prediction = pd.concat([train, validation, test.drop(columns=["year"])], ignore_index=True)
    frame = manifest.merge(prediction, on="source_row_id", validate="one_to_one")
    if not include_2022:
        frame = frame.loc[frame.year < 2022].copy()
    frame["susceptibility_tier"] = pd.Categorical.from_codes(
        tier_codes(frame.p_G, config["susceptibility_tier_cutoffs"]), TIERS, ordered=True
    ).astype(str)
    embedding_table = pd.read_parquet(EMBEDDINGS, columns=["source_row_id", "t4_embedding"])
    embedding_table = embedding_table.loc[embedding_table.source_row_id.isin(set(frame.source_row_id.astype(int)))]
    frame = frame.merge(embedding_table, on="source_row_id", validate="one_to_one").sort_values("source_row_id").reset_index(drop=True)
    embedding = np.stack(frame.t4_embedding).astype(np.float32)
    frame = frame.drop(columns="t4_embedding")
    return frame, embedding, config


def block_table(frame: pd.DataFrame, year: int) -> list[tuple[str, pd.Timestamp, np.ndarray]]:
    selected = frame.loc[frame.year == year]
    periods = selected.target_date.dt.to_period("M")
    blocks = []
    for period in sorted(periods.unique()):
        indices = selected.index[periods == period].to_numpy()
        blocks.append((str(period), period.start_time, indices))
    return blocks


def fit_residual_predictions(
    frame: pd.DataFrame,
    embedding: np.ndarray,
    blocks: list[tuple[str, pd.Timestamp, np.ndarray]],
    half_life: int | None,
    step15_config: dict[str, Any],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    definition = step15_config["models"]["GE_offset"]
    _, backend = s10.backend()
    output = []
    provenance = []
    for block, start, hold in blocks:
        fit = np.flatnonzero(frame.target_date.to_numpy() < np.datetime64(start))
        if np.intersect1d(fit, hold).size:
            raise RuntimeError("current block leaked into E training")
        y_fit = frame.is_fire.to_numpy(np.int8)[fit]
        age_days = (start - frame.target_date.iloc[fit]).dt.days.to_numpy(float)
        temporal = np.ones(len(fit)) if half_life is None else np.power(0.5, age_days / half_life)
        sample = frame.component_weight.to_numpy(float)[fit] * np.where(y_fit == 1, 1.0, BACKGROUND_WEIGHT) * temporal
        result = s14.fit_offset_once(
            embedding[fit], y_fit, frame.logit_G.to_numpy(float)[fit],
            embedding[hold], frame.is_fire.to_numpy(np.int8)[hold], frame.logit_G.to_numpy(float)[hold],
            definition["feature_names"], definition["selected_search"], backend, sample,
            early_stopping=None, rounds=int(definition["best_iteration"]) + 1, seed=SEED,
        )
        output.append(pd.DataFrame({
            "source_row_id": frame.source_row_id.iloc[hold].to_numpy(),
            "block": block,
            "raw_eo_recent": result[4],
        }))
        fit_hash = row_hash(frame.iloc[fit])
        provenance.append({
            "block": block,
            "training_cutoff": str((start - pd.Timedelta(days=1)).date()),
            "fit_rows": len(fit),
            "fit_max_date": str(frame.target_date.iloc[fit].max().date()),
            "half_life_days": half_life,
            "fit_row_hash": fit_hash,
            "model_spec_hash": sha_text({"definition": definition, "half_life": half_life, "fit_hash": fit_hash}),
        })
    return pd.concat(output, ignore_index=True), provenance


def gate_values(family: str, theta: np.ndarray, z_g: np.ndarray, codes: np.ndarray) -> np.ndarray:
    if family == "none":
        return np.ones(len(z_g))
    if family in {"tier_pooled", "monotone_tier"}:
        return np.asarray(theta[:5])[codes]
    if family == "smooth_logistic":
        return expit(theta[0] + theta[1] * z_g)
    raise ValueError(family)


def fit_gate(history: pd.DataFrame, family: str, penalty: float) -> np.ndarray:
    if family == "none":
        return np.array([], dtype=float)
    y = history.is_fire.to_numpy(np.int8)
    z = history.logit_G.to_numpy(float)
    raw = history.raw_eo.to_numpy(float)
    codes = history.tier_code.to_numpy(int)
    weight = history.adaptation_weight.to_numpy(float)

    def objective(theta: np.ndarray) -> float:
        gate = gate_values(family, theta, z, codes)
        p = np.clip(expit(z + gate * raw), 1e-9, 1 - 1e-9)
        loss = -np.average(y * np.log(p) + (1 - y) * np.log(1 - p), weights=weight)
        if family == "tier_pooled":
            global_gamma = theta[5]
            regularizer = np.square(theta[:5] - global_gamma).sum() + 0.25 * global_gamma**2
        elif family == "monotone_tier":
            regularizer = np.square(np.diff(theta[:5])).sum() + 0.1 * np.square(theta[:5]).sum()
        else:
            regularizer = np.square(theta).sum()
        return float(loss + 0.5 * penalty * regularizer)

    if family == "tier_pooled":
        result = minimize(objective, np.ones(6), method="L-BFGS-B", bounds=[(0, 2)] * 6)
    elif family == "smooth_logistic":
        result = minimize(objective, np.array([0.0, -0.5]), method="L-BFGS-B", bounds=[(-6, 6), (-6, 6)])
    elif family == "monotone_tier":
        constraints = [
            {"type": "ineq", "fun": lambda theta, index=i: theta[index] - theta[index + 1]}
            for i in range(4)
        ]
        result = minimize(
            objective, np.linspace(1, .2, 5), method="SLSQP", bounds=[(0, 2)] * 5,
            constraints=constraints, options={"maxiter": 500},
        )
    else:
        raise ValueError(family)
    if not result.success:
        raise RuntimeError(f"gate failed: {family}: {result.message}")
    return result.x


def fit_calibrator(history: pd.DataFrame, method: str) -> Any:
    if method == "none":
        return None
    p = np.clip(history.p_gated.to_numpy(float), 1e-6, 1 - 1e-6)
    y = history.is_fire.to_numpy(np.int8)
    weight = history.adaptation_weight.to_numpy(float)
    if method == "global_platt":
        model = LogisticRegression(C=1000, max_iter=3000).fit(
            s14.clipped_logit(p).reshape(-1, 1), y, sample_weight=weight
        )
    elif method == "tier_platt":
        onehot = np.eye(5, dtype=float)[history.tier_code.to_numpy(int)]
        features = np.column_stack([s14.clipped_logit(p), onehot[:, 1:]])
        model = LogisticRegression(C=0.1, max_iter=3000).fit(features, y, sample_weight=weight)
    elif method == "isotonic":
        model = IsotonicRegression(out_of_bounds="clip").fit(p, y, sample_weight=weight)
    else:
        raise ValueError(method)
    return model


def apply_calibrator(model: Any, method: str, probability: np.ndarray, codes: np.ndarray) -> np.ndarray:
    if method == "none":
        return probability
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    if method == "global_platt":
        return model.predict_proba(s14.clipped_logit(p).reshape(-1, 1))[:, 1]
    if method == "tier_platt":
        features = np.column_stack([s14.clipped_logit(p), np.eye(5)[codes][:, 1:]])
        return model.predict_proba(features)[:, 1]
    if method == "isotonic":
        return model.predict(p)
    raise ValueError(method)


def simulate(
    initialization: pd.DataFrame,
    future: pd.DataFrame,
    gate_family: str,
    gate_penalty: float,
    calibration_method: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    history = initialization.sort_values("target_date").copy()
    initial_theta = fit_gate(history, gate_family, gate_penalty)
    initial_gate = gate_values(gate_family, initial_theta, history.logit_G.to_numpy(), history.tier_code.to_numpy())
    history["p_gated"] = expit(history.logit_G + initial_gate * history.raw_eo)
    outputs = []
    versions = []
    for period in sorted(future.target_date.dt.to_period("M").unique()):
        current = future.loc[future.target_date.dt.to_period("M") == period].copy()
        start = period.start_time
        if history.target_date.max() >= start:
            raise RuntimeError("adaptation history reaches current block")
        theta = fit_gate(history, gate_family, gate_penalty)
        gate = gate_values(gate_family, theta, current.logit_G.to_numpy(), current.tier_code.to_numpy())
        p_gated = expit(current.logit_G.to_numpy() + gate * current.raw_eo.to_numpy())
        calibrator = fit_calibrator(history, calibration_method)
        p_final = apply_calibrator(calibrator, calibration_method, p_gated, current.tier_code.to_numpy())
        current["eo_gate"] = gate
        current["p_gated"] = p_gated
        current["p_adapt"] = p_final
        outputs.append(current)
        versions.append({
            "block": str(period),
            "training_cutoff": str((start - pd.Timedelta(days=1)).date()),
            "adaptation_rows": len(history),
            "adaptation_max_date": str(history.target_date.max().date()),
            "gate_theta": theta.tolist(),
            "gate_hash": sha_text(theta.tolist()),
            "calibration_method": calibration_method,
        })
        history = pd.concat([history, current[history.columns]], ignore_index=True)
    return pd.concat(outputs, ignore_index=True), versions


def prepare_adaptation_frame(frame: pd.DataFrame, raw_column: str, cutoffs: list[float]) -> pd.DataFrame:
    result = frame.copy()
    result["raw_eo"] = result[raw_column].to_numpy(float)
    result["tier_code"] = tier_codes(result.p_G, cutoffs)
    result["adaptation_weight"] = result.component_weight * np.where(result.is_fire == 1, 1.0, BACKGROUND_WEIGHT)
    return result


def development() -> None:
    if CONFIG.exists() or FREEZE.exists() or MARKER.exists():
        raise SystemExit("STOP: Step 17 already frozen/evaluated")
    marker = json.loads((STEP15 / "backtest_opened_once.json").read_text())
    if marker["status"] != "backtest_evaluated_exactly_once":
        raise SystemExit("STOP: Step 15 required")
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    frame, embedding, step15_config = load_base(False)
    initialization_raw = frame.loc[frame.year == 2020].copy()
    development_frame = frame.loc[frame.year == 2021].copy()
    if len(initialization_raw) != 77_916 or len(development_frame) != 12_771:
        raise RuntimeError("development chronology changed")
    blocks = block_table(frame, 2021)
    cutoffs = step15_config["susceptibility_tier_cutoffs"]

    candidate_predictions = []
    recency_provenance = {}
    for name, days in HALF_LIVES.items():
        predictions, provenance = fit_residual_predictions(frame, embedding, blocks, days, step15_config)
        predictions["half_life"] = name
        candidate_predictions.append(predictions)
        recency_provenance[name] = provenance
    candidate_predictions = pd.concat(candidate_predictions, ignore_index=True)
    write_frame(OUT / "development_recency_predictions.parquet", candidate_predictions)

    initialization = prepare_adaptation_frame(initialization_raw, "raw_eo", cutoffs)
    trial_rows = []
    selected_predictions: dict[tuple[str, str, float, str], pd.DataFrame] = {}
    for half_life in HALF_LIVES:
        current_raw = development_frame.merge(
            candidate_predictions.loc[
                candidate_predictions.half_life == half_life,
                ["source_row_id", "raw_eo_recent"],
            ],
            on="source_row_id",
            validate="one_to_one",
        )
        current_raw = prepare_adaptation_frame(current_raw, "raw_eo_recent", cutoffs)
        for gate_family in ["none", "tier_pooled", "smooth_logistic", "monotone_tier"]:
            penalties = [0.0] if gate_family == "none" else GATE_PENALTIES
            for penalty in penalties:
                for calibration_method in CALIBRATORS:
                    predicted, _ = simulate(initialization, current_raw, gate_family, penalty, calibration_method)
                    result = metric(predicted.is_fire, predicted.p_adapt)
                    key = (half_life, gate_family, penalty, calibration_method)
                    selected_predictions[key] = predicted
                    trial_rows.append({
                        "half_life": half_life,
                        "gate_family": gate_family,
                        "gate_penalty": penalty,
                        "calibration_method": calibration_method,
                        **result,
                    })
    trials = pd.DataFrame(trial_rows).sort_values(
        ["log_loss", "brier_score", "pr_auc"], ascending=[True, True, False]
    )
    write_frame(OUT / "development_trials.csv", trials)
    best = trials.iloc[0]
    selected_key = (
        str(best.half_life), str(best.gate_family), float(best.gate_penalty), str(best.calibration_method)
    )
    selected_dev = selected_predictions[selected_key]
    write_frame(OUT / "development_selected_predictions.parquet", selected_dev)

    gate_trials = trials.sort_values(["log_loss", "brier_score"]).groupby(
        ["gate_family", "gate_penalty"], as_index=False
    ).first()
    calibration_trials = trials.sort_values(["log_loss", "brier_score"]).groupby(
        "calibration_method", as_index=False
    ).first()
    recency_trials = trials.sort_values(["log_loss", "brier_score"]).groupby(
        "half_life", as_index=False
    ).first()
    write_frame(OUT / "gate_trials.csv", gate_trials)
    write_frame(OUT / "calibration_trials.csv", calibration_trials)
    write_frame(OUT / "recency_trials.csv", recency_trials)

    risk_cutoffs = {
        "G": np.quantile(selected_dev.p_G, [.2, .4, .6, .8]).tolist(),
        "GE_ADAPT": np.quantile(selected_dev.p_adapt, [.2, .4, .6, .8]).tolist(),
    }
    final_manifest = pd.read_csv(
        MANIFEST,
        usecols=["source_row_id", "target_date", "year", "component_id", "step15_role"],
    )
    final_manifest.target_date = pd.to_datetime(final_manifest.target_date)
    final_manifest = final_manifest.loc[
        (final_manifest.step15_role == "backtest") & (final_manifest.year == 2022)
    ].copy()
    final_blocks = []
    for period, part in final_manifest.groupby(final_manifest.target_date.dt.to_period("M")):
        final_blocks.append({
            "prediction_block": str(period),
            "prediction_start": str(period.start_time.date()),
            "training_cutoff": str((period.start_time - pd.Timedelta(days=1)).date()),
            "rows": len(part),
            "row_hash": row_hash(part),
        })
    manifest_rows = []
    for block, start, indices in blocks:
        part = frame.iloc[indices]
        manifest_rows.append({
            "phase": "development",
            "prediction_block": block,
            "prediction_start": str(start.date()),
            "training_cutoff": str((start - pd.Timedelta(days=1)).date()),
            "adaptation_window": "all prior rows with optional exponential decay",
            "rows": len(part),
            "prevalence": part.is_fire.mean(),
            "row_hash": row_hash(part),
            "model_version_hash": sha_text({"selected": selected_key, "block": block}),
        })
    for record in final_blocks:
        manifest_rows.append({
            "phase": "final_backtest",
            **record,
            "adaptation_window": "all prior rows with frozen decay policy",
            "prevalence": np.nan,
            "model_version_hash": sha_text({"selected": selected_key, "block": record["prediction_block"]}),
        })
    write_frame(OUT / "walk_forward_manifest.csv", pd.DataFrame(manifest_rows))

    rng = np.random.default_rng(SEED)
    fit_sample = embedding[initialization_raw.index.to_numpy()]
    if len(fit_sample) > 30_000:
        fit_sample = fit_sample[rng.choice(len(fit_sample), 30_000, replace=False)]
    pca = PCA(n_components=32, whiten=True, svd_solver="randomized", random_state=SEED).fit(fit_sample)
    joblib.dump(pca, MODELS / "embedding_drift_pca.joblib")
    train_mean = fit_sample.mean(0)
    train_std = np.maximum(fit_sample.std(0, ddof=1), 1e-6)
    np.savez_compressed(
        MODELS / "embedding_drift_reference.npz",
        mean=train_mean,
        std=train_std,
        pca_centroid=pca.transform(fit_sample).mean(0),
    )

    config = {
        "status": "frozen_before_final_2022",
        "final_2022_opened": False,
        "random_seed": SEED,
        "development_period": "2021-02 through 2021-12 available monthly blocks",
        "final_period": "2022 monthly blocks",
        "initial_training_cutoff": "2020-12-31",
        "background_weight": BACKGROUND_WEIGHT,
        "selected": {
            "half_life": selected_key[0],
            "half_life_days": HALF_LIVES[selected_key[0]],
            "gate_family": selected_key[1],
            "gate_penalty": selected_key[2],
            "calibration_method": selected_key[3],
            "development_metrics": metric(selected_dev.is_fire, selected_dev.p_adapt),
        },
        "candidate_half_lives": HALF_LIVES,
        "candidate_gates": ["none", "tier_pooled", "smooth_logistic", "monotone_tier"],
        "candidate_gate_penalties": GATE_PENALTIES,
        "candidate_calibrators": CALIBRATORS,
        "risk_band_cutoffs": risk_cutoffs,
        "susceptibility_tier_cutoffs": cutoffs,
        "step15_config_sha256": file_sha256(STEP15_CONFIG),
        "step15_predictions_sha256": file_sha256(STEP15 / "temporal_backtest_predictions.parquet"),
        "embedding_sha256": step15_config["embedding_sha256"],
        "eo_model_definition": step15_config["models"]["GE_offset"],
        "development_row_hash": row_hash(development_frame),
        "final_row_hash": row_hash(final_manifest),
        "development_recency_provenance": recency_provenance,
        "drift_reference": {
            "pca_path": "artifacts/step17/models/embedding_drift_pca.joblib",
            "pca_sha256": file_sha256(MODELS / "embedding_drift_pca.joblib"),
            "reference_path": "artifacts/step17/models/embedding_drift_reference.npz",
            "reference_sha256": file_sha256(MODELS / "embedding_drift_reference.npz"),
        },
        "bootstrap": {"replicates": BOOTSTRAPS, "unit": "spatiotemporal_component", "seed": SEED + 500},
        "permutation": {"replicates": PERMUTATIONS, "unit": "component within temporal block", "seed": SEED + 1000},
        "component_aggregation": "maximum probability per same-label spatiotemporal component",
        "drift_aware_gate": {
            "selected": False,
            "reason": "Step 16 supported susceptibility composition as primary; drift-aware shrinkage remained secondary and was omitted from the minimal development grid.",
        },
        "new_eo_retrieval": False,
    }
    temporary = CONFIG.with_suffix(CONFIG.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    temporary.replace(CONFIG)
    atomic_json(FREEZE, {
        "status": "frozen_before_final_2022",
        "config_sha256": file_sha256(CONFIG),
        "final_2022_opened": False,
    })
    print(json.dumps({
        "status": "frozen_before_final_2022",
        "selected": config["selected"],
        "development_rows": len(development_frame),
        "final_rows": len(final_manifest),
    }, sort_keys=True, default=str))


def paired_bootstrap(predictions: pd.DataFrame, models: dict[str, str], config: dict[str, Any]) -> pd.DataFrame:
    groups = sorted(predictions.component_id.astype(str).unique())
    parts = {group: predictions.loc[predictions.component_id.astype(str) == group] for group in groups}
    observed = {name: metric(predictions.is_fire, predictions[column]) for name, column in models.items()}
    comparisons = [(name, "G") for name in models if name != "G"]
    names = ["log_loss", "brier_score", "pr_auc", "roc_auc"]
    distributions = {(left, name): [] for left, _ in comparisons for name in names}
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    for _ in range(config["bootstrap"]["replicates"]):
        sample = pd.concat(
            [parts[group] for group in rng.choice(groups, len(groups), replace=True)],
            ignore_index=True,
        )
        if sample.is_fire.nunique() < 2:
            continue
        values = {name: metric(sample.is_fire, sample[column]) for name, column in models.items()}
        for left, right in comparisons:
            for metric_name in names:
                distributions[(left, metric_name)].append(values[left][metric_name] - values[right][metric_name])
    rows = []
    for left, right in comparisons:
        for metric_name in names:
            values = np.asarray(distributions[(left, metric_name)])
            rows.append({
                "comparison": f"{left}-{right}",
                "metric": metric_name,
                "observed": observed[left][metric_name] - observed[right][metric_name],
                "ci_lower": np.quantile(values, .025),
                "ci_upper": np.quantile(values, .975),
                "replicates": len(values),
                "groups": len(groups),
            })
    return pd.DataFrame(rows)


def component_permute(values: np.ndarray, components: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    unique = np.unique(components)
    donors = rng.permutation(unique)
    output = np.empty_like(values)
    for target, donor in zip(unique, donors):
        target_index = np.flatnonzero(components == target)
        donor_values = values[components == donor]
        output[target_index] = rng.choice(
            donor_values,
            size=len(target_index),
            replace=len(donor_values) < len(target_index),
        )
    return output


def attach_variant(target: pd.DataFrame, source: pd.DataFrame, name: str) -> None:
    mapping = source.loc[source.year == 2022].set_index("source_row_id").p_adapt
    target[f"p_{name}"] = target.source_row_id.map(mapping)


def evaluation() -> None:
    if MARKER.exists():
        raise SystemExit("STOP: final 2022 already opened")
    if not CONFIG.exists() or not FREEZE.exists():
        raise SystemExit("STOP: Step 17 freeze required")
    config = yaml.safe_load(CONFIG.read_text())
    freeze = json.loads(FREEZE.read_text())
    expected_freeze = {
        "status": "frozen_before_final_2022",
        "config_sha256": file_sha256(CONFIG),
        "final_2022_opened": False,
    }
    if freeze != expected_freeze:
        raise SystemExit("STOP: freeze mismatch")
    if (
        file_sha256(STEP15_CONFIG) != config["step15_config_sha256"]
        or file_sha256(STEP15 / "temporal_backtest_predictions.parquet") != config["step15_predictions_sha256"]
    ):
        raise RuntimeError("Step 15 source changed")
    frame, embedding, step15_config = load_base(True)
    final = frame.loc[frame.year == 2022].copy()
    if row_hash(final) != config["final_row_hash"] or len(final) != 10_122:
        raise RuntimeError("final identity mismatch")
    atomic_json(MARKER, {
        "status": "final_2022_evaluation_in_progress",
        "config_sha256": file_sha256(CONFIG),
        "row_hash": row_hash(final),
        "rows": len(final),
    })

    blocks_2022 = block_table(frame, 2022)
    selected_half = config["selected"]["half_life"]
    recent_2022, recent_provenance = fit_residual_predictions(
        frame, embedding, blocks_2022, config["selected"]["half_life_days"], step15_config
    )
    development_candidates = pd.read_parquet(OUT / "development_recency_predictions.parquet")
    development_frame = frame.loc[frame.year == 2021].merge(
        development_candidates.loc[
            development_candidates.half_life == selected_half,
            ["source_row_id", "raw_eo_recent"],
        ],
        on="source_row_id",
        validate="one_to_one",
    )
    final_recent = final.merge(
        recent_2022[["source_row_id", "raw_eo_recent"]], on="source_row_id", validate="one_to_one"
    )
    rolling_future = pd.concat([development_frame, final_recent], ignore_index=True)
    cutoffs = config["susceptibility_tier_cutoffs"]
    initialization = prepare_adaptation_frame(frame.loc[frame.year == 2020], "raw_eo", cutoffs)
    frozen_future = prepare_adaptation_frame(frame.loc[frame.year.isin([2021, 2022])], "raw_eo", cutoffs)
    recent_future = prepare_adaptation_frame(rolling_future, "raw_eo_recent", cutoffs)
    family = config["selected"]["gate_family"]
    penalty = config["selected"]["gate_penalty"]
    calibration_method = config["selected"]["calibration_method"]

    gate_all, gate_versions = simulate(initialization, frozen_future, family, penalty, "none")
    cal_all, cal_versions = simulate(initialization, frozen_future, "none", 0.0, calibration_method)
    gate_cal_all, _ = simulate(initialization, frozen_future, family, penalty, calibration_method)
    recent_all, _ = simulate(initialization, recent_future, "none", 0.0, "none")
    adapt_all, adapt_versions = simulate(initialization, recent_future, family, penalty, calibration_method)
    keyed = frame.loc[
        frame.year == 2022,
        ["source_row_id", "target_date", "is_fire", "component_id", "p_G", "p_GE0", "susceptibility_tier"],
    ].copy()
    attach_variant(keyed, gate_all, "GE_GATE")
    attach_variant(keyed, cal_all, "GE_CAL")
    attach_variant(keyed, gate_cal_all, "GE_GATE_CAL")
    attach_variant(keyed, recent_all, "GE_RECENT")
    attach_variant(keyed, adapt_all, "GE_ADAPT")
    adapt_detail = adapt_all.loc[adapt_all.year == 2022].set_index("source_row_id")
    keyed["eo_gate"] = keyed.source_row_id.map(adapt_detail.eo_gate)
    keyed["raw_eo_recent"] = keyed.source_row_id.map(adapt_detail.raw_eo)
    if not np.isfinite(keyed.filter(regex="^p_").to_numpy()).all():
        raise RuntimeError("non-finite final predictions")
    write_frame(OUT / "walk_forward_predictions.parquet", keyed)

    models = {
        "G": "p_G",
        "GE0": "p_GE0",
        "GE_GATE": "p_GE_GATE",
        "GE_CAL": "p_GE_CAL",
        "GE_GATE_CAL": "p_GE_GATE_CAL",
        "GE_RECENT": "p_GE_RECENT",
        "GE_ADAPT": "p_GE_ADAPT",
    }
    block_rows = []
    for period, part in keyed.groupby(keyed.target_date.dt.to_period("M")):
        for name, column in models.items():
            block_rows.append({
                "period": str(period),
                "model": name,
                "rows": len(part),
                "positives": int(part.is_fire.sum()),
                "prevalence": part.is_fire.mean(),
                **metric(part.is_fire, part[column]),
                **calibration_summary(part.is_fire.to_numpy(), part[column].to_numpy()),
            })
    for name, column in models.items():
        block_rows.append({
            "period": "cumulative_2022",
            "model": name,
            "rows": len(keyed),
            "positives": int(keyed.is_fire.sum()),
            "prevalence": keyed.is_fire.mean(),
            **metric(keyed.is_fire, keyed[column]),
            **calibration_summary(keyed.is_fire.to_numpy(), keyed[column].to_numpy()),
        })
    block_metrics = pd.DataFrame(block_rows)
    write_frame(OUT / "block_metrics.csv", block_metrics)
    bootstrap = paired_bootstrap(keyed, models, config)
    write_frame(OUT / "incremental_bootstrap.csv", bootstrap)

    tier_rows = []
    period_values = keyed.target_date.dt.to_period("M").astype(str)
    for (period, tier), part in keyed.assign(period=period_values).groupby(["period", "susceptibility_tier"]):
        for name, column in models.items():
            values = metric(part.is_fire, part[column])
            baseline = metric(part.is_fire, part.p_G)
            tier_rows.append({
                "period": period,
                "tier": tier,
                "model": name,
                "rows": len(part),
                "positives": int(part.is_fire.sum()),
                "prevalence": part.is_fire.mean(),
                **values,
                **{f"delta_{key}": values[key] - baseline[key] for key in values},
            })
    for tier, part in keyed.groupby("susceptibility_tier"):
        for name, column in models.items():
            values = metric(part.is_fire, part[column])
            baseline = metric(part.is_fire, part.p_G)
            tier_rows.append({
                "period": "cumulative_2022",
                "tier": tier,
                "model": name,
                "rows": len(part),
                "positives": int(part.is_fire.sum()),
                "prevalence": part.is_fire.mean(),
                **values,
                **{f"delta_{key}": values[key] - baseline[key] for key in values},
            })
    tier_metrics = pd.DataFrame(tier_rows)
    write_frame(OUT / "tier_metrics.csv", tier_metrics)

    calibration_drift = block_metrics[[
        "period", "model", "rows", "prevalence", "brier_score", "ece",
        "calibration_intercept", "calibration_slope",
    ]]
    write_frame(OUT / "calibration_drift.csv", calibration_drift)

    pca = joblib.load(ROOT / config["drift_reference"]["pca_path"])
    reference = np.load(ROOT / config["drift_reference"]["reference_path"])
    block_loss = block_metrics.pivot(index="period", columns="model", values="log_loss")
    drift_rows = []
    for block, _, indices in blocks_2022:
        values = embedding[indices]
        block_rows_mask = keyed.target_date.dt.to_period("M").astype(str) == block
        drift_rows.append({
            "period": block,
            "rows": len(values),
            "train_standardized_centroid_distance": float(np.linalg.norm((values.mean(0) - reference["mean"]) / reference["std"])),
            "pca_centroid_distance": float(np.linalg.norm(pca.transform(values).mean(0) - reference["pca_centroid"])),
            "mean_embedding_norm": float(np.linalg.norm(values, axis=1).mean()),
            "very_high_fraction": float(keyed.loc[block_rows_mask, "susceptibility_tier"].eq("Very High").mean()),
            "GE_ADAPT_delta_log_loss": float(block_loss.loc[block, "GE_ADAPT"] - block_loss.loc[block, "G"]),
        })
    drift_frame = pd.DataFrame(drift_rows)
    valid_drift = drift_frame.dropna(subset=["GE_ADAPT_delta_log_loss"])
    drift_correlation = (
        float(pearsonr(valid_drift.pca_centroid_distance, valid_drift.GE_ADAPT_delta_log_loss).statistic)
        if len(valid_drift) >= 3 else np.nan
    )
    drift_frame["pca_drift_vs_delta_log_loss_correlation"] = drift_correlation
    write_frame(OUT / "embedding_drift.csv", drift_frame)

    aggregation = {"is_fire": ("is_fire", "max"), "rows": ("source_row_id", "size")}
    aggregation.update({column: (column, "max") for column in models.values()})
    component = keyed.groupby("component_id").agg(**aggregation).reset_index()
    component_rows = []
    for name, column in models.items():
        component_rows.append({
            "model": name,
            "components": len(component),
            "positives": int(component.is_fire.sum()),
            **metric(component.is_fire, component[column]),
        })
    write_frame(OUT / "component_metrics.csv", pd.DataFrame(component_rows))

    risk_rows = []
    for name, column in [("G", "p_G"), ("GE_ADAPT", "p_GE_ADAPT")]:
        codes = tier_codes(keyed[column], config["risk_band_cutoffs"][name])
        start = len(risk_rows)
        for index, label in enumerate(TIERS):
            part = keyed.loc[codes == index]
            risk_rows.append({
                "model": name,
                "risk_band": label,
                "rows": len(part),
                "positives": int(part.is_fire.sum()),
                "observed_fire_fraction": part.is_fire.mean() if len(part) else np.nan,
            })
        rates = np.asarray([row["observed_fire_fraction"] for row in risk_rows[start:]], dtype=float)
        monotonic = bool(np.isfinite(rates).all() and np.all(np.diff(rates) >= 0))
        for row in risk_rows[start:]:
            row["monotonic"] = monotonic
    risk_bands = pd.DataFrame(risk_rows)
    write_frame(OUT / "risk_bands.csv", risk_bands)

    null_rows = []
    rng = np.random.default_rng(config["permutation"]["seed"])
    base_initial = initialization.copy()
    base_future = recent_future.copy()
    for repeat in range(config["permutation"]["replicates"]):
        null_initial = base_initial.copy()
        for period in null_initial.target_date.dt.to_period("Q").unique():
            mask = null_initial.target_date.dt.to_period("Q") == period
            null_initial.loc[mask, "raw_eo"] = component_permute(
                null_initial.loc[mask, "raw_eo"].to_numpy(),
                null_initial.loc[mask, "component_id"].astype(str).to_numpy(),
                rng,
            )
        null_future = base_future.copy()
        for period in null_future.target_date.dt.to_period("M").unique():
            mask = null_future.target_date.dt.to_period("M") == period
            null_future.loc[mask, "raw_eo"] = component_permute(
                null_future.loc[mask, "raw_eo"].to_numpy(),
                null_future.loc[mask, "component_id"].astype(str).to_numpy(),
                rng,
            )
        null_pred, _ = simulate(null_initial, null_future, family, penalty, calibration_method)
        null_final = null_pred.loc[null_pred.year == 2022]
        values = metric(null_final.is_fire, null_final.p_adapt)
        baseline = metric(null_final.is_fire, null_final.p_G)
        null_rows.append({
            "repeat": repeat,
            "delta_log_loss": values["log_loss"] - baseline["log_loss"],
            "delta_brier_score": values["brier_score"] - baseline["brier_score"],
        })
    nulls = pd.DataFrame(null_rows)
    observed = metric(keyed.is_fire, keyed.p_GE_ADAPT)
    baseline = metric(keyed.is_fire, keyed.p_G)
    observed_ll = observed["log_loss"] - baseline["log_loss"]
    observed_brier = observed["brier_score"] - baseline["brier_score"]
    nulls["observed_delta_log_loss"] = observed_ll
    nulls["observed_delta_brier_score"] = observed_brier
    nulls["empirical_p_log_loss"] = (1 + (nulls.delta_log_loss <= observed_ll).sum()) / (1 + len(nulls))
    nulls["empirical_p_brier"] = (1 + (nulls.delta_brier_score <= observed_brier).sum()) / (1 + len(nulls))
    write_frame(OUT / "adaptive_nulls.csv", nulls)

    walk_manifest = pd.read_csv(OUT / "walk_forward_manifest.csv")
    final_mask = walk_manifest.phase == "final_backtest"
    prevalence = keyed.groupby(keyed.target_date.dt.to_period("M")).is_fire.mean().to_dict()
    walk_manifest.loc[final_mask, "prevalence"] = walk_manifest.loc[
        final_mask, "prediction_block"
    ].map({str(key): value for key, value in prevalence.items()})
    adapt_by_block = {
        record["block"]: record for record in adapt_versions if record["block"].startswith("2022-")
    }
    residual_by_block = {record["block"]: record for record in recent_provenance}
    walk_manifest.loc[final_mask, "model_version_hash"] = walk_manifest.loc[
        final_mask, "prediction_block"
    ].map(lambda block: sha_text({"adaptation": adapt_by_block[block], "residual": residual_by_block[block]}))
    write_frame(OUT / "walk_forward_manifest.csv", walk_manifest)

    cumulative = block_metrics.loc[block_metrics.period == "cumulative_2022"].set_index("model")
    adapt_delta = bootstrap.loc[bootstrap.comparison == "GE_ADAPT-G"]
    monthly_pair = block_metrics.loc[
        block_metrics.model.isin(["G", "GE_ADAPT"]) & (block_metrics.period != "cumulative_2022")
    ].pivot(index="period", columns="model", values="log_loss")
    monthly_pair["improved"] = monthly_pair.GE_ADAPT < monthly_pair.G
    longest = 0
    current = 0
    for value in monthly_pair.improved:
        current = current + 1 if value else 0
        longest = max(longest, current)
    ll_ci = adapt_delta.loc[adapt_delta.metric == "log_loss"].iloc[0]
    brier_ci = adapt_delta.loc[adapt_delta.metric == "brier_score"].iloc[0]
    adaptive_tiers = tier_metrics.loc[
        (tier_metrics.period == "cumulative_2022") & (tier_metrics.model == "GE_ADAPT")
    ]
    if ll_ci.ci_upper < 0 and brier_ci.ci_upper < 0 and longest >= 2:
        verdict = "TEMPORALLY ADAPTIVE PRITHVI HAZARD"
    elif (adaptive_tiers.delta_log_loss < 0).any():
        verdict = "CONDITIONAL EO SIGNAL"
    else:
        verdict = "STATIC ONLY"
    summary = {
        "status": "complete",
        "selected": config["selected"],
        "cumulative": cumulative.reset_index().to_dict("records"),
        "incremental_bootstrap": adapt_delta.to_dict("records"),
        "drift_correlation": drift_correlation,
        "null": {
            "mean_delta_log_loss": nulls.delta_log_loss.mean(),
            "mean_delta_brier": nulls.delta_brier_score.mean(),
            "observed_delta_log_loss": observed_ll,
            "observed_delta_brier": observed_brier,
            "empirical_p_log_loss": nulls.empirical_p_log_loss.iloc[0],
            "empirical_p_brier": nulls.empirical_p_brier.iloc[0],
        },
        "longest_consecutive_improved_blocks": longest,
        "verdict": verdict,
        "new_eo_retrieval": False,
        "models_retuned_after_2022": False,
        "final_2022_evaluated_once": True,
    }
    write_json(OUT / "result_summary.json", summary)
    atomic_json(MARKER, {
        "status": "final_2022_evaluated_exactly_once",
        "config_sha256": file_sha256(CONFIG),
        "row_hash": row_hash(final),
        "rows": len(final),
        "predictions_sha256": file_sha256(OUT / "walk_forward_predictions.parquet"),
        "summary_sha256": file_sha256(OUT / "result_summary.json"),
    })
    print(json.dumps(summary, sort_keys=True, default=str))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["develop", "evaluate"], required=True)
    args = parser.parse_args()
    {"develop": development, "evaluate": evaluation}[args.phase]()


if __name__ == "__main__":
    main()
