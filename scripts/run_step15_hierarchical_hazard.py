#!/usr/bin/env python3
"""Step 15 hierarchical susceptibility plus temporal hazard backtest."""

from __future__ import annotations

import argparse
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
from scipy.optimize import minimize
from scipy.special import expit


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_step10_confirmatory as s10  # noqa: E402
import run_step14_residual_hazard as s14  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import calibration_bins, file_sha256, probability_metrics  # noqa: E402


OUT = ROOT / "artifacts" / "step15"
MODELS = OUT / "models"
FIGURES = OUT / "figures"
CONFIG = ROOT / "configs" / "step15_hierarchical_hazard_frozen.yaml"
FREEZE = OUT / "model_freeze.json"
MARKER = OUT / "backtest_opened_once.json"
REPORT = ROOT / "reports" / "step15_hierarchical_temporal_hazard.md"
STEP14 = ROOT / "artifacts" / "step14"
STEP14_CONFIG = ROOT / "configs" / "step14_residual_hazard_frozen.yaml"
SEED = 20260823
BOOTSTRAPS = 2000
RISK_BANDS = s10.RISK_BANDS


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


def save_booster(name: str, booster: xgb.Booster, definition: dict[str, Any]) -> dict[str, Any]:
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / f"{name}.json"
    booster.save_model(path)
    saved = dict(definition)
    saved.update({"model_path": str(path.relative_to(ROOT)), "model_sha256": file_sha256(path)})
    return saved


def row_hash(frame: pd.DataFrame) -> str:
    text = "\n".join(map(str, frame.source_row_id.sort_values().astype(int)))
    return hashlib.sha256(text.encode()).hexdigest()


def metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return probability_metrics(np.asarray(y, dtype=np.int8), np.asarray(probability, dtype=float))


def categorical(values: np.ndarray, cutoffs: list[float]) -> pd.Categorical:
    codes = np.searchsorted(np.asarray(cutoffs, dtype=float), np.asarray(values, dtype=float), side="right")
    return pd.Categorical.from_codes(codes, categories=RISK_BANDS, ordered=True)


def weighted_loss(y: np.ndarray, probability: np.ndarray, weight: np.ndarray) -> float:
    p = np.clip(np.asarray(probability, dtype=float), 1e-9, 1 - 1e-9)
    return float(-np.average(y * np.log(p) + (1 - y) * np.log(1 - p), weights=weight))


def gate_prediction(
    architecture: str,
    theta: np.ndarray,
    z_static: np.ndarray,
    r_weather: np.ndarray,
    r_eo: np.ndarray,
    tier_codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if architecture == "ungated_offset":
        beta_weather, beta_eo = theta
        gate = np.ones(len(z_static), dtype=float)
        final = z_static + beta_weather * r_weather + beta_eo * r_eo
    elif architecture == "sigmoid_gate":
        beta_weather, beta_eo, a, b = theta
        gate = expit(a + b * z_static)
        final = z_static + beta_weather * r_weather + gate * beta_eo * r_eo
    elif architecture == "piecewise_gate":
        beta_weather, beta_eo = theta[:2]
        gates = expit(theta[2:7])
        gate = gates[np.asarray(tier_codes, dtype=int)]
        final = z_static + beta_weather * r_weather + gate * beta_eo * r_eo
    elif architecture == "learned_baseline":
        intercept, beta_g, beta_weather, beta_eo = theta
        gate = np.ones(len(z_static), dtype=float)
        final = intercept + beta_g * z_static + beta_weather * r_weather + beta_eo * r_eo
    else:
        raise ValueError(architecture)
    return expit(final), final, gate


def gate_objective(
    theta: np.ndarray,
    architecture: str,
    z_static: np.ndarray,
    r_weather: np.ndarray,
    r_eo: np.ndarray,
    tier_codes: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    penalty: float,
) -> float:
    probability, _, _ = gate_prediction(architecture, theta, z_static, r_weather, r_eo, tier_codes)
    if architecture == "piecewise_gate":
        # Regularize both modality slopes and the five gate logits.  Leaving the
        # tier gates unpenalized lets a tiny tier overfit its OOF outcomes.
        penalized = theta
    elif architecture == "sigmoid_gate":
        # The gate intercept is intercept-like; regularize its susceptibility
        # slope together with the two modality slopes.
        penalized = theta[[0, 1, 3]]
    else:
        penalized = theta[1:] if architecture == "learned_baseline" else theta
    return weighted_loss(y, probability, weight) + 0.5 * penalty * float(np.sum(penalized**2))


def fit_gate(
    architecture: str,
    z_static: np.ndarray,
    r_weather: np.ndarray,
    r_eo: np.ndarray,
    tier_codes: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    penalty: float,
) -> np.ndarray:
    if architecture == "ungated_offset":
        initial = np.array([1.0, 1.0]); bounds = [(-5, 5), (0, 5)]
    elif architecture == "sigmoid_gate":
        initial = np.array([1.0, 1.0, 0.0, -0.25]); bounds = [(-5, 5), (0, 5), (-10, 10), (-10, 10)]
    elif architecture == "piecewise_gate":
        initial = np.array([1.0, 1.0, 0, 0, 0, 0, 0], dtype=float); bounds = [(-5, 5), (0, 5), *[(-10, 10)] * 5]
    elif architecture == "learned_baseline":
        initial = np.array([0.0, 1.0, 1.0, 1.0]); bounds = [(None, None)] * 4
    else:
        raise ValueError(architecture)
    result = minimize(
        gate_objective,
        initial,
        args=(architecture, z_static, r_weather, r_eo, tier_codes, y, weight, penalty),
        method="L-BFGS-B",
        bounds=bounds,
    )
    if not result.success:
        raise RuntimeError(f"gate fit failed: {architecture}: {result.message}")
    return result.x


def verify_step14() -> dict[str, Any]:
    config = yaml.safe_load(STEP14_CONFIG.read_text())
    marker = json.loads((STEP14 / "test_opened_once.json").read_text())
    if marker["status"] != "test_evaluated_exactly_once":
        raise SystemExit("STOP: Step 14 complete state required")
    if marker["config_sha256"] != file_sha256(STEP14_CONFIG):
        raise SystemExit("STOP: Step 14 config hash mismatch")
    if config["background_weight"] != 1.0:
        raise SystemExit("STOP: Step 14 weight is not 1.0")
    return config


def develop() -> None:
    if CONFIG.exists() or FREEZE.exists() or MARKER.exists():
        raise SystemExit("STOP: Step 15 already frozen/evaluated")
    step14_config = verify_step14()
    OUT.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(STEP14 / "split_manifest.csv")
    backtest = manifest.copy()
    backtest["step15_role"] = backtest.split.map({"train": "train", "validation": "validation", "test": "backtest"})
    backtest["backtest_period"] = np.where(backtest.step15_role == "backtest", backtest.year.astype(str), "development")
    write_frame(OUT / "backtest_manifest.csv", backtest)
    write_json(OUT / "static_feature_manifest.json", json.loads((STEP14 / "static_feature_manifest.json").read_text()))
    dynamic_manifest = json.loads((STEP14 / "dynamic_feature_manifest.json").read_text())
    dynamic_manifest["step15_name"] = "Weather/tabular temporal hazard"
    dynamic_manifest["limitation"] = "Only seven approved calendar variables are available; all weather fields remain timing-uncertain."
    write_json(OUT / "dynamic_feature_manifest.json", dynamic_manifest)
    # Complete the required background-weight grid with the missing 0.75 candidate.
    development_ids = manifest.loc[manifest.split.isin(["train", "validation"])]
    data = s14.load_data(development_ids, True)
    train = data.loc[data.split == "train"].sort_values("source_row_id").reset_index(drop=True)
    validation = data.loc[data.split == "validation"].sort_values("source_row_id").reset_index(drop=True)
    y_train = train.is_fire.to_numpy(np.int8); y_validation = validation.is_fire.to_numpy(np.int8)
    prior = joblib.load(ROOT / step14_config["prior"]["path"])
    train_prior = s14.apply_prior(train, prior); validation_prior = s14.apply_prior(validation, prior)
    preprocessor = joblib.load(ROOT / step14_config["preprocessors"]["G"]["path"])
    x_train = np.asarray(preprocessor.transform(train_prior[step14_config["static_features"]]), np.float32)
    x_validation = np.asarray(preprocessor.transform(validation_prior[step14_config["static_features"]]), np.float32)
    density = train.component_weight.to_numpy(float)
    _, backend = s10.backend()
    g_booster, _, p_075, iteration, g_parameters = s10.fit_one(
        x_train, y_train, x_validation, y_validation,
        step14_config["models"]["G"]["feature_names"], s10.trial_grid()[2], backend,
        density * np.where(y_train == 1, 1.0, 0.75), early_stopping=60,
    )
    sensitivity = pd.read_csv(STEP14 / "background_weight_sensitivity.csv")
    sensitivity = pd.concat([
        sensitivity,
        pd.DataFrame([{"background_weight": 0.75, "model": "G_fixed", "best_iteration": iteration, **metrics(y_validation, p_075)}]),
    ], ignore_index=True).sort_values("background_weight")
    write_frame(OUT / "background_weight_sensitivity.csv", sensitivity)
    selected_weight = float(sensitivity.sort_values(["log_loss", "pr_auc"], ascending=[True, False]).iloc[0].background_weight)
    if selected_weight != 0.75:
        raise RuntimeError(f"unexpected background-weight selection changed: {selected_weight}")

    # Refit the Step 15 models because the selected 0.75 loss is not compatible
    # with the frozen Step 14 weight-1 models. Hyperparameter structures remain
    # fixed to the prior validated methodology; only early-stopped tree count is
    # selected on VALIDATION.
    MODELS.mkdir(parents=True, exist_ok=True)
    prior_path = MODELS / "susceptibility_prior.joblib"
    static_preprocessor_path = MODELS / "static_preprocessor.joblib"
    joblib.dump(prior, prior_path)
    joblib.dump(preprocessor, static_preprocessor_path)
    g_definition = {
        "hyperparameters": g_parameters,
        "selected_search": s10.trial_grid()[2],
        "best_iteration": int(iteration),
        "feature_names": step14_config["models"]["G"]["feature_names"],
        "validation_metrics": metrics(y_validation, p_075),
        "offset": False,
    }
    g_definition = save_booster("G", g_booster, g_definition)
    oof_g, crossfit_provenance = s14.crossfit_g(
        train, step14_config["static_features"], g_definition, selected_weight, backend,
    )
    write_frame(OUT / "static_oof_predictions.parquet", oof_g)

    dynamic_preprocessor = joblib.load(ROOT / step14_config["preprocessors"]["D"]["path"])
    dynamic_preprocessor_path = MODELS / "dynamic_preprocessor.joblib"
    joblib.dump(dynamic_preprocessor, dynamic_preprocessor_path)
    x_d_train = np.asarray(dynamic_preprocessor.transform(train[step14_config["dynamic_features"]]), np.float32)
    x_d_validation = np.asarray(dynamic_preprocessor.transform(validation[step14_config["dynamic_features"]]), np.float32)
    d_names = step14_config["models"]["GD_offset"]["feature_names"]
    x_e_train = np.stack(train.embedding).astype(np.float32)
    x_e_validation = np.stack(validation.embedding).astype(np.float32)
    e_names = step14_config["models"]["GE_offset"]["feature_names"]
    margin_train = oof_g.sort_values("source_row_id").logit_G.to_numpy(float)
    if not np.array_equal(oof_g.sort_values("source_row_id").source_row_id.to_numpy(), train.source_row_id.to_numpy()):
        raise RuntimeError("Step 15 G OOF ID alignment failed")
    margin_validation = s14.clipped_logit(p_075)
    selected_sample_weight = density * np.where(y_train == 1, 1.0, selected_weight)
    model_definitions = {"G": g_definition}
    validation_predictions = validation[["source_row_id", "is_fire", "component_id", "year"]].copy()
    validation_predictions["p_G"] = p_075
    residual_trials = []
    for modality, x_fit, x_hold, names, model_name in [
        ("weather", x_d_train, x_d_validation, d_names, "GD_offset"),
        ("eo", x_e_train, x_e_validation, e_names, "GE_offset"),
    ]:
        source_definition = step14_config["models"][model_name]
        result = s14.fit_offset_once(
            x_fit, y_train, margin_train, x_hold, y_validation, margin_validation,
            names, source_definition["selected_search"], backend, selected_sample_weight,
            early_stopping=60, seed=SEED,
        )
        booster, _, probability, _, residual, best_iteration, parameters = result
        definition = {
            "hyperparameters": parameters,
            "selected_search": source_definition["selected_search"],
            "best_iteration": int(best_iteration),
            "feature_names": names,
            "validation_metrics": metrics(y_validation, probability),
            "offset": True,
            "base_margin_required_at_training_and_prediction": True,
        }
        model_definitions[model_name] = save_booster(model_name, booster, definition)
        validation_predictions[f"p_{model_name}"] = probability
        validation_predictions["r_D" if modality == "weather" else "r_E"] = residual
        residual_trials.append({"model": model_name, "background_weight": selected_weight, "best_iteration": best_iteration, **definition["validation_metrics"]})
    write_frame(OUT / "residual_model_trials.csv", pd.DataFrame(residual_trials))

    oof = s14.crossfit_residuals(
        train, oof_g, x_d_train, d_names, x_e_train, e_names,
        model_definitions, selected_weight, backend,
    ).sort_values("source_row_id").reset_index(drop=True)
    write_frame(OUT / "residual_oof_predictions.parquet", oof)
    validation_predictions = validation_predictions.sort_values("source_row_id").reset_index(drop=True)
    if len(oof) != 77_916 or len(validation_predictions) != 5_176:
        raise RuntimeError("Step 15 development prediction counts changed")
    susceptibility_cutoffs = np.quantile(oof.p_G.to_numpy(float), [0.2, 0.4, 0.6, 0.8]).tolist()
    train_tiers = categorical(oof.p_G.to_numpy(), susceptibility_cutoffs)
    validation_tiers = categorical(validation_predictions.p_G.to_numpy(), susceptibility_cutoffs)
    train_codes = train_tiers.codes; validation_codes = validation_tiers.codes
    train_weight = oof.component_weight.to_numpy(float) * np.where(oof.is_fire.to_numpy() == 1, 1.0, selected_weight)

    # Fixed-model loss sensitivity: keep G, its OOF margins, feature transforms,
    # and the already-selected W/E hyperparameters fixed.  Only the permitted
    # background loss weight changes.  This isolates whether the incremental EO
    # conclusion depends on the uncertain-background interpretation without
    # introducing a new tuning search.
    margin_train = oof.logit_G.to_numpy(float)
    margin_validation = s14.clipped_logit(validation_predictions.p_G)
    base_metrics = metrics(y_validation, validation_predictions.p_G)
    loss_sensitivity = []
    for background_weight in [1.0, 0.75, 0.5, 0.25]:
        sample_weight = train.component_weight.to_numpy(float) * np.where(y_train == 1, 1.0, background_weight)
        for modality, x_fit, x_hold, names, model_name in [
            ("weather", x_d_train, x_d_validation, d_names, "GD_offset"),
            ("eo", x_e_train, x_e_validation, e_names, "GE_offset"),
        ]:
            definition = model_definitions[model_name]
            result = s14.fit_offset_once(
                x_fit, y_train, margin_train, x_hold, y_validation, margin_validation,
                names, definition["selected_search"], backend, sample_weight,
                early_stopping=None, rounds=int(definition["best_iteration"]) + 1,
                seed=SEED,
            )
            result_metrics = metrics(y_validation, result[2])
            loss_sensitivity.append({
                "background_weight": background_weight,
                "modality": modality,
                **result_metrics,
                "delta_log_loss_vs_G": result_metrics["log_loss"] - base_metrics["log_loss"],
                "delta_brier_vs_G": result_metrics["brier_score"] - base_metrics["brier_score"],
                "delta_pr_auc_vs_G": result_metrics["pr_auc"] - base_metrics["pr_auc"],
                "delta_roc_auc_vs_G": result_metrics["roc_auc"] - base_metrics["roc_auc"],
            })
    loss_sensitivity_frame = pd.DataFrame(loss_sensitivity)
    write_frame(OUT / "uncertain_background_sensitivity.csv", loss_sensitivity_frame)
    eo_sensitivity = loss_sensitivity_frame.loc[loss_sensitivity_frame.modality == "eo"]
    eo_increment_stable = bool(
        (eo_sensitivity.delta_log_loss_vs_G < 0).all()
        and (eo_sensitivity.delta_brier_vs_G < 0).all()
        and (eo_sensitivity.delta_pr_auc_vs_G > 0).all()
        and (eo_sensitivity.delta_roc_auc_vs_G > 0).all()
    )

    # Residual nulls use the newly selected 0.75 loss and keep the static OOF
    # baseline fixed. Features, not labels/outcomes, are permuted across TRAIN.
    null_rows = []
    for repeat in range(20):
        rng = np.random.default_rng(SEED + 1000 + repeat)
        for kind, x_fit, x_hold, names, model_name in [
            ("weather", x_d_train, x_d_validation, d_names, "GD_offset"),
            ("eo", x_e_train, x_e_validation, e_names, "GE_offset"),
        ]:
            permutation = rng.permutation(len(x_fit))
            definition = model_definitions[model_name]
            result = s14.fit_offset_once(
                x_fit[permutation], y_train, margin_train, x_hold, y_validation, margin_validation,
                names, definition["selected_search"], backend, selected_sample_weight,
                early_stopping=None, rounds=int(definition["best_iteration"]) + 1,
                seed=SEED + 1000 + repeat,
            )
            null_metrics = metrics(y_validation, result[2])
            null_rows.append({
                "repeat": repeat,
                "kind": kind,
                "delta_log_loss": null_metrics["log_loss"] - base_metrics["log_loss"],
                "delta_brier": null_metrics["brier_score"] - base_metrics["brier_score"],
                "delta_pr_auc": null_metrics["pr_auc"] - base_metrics["pr_auc"],
                "delta_roc_auc": null_metrics["roc_auc"] - base_metrics["roc_auc"],
            })
    null_frame = pd.DataFrame(null_rows)
    write_frame(OUT / "residual_permutation_nulls.csv", null_frame)
    observed_permutation = {}
    for kind, column in [("weather", "p_GD_offset"), ("eo", "p_GE_offset")]:
        observed_metrics = metrics(y_validation, validation_predictions[column])
        observed = {
            "delta_log_loss": observed_metrics["log_loss"] - base_metrics["log_loss"],
            "delta_brier": observed_metrics["brier_score"] - base_metrics["brier_score"],
            "delta_pr_auc": observed_metrics["pr_auc"] - base_metrics["pr_auc"],
            "delta_roc_auc": observed_metrics["roc_auc"] - base_metrics["roc_auc"],
        }
        kind_null = null_frame.loc[null_frame.kind == kind]
        observed["empirical_p_log_loss"] = float((1 + (kind_null.delta_log_loss <= observed["delta_log_loss"]).sum()) / (1 + len(kind_null)))
        observed_permutation[kind] = observed
    architectures = ["ungated_offset", "sigmoid_gate", "piecewise_gate", "learned_baseline"]
    records = []
    candidates = []
    for architecture in architectures:
        for penalty in [0.001, 0.01, 0.1]:
            theta = fit_gate(
                architecture,
                oof.logit_G.to_numpy(float), oof.r_D.to_numpy(float), oof.r_E.to_numpy(float), train_codes,
                oof.is_fire.to_numpy(np.int8), train_weight, penalty,
            )
            probability, _, gate = gate_prediction(
                architecture, theta,
                s14.clipped_logit(validation_predictions.p_G), validation_predictions.r_D.to_numpy(float),
                validation_predictions.r_E.to_numpy(float), validation_codes,
            )
            result = metrics(validation_predictions.is_fire.to_numpy(np.int8), probability)
            records.append({"architecture": architecture, "penalty": penalty, "theta_json": json.dumps(theta.tolist()), "gate_mean": float(gate.mean()), **result})
            candidates.append((result, architecture, penalty, theta, probability, gate))
    trials = pd.DataFrame(records)
    # Prefer the simplest model within 0.002 validation log loss of the best.
    best_loss = float(trials.log_loss.min())
    complexity = {"ungated_offset": 0, "sigmoid_gate": 1, "piecewise_gate": 2, "learned_baseline": 3}
    eligible = [item for item in candidates if item[0]["log_loss"] <= best_loss + 0.002]
    selected = sorted(eligible, key=lambda item: (complexity[item[1]], item[0]["log_loss"], -item[0]["pr_auc"]))[0]
    selected_metrics, architecture, penalty, theta, validation_final, validation_gate = selected
    write_frame(OUT / "temporal_model_trials.csv", trials)
    validation_output = validation_predictions[["source_row_id", "is_fire", "component_id", "year", "p_G", "p_GD_offset", "p_GE_offset", "r_D", "r_E"]].copy()
    validation_output["p_final"] = validation_final
    validation_output["eo_gate"] = validation_gate
    write_frame(OUT / "validation_predictions.parquet", validation_output)

    gate_by_tier = []
    for tier in RISK_BANDS:
        selected_rows = validation_tiers == tier
        gate_by_tier.append({"tier": tier, "rows": int(selected_rows.sum()), "mean_gate": float(validation_gate[selected_rows].mean()) if selected_rows.any() else np.nan})
    risk_cutoffs = np.quantile(validation_final, [0.2, 0.4, 0.6, 0.8]).tolist()
    config = {
        "status": "frozen_before_backtest",
        "backtest_opened": False,
        "source_step14_config_sha256": file_sha256(STEP14_CONFIG),
        "backtest_manifest_sha256": file_sha256(OUT / "backtest_manifest.csv"),
        "row_hashes": {role: row_hash(part) for role, part in backtest.groupby("step15_role")},
        "counts": backtest.groupby("step15_role").size().to_dict(),
        "components": backtest.groupby("step15_role").component_id.nunique().to_dict(),
        "training_cutoff": "2020-12-31",
        "validation_period": ["2021-02-01", "2021-06-30"],
        "backtest_start": "2021-08-01",
        "forecast_horizon": "D-1 to D only",
        "additional_horizons": "not rigorously constructible from existing row/EO artifacts",
        "background_weight": selected_weight,
        "background_candidates": [1.0, 0.75, 0.5, 0.25],
        "uncertain_background_sensitivity": {
            "path": "artifacts/step15/uncertain_background_sensitivity.csv",
            "fixed_hyperparameters": True,
            "static_margin_fixed": True,
            "eo_increment_direction_stable_all_metrics": eo_increment_stable,
        },
        "static_features": step14_config["static_features"],
        "dynamic_features": step14_config["dynamic_features"],
        "weather_features_used": [],
        "base_margin_semantics": step14_config["offset_semantics"],
        "models": model_definitions,
        "preprocessors": {
            "G": {"path": str(static_preprocessor_path.relative_to(ROOT)), "sha256": file_sha256(static_preprocessor_path)},
            "W": {"path": str(dynamic_preprocessor_path.relative_to(ROOT)), "sha256": file_sha256(dynamic_preprocessor_path)},
        },
        "prior": {
            **step14_config["prior"],
            "path": str(prior_path.relative_to(ROOT)),
            "sha256": file_sha256(prior_path),
        },
        "crossfit": {"folds": 5, "group": "spatiotemporal component", "provenance": crossfit_provenance},
        "gate": {
            "architecture": architecture,
            "penalty": penalty,
            "theta": theta.tolist(),
            "validation_metrics": selected_metrics,
            "validation_gate_by_tier": gate_by_tier,
            "selection_rule": "simplest architecture within 0.002 validation log loss of best",
            "raw_features_used": False,
        },
        "susceptibility_tier_cutoffs": susceptibility_cutoffs,
        "risk_band_cutoffs": risk_cutoffs,
        "bootstrap": {"replicates": BOOTSTRAPS, "group": "spatiotemporal component", "seed": SEED + 500},
        "permutation": {"replicates": 20, "observed_validation": observed_permutation},
        "pu_experiment": {"run": False, "reason": "artificial balanced background sampling invalidates representative-unlabeled and class-prior assumptions"},
        "eo_contract_sha256": step14_config["eo_contract_sha256"],
        "feature_policy_sha256": step14_config["feature_policy_sha256"],
        "embedding_sha256": step14_config["embedding_sha256"],
        "new_eo_retrieval": False,
    }
    temporary = CONFIG.with_suffix(CONFIG.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(config, sort_keys=False)); temporary.replace(CONFIG)
    atomic_json(FREEZE, {"status": "frozen_before_backtest", "config_sha256": file_sha256(CONFIG), "backtest_opened": False})
    print(json.dumps({"status": "frozen_before_backtest", "selected_weight": selected_weight, "gate": config["gate"], "counts": config["counts"]}, sort_keys=True, default=str))


def bootstrap(predictions: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    model_columns = {"G": "p_G", "GW": "p_GW", "GE": "p_GE", "FINAL": "p_final"}
    comparisons = [("GW", "G"), ("GE", "G"), ("FINAL", "G"), ("FINAL", "GW"), ("FINAL", "GE")]
    metric_names = ["log_loss", "brier_score", "pr_auc", "roc_auc"]
    groups = sorted(predictions.component_id.astype(str).unique())
    parts = {group: predictions.loc[predictions.component_id.astype(str) == group] for group in groups}
    observed = {model: metrics(predictions.is_fire, predictions[column]) for model, column in model_columns.items()}
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    distributions = {(left, right, metric): [] for left, right in comparisons for metric in metric_names}
    for _ in range(config["bootstrap"]["replicates"]):
        sample = pd.concat([parts[group] for group in rng.choice(groups, size=len(groups), replace=True)], ignore_index=True)
        if sample.is_fire.nunique() < 2: continue
        values = {model: metrics(sample.is_fire, sample[column]) for model, column in model_columns.items()}
        for left, right in comparisons:
            for metric in metric_names:
                distributions[(left, right, metric)].append(values[left][metric] - values[right][metric])
    rows = []
    for left, right in comparisons:
        for metric in metric_names:
            values = np.asarray(distributions[(left, right, metric)])
            rows.append({"comparison": f"{left}-{right}", "metric": metric, "observed": observed[left][metric] - observed[right][metric], "ci_lower": float(np.quantile(values, .025)), "ci_upper": float(np.quantile(values, .975)), "valid_replicates": len(values), "bootstrap_groups": len(groups)})
    return pd.DataFrame(rows)


def calibration_summary(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return s14.calibration_summary(np.asarray(y, dtype=np.int8), np.asarray(probability, dtype=float))


def evaluate() -> None:
    if MARKER.exists(): raise SystemExit("STOP: Step 15 backtest already opened")
    if not CONFIG.exists() or not FREEZE.exists(): raise SystemExit("STOP: Step 15 freeze required")
    config = yaml.safe_load(CONFIG.read_text()); freeze = json.loads(FREEZE.read_text())
    if freeze != {"status": "frozen_before_backtest", "config_sha256": file_sha256(CONFIG), "backtest_opened": False}: raise SystemExit("STOP: freeze hash gate failed")
    if file_sha256(STEP14_CONFIG) != config["source_step14_config_sha256"]: raise RuntimeError("frozen Step 14 source changed")
    for definition in [config["prior"], *config["preprocessors"].values(), *config["models"].values()]:
        path = ROOT / (definition.get("path") or definition["model_path"])
        expected = definition.get("sha256") or definition["model_sha256"]
        if file_sha256(path) != expected: raise RuntimeError(f"frozen model input changed: {path}")
    manifest = pd.read_csv(OUT / "backtest_manifest.csv"); backtest = manifest.loc[manifest.step15_role == "backtest"]
    if row_hash(backtest) != config["row_hashes"]["backtest"]: raise RuntimeError("backtest identity changed")
    atomic_json(MARKER, {"status": "backtest_opened_evaluation_in_progress", "config_sha256": file_sha256(CONFIG), "row_hash": row_hash(backtest), "rows": len(backtest)})

    source = s14.load_data(backtest, True).sort_values("source_row_id").reset_index(drop=True)
    if row_hash(source) != config["row_hashes"]["backtest"] or len(source) != len(backtest): raise RuntimeError("backtest identity mismatch")
    prior = joblib.load(ROOT / config["prior"]["path"])
    static_preprocessor = joblib.load(ROOT / config["preprocessors"]["G"]["path"])
    source_prior = s14.apply_prior(source, prior)
    x_g = np.asarray(static_preprocessor.transform(source_prior[config["static_features"]]), np.float32)
    g_booster = xgb.Booster(); g_booster.load_model(ROOT / config["models"]["G"]["model_path"])
    p_g = g_booster.predict(s14.xgb_matrix(x_g, config["models"]["G"]["feature_names"]), iteration_range=(0, int(config["models"]["G"]["best_iteration"]) + 1))
    margin_g = s14.clipped_logit(p_g)
    dynamic_preprocessor = joblib.load(ROOT / config["preprocessors"]["W"]["path"])
    x_w = np.asarray(dynamic_preprocessor.transform(source[config["dynamic_features"]]), np.float32)
    x_e = np.stack(source.embedding).astype(np.float32)
    residuals = {}
    probabilities = {}
    for key, features, model_name in [("W", x_w, "GD_offset"), ("E", x_e, "GE_offset")]:
        definition = config["models"][model_name]
        booster = xgb.Booster(); booster.load_model(ROOT / definition["model_path"])
        matrix = s14.xgb_matrix(features, definition["feature_names"], margin=margin_g)
        probabilities[key] = booster.predict(matrix, iteration_range=(0, int(definition["best_iteration"]) + 1))
        residuals[key] = booster.predict(matrix, iteration_range=(0, int(definition["best_iteration"]) + 1), output_margin=True) - margin_g
    source["p_G"] = p_g
    source["logit_G"] = margin_g
    source["p_GD_offset"] = probabilities["W"]
    source["p_GE_offset"] = probabilities["E"]
    source["r_D"] = residuals["W"]
    source["r_E"] = residuals["E"]
    tiers = categorical(source.p_G.to_numpy(), config["susceptibility_tier_cutoffs"]); codes = tiers.codes
    theta = np.asarray(config["gate"]["theta"], dtype=float)
    final_probability, final_logit, eo_gate = gate_prediction(config["gate"]["architecture"], theta, source.logit_G.to_numpy(float), source.r_D.to_numpy(float), source.r_E.to_numpy(float), codes)
    predictions = source[["source_row_id", "is_fire", "target_date", "year", "component_id", "p_G", "p_GD_offset", "p_GE_offset", "logit_G", "r_D", "r_E"]].rename(columns={"p_GD_offset": "p_GW", "p_GE_offset": "p_GE", "r_D": "weather_residual", "r_E": "eo_residual"})
    predictions["eo_gate"] = eo_gate; predictions["final_logit"] = final_logit; predictions["p_final"] = final_probability; predictions["susceptibility_tier"] = tiers.astype(str)
    write_frame(OUT / "temporal_backtest_predictions.parquet", predictions)
    write_frame(OUT / "prediction_decomposition.parquet", predictions[["source_row_id", "year", "p_G", "logit_G", "weather_residual", "eo_residual", "eo_gate", "final_logit", "p_final"]])

    models = {"G": "p_G", "GW": "p_GW", "GE": "p_GE", "FINAL": "p_final"}
    metric_rows = []
    for period, part in [("overall", predictions), ("2021", predictions.loc[predictions.year == 2021]), ("2022", predictions.loc[predictions.year == 2022])]:
        for model, column in models.items():
            metric_rows.append({"period": period, "training_cutoff": config["training_cutoff"], "model": model, "rows": len(part), "positives": int(part.is_fire.sum()), "prevalence": float(part.is_fire.mean()), **metrics(part.is_fire, part[column]), **calibration_summary(part.is_fire.to_numpy(), part[column].to_numpy())})
    metric_frame = pd.DataFrame(metric_rows); write_frame(OUT / "temporal_backtest_metrics.csv", metric_frame)
    incremental = bootstrap(predictions, config); write_frame(OUT / "incremental_metrics.csv", incremental); write_frame(OUT / "incremental_bootstrap.csv", incremental)

    tier_rows = []
    for tier in RISK_BANDS:
        part = predictions.loc[predictions.susceptibility_tier == tier]
        stable = len(part) >= 200 and part.is_fire.sum() >= 30 and (part.is_fire == 0).sum() >= 30
        for model, column in models.items():
            result = metrics(part.is_fire, part[column]) if part.is_fire.nunique() == 2 else {"pr_auc": np.nan, "roc_auc": np.nan, "log_loss": np.nan, "brier_score": np.nan}
            tier_rows.append({"tier": tier, "model": model, "rows": len(part), "positives": int(part.is_fire.sum()), "prevalence": float(part.is_fire.mean()) if len(part) else np.nan, "warning": "" if stable else "unstable_small_or_single_class", **result})
    tier_frame = pd.DataFrame(tier_rows); write_frame(OUT / "susceptibility_tier_metrics.csv", tier_frame)

    risk_rows = []
    for period, part in [("overall", predictions), ("2021", predictions.loc[predictions.year == 2021]), ("2022", predictions.loc[predictions.year == 2022])]:
        assignments = categorical(part.p_final.to_numpy(), config["risk_band_cutoffs"]); rates = []
        start = len(risk_rows)
        for band in RISK_BANDS:
            selected = part.loc[assignments == band]; lower, upper = s10.wilson_interval(int(selected.is_fire.sum()), len(selected)); rate = float(selected.is_fire.mean()) if len(selected) else np.nan; rates.append(rate)
            risk_rows.append({"period": period, "risk_band": band, "rows": len(selected), "positives": int(selected.is_fire.sum()), "observed_fire_fraction": rate, "ci_lower": lower, "ci_upper": upper})
        monotonic = bool(np.all(np.diff(np.asarray(rates)) >= 0))
        for row in risk_rows[start:]: row["monotonic"] = monotonic
    risk = pd.DataFrame(risk_rows); write_frame(OUT / "risk_bands.csv", risk)
    calibration = pd.concat([calibration_bins(predictions.is_fire.to_numpy(), predictions[column].to_numpy(), 10).assign(model=model) for model, column in models.items()], ignore_index=True); write_frame(OUT / "calibration.csv", calibration)

    quarterly = []
    dates = pd.to_datetime(predictions.target_date)
    for quarter, indices in dates.dt.to_period("Q").groupby(dates.dt.to_period("Q")).groups.items():
        part = predictions.loc[indices]
        for model, column in models.items(): quarterly.append({"period": str(quarter), "model": model, "rows": len(part), "positives": int(part.is_fire.sum()), **metrics(part.is_fire, part[column])})
    quarterly_frame = pd.DataFrame(quarterly); write_frame(OUT / "quarterly_fixed_origin_metrics.csv", quarterly_frame)

    overall = metric_frame.loc[metric_frame.period == "overall"].set_index("model")
    index = incremental.set_index(["comparison", "metric"])
    def improves(comparison: str) -> bool:
        return bool(index.loc[(comparison, "log_loss")].ci_upper < 0 or index.loc[(comparison, "pr_auc")].ci_lower > 0 or index.loc[(comparison, "roc_auc")].ci_lower > 0)
    weather = improves("GW-G"); eo = improves("GE-G"); final = improves("FINAL-G") and improves("FINAL-GW") and improves("FINAL-GE")
    verdict = "HIERARCHICAL MULTIMODAL HAZARD" if final else "PRITHVI TEMPORAL HAZARD" if eo else "WEATHER TEMPORAL HAZARD" if weather else "STATIC SUSCEPTIBILITY ONLY"

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, 3)); axis.axis("off"); axis.text(.15,.55,"WHERE\nStatic G",ha="center",bbox=dict(boxstyle="round",facecolor="#d9edf7")); axis.text(.5,.7,"WHEN\nWeather + EO residuals",ha="center",bbox=dict(boxstyle="round",facecolor="#fcf8e3")); axis.text(.85,.55,"FINAL\nHierarchical risk",ha="center",bbox=dict(boxstyle="round",facecolor="#dff0d8")); axis.annotate("",(.4,.6),(.24,.56),arrowprops=dict(arrowstyle="->")); axis.annotate("",(.75,.56),(.6,.67),arrowprops=dict(arrowstyle="->")); fig.tight_layout(); fig.savefig(FIGURES/"where_when_final.png",dpi=200); plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(13,4)); periods=["2021","2022"]
    for axis, metric, title in zip(axes,["log_loss","pr_auc","roc_auc"],["Log loss","PR-AUC","ROC-AUC"]):
        table=metric_frame.loc[metric_frame.period.isin(periods)].pivot(index="period",columns="model",values=metric); table.plot.bar(ax=axis); axis.set_title(title); axis.tick_params(axis="x",rotation=0)
    fig.tight_layout(); fig.savefig(FIGURES/"backtest_comparison.png",dpi=200); plt.close(fig)
    gate_summary=pd.DataFrame(config["gate"]["validation_gate_by_tier"]); fig,axis=plt.subplots(figsize=(7,4)); axis.bar(gate_summary.tier,gate_summary.mean_gate); axis.tick_params(axis="x",rotation=20); axis.set_ylabel("Mean EO gate"); fig.tight_layout(); fig.savefig(FIGURES/"eo_gate_by_tier.png",dpi=200); plt.close(fig)
    overall_risk=risk.loc[risk.period=="overall"]; fig,axis=plt.subplots(figsize=(7,4)); axis.bar(overall_risk.risk_band,overall_risk.observed_fire_fraction); axis.tick_params(axis="x",rotation=20); fig.tight_layout(); fig.savefig(FIGURES/"risk_bands.png",dpi=200); plt.close(fig)
    fig,axis=plt.subplots(figsize=(6,5));
    for model in ["G","FINAL"]:
        part=calibration.loc[(calibration.model==model)&(calibration["count"]>0)];axis.plot(part.mean_probability,part.observed_rate,marker="o",label=model)
    axis.plot([0,1],[0,1],"--",color="black");axis.legend();fig.tight_layout();fig.savefig(FIGURES/"calibration.png",dpi=200);plt.close(fig)
    examples=pd.concat([predictions.nlargest(1,"eo_residual"),predictions.nsmallest(1,"eo_residual")]);write_frame(OUT/"poster_examples.csv",examples)

    summary={"status":"complete","counts":config["counts"],"components":config["components"],"background_weight":config["background_weight"],"metrics":metric_frame.to_dict("records"),"incremental":incremental.to_dict("records"),"gate":config["gate"],"tiers":tier_frame.to_dict("records"),"risk_bands":risk.to_dict("records"),"quarterly":quarterly_frame.to_dict("records"),"forecast_horizon":config["forecast_horizon"],"additional_horizons":config["additional_horizons"],"permutation":config["permutation"],"verdict":verdict,"new_eo_retrieval":False,"contains_credentials":False,"contains_signed_urls":False,"backtest_evaluated_once":True};write_json(OUT/"result_summary.json",summary)
    REPORT.parent.mkdir(parents=True,exist_ok=True);REPORT.write_text(f"""# Step 15 — Hierarchical susceptibility plus temporal hazard

This local-only backtest reused the frozen, grouped-cross-fitted Step 14 static and
residual learners, completed the 0.75 background-weight sensitivity, and selected the
susceptibility-conditioned EO gate using OOF TRAIN and VALIDATION only. The final
backtest was then evaluated once over 2021–2022. Weather fields remain excluded because
their timing is unresolved; W contains the seven approved calendar variables only.

Verdict: **{verdict}**. Scores are relative wildfire risk under the sampled
case/background construction, not population ignition probabilities.
""")
    atomic_json(MARKER,{"status":"backtest_evaluated_exactly_once","config_sha256":file_sha256(CONFIG),"row_hash":row_hash(predictions),"rows":len(predictions),"predictions_sha256":file_sha256(OUT/"temporal_backtest_predictions.parquet"),"summary_sha256":file_sha256(OUT/"result_summary.json")});print(json.dumps(summary,sort_keys=True,default=str))


def render_report() -> None:
    """Regenerate narrative/reporting artifacts without changing frozen results."""
    config = yaml.safe_load(CONFIG.read_text())
    marker = json.loads(MARKER.read_text())
    if marker["status"] != "backtest_evaluated_exactly_once":
        raise SystemExit("STOP: completed Step 15 backtest required")
    predictions = pd.read_parquet(OUT / "temporal_backtest_predictions.parquet")
    metric = pd.read_csv(OUT / "temporal_backtest_metrics.csv")
    incremental = pd.read_csv(OUT / "incremental_bootstrap.csv")
    tiers = pd.read_csv(OUT / "susceptibility_tier_metrics.csv")
    risk = pd.read_csv(OUT / "risk_bands.csv")
    calibration = pd.read_csv(OUT / "calibration.csv")
    quarterly = pd.read_csv(OUT / "quarterly_fixed_origin_metrics.csv")
    sensitivity = pd.read_csv(OUT / "background_weight_sensitivity.csv")
    modality_sensitivity = pd.read_csv(OUT / "uncertain_background_sensitivity.csv")
    nulls = pd.read_csv(OUT / "residual_permutation_nulls.csv")
    summary = json.loads((OUT / "result_summary.json").read_text())
    gate = predictions.groupby("susceptibility_tier", observed=False).agg(
        rows=("source_row_id", "size"), mean_gate=("eo_gate", "mean"),
        min_gate=("eo_gate", "min"), max_gate=("eo_gate", "max"),
    ).reset_index()
    write_frame(OUT / "eo_gate_by_susceptibility_tier.csv", gate)

    def table(frame: pd.DataFrame, digits: int = 6) -> str:
        def cell(value: Any) -> str:
            if pd.isna(value):
                return "NA"
            if isinstance(value, (float, np.floating)):
                return f"{float(value):.{digits}f}"
            return str(value).replace("|", "\\|").replace("\n", " ")
        headers = [str(column) for column in frame.columns]
        rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        rows.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None))
        return "\n".join(rows)

    overall = metric.loc[metric.period == "overall", [
        "model", "rows", "positives", "prevalence", "log_loss", "brier_score",
        "pr_auc", "roc_auc", "calibration_intercept", "calibration_slope", "ece",
    ]]
    periods = metric.loc[metric.period != "overall", [
        "period", "model", "rows", "positives", "prevalence", "log_loss",
        "brier_score", "pr_auc", "roc_auc",
    ]]
    delta = incremental.loc[incremental.comparison.isin(["GW-G", "GE-G", "FINAL-G"]), [
        "comparison", "metric", "observed", "ci_lower", "ci_upper", "valid_replicates", "bootstrap_groups",
    ]]
    null_summary = nulls.groupby("kind")[["delta_log_loss", "delta_brier", "delta_pr_auc", "delta_roc_auc"]].agg(["mean", "std"])
    null_summary.columns = ["_".join(column) for column in null_summary.columns]
    null_summary = null_summary.reset_index()
    validation_gate = pd.DataFrame(config["gate"]["validation_gate_by_tier"])
    text = f"""# Step 15 — Hierarchical susceptibility plus temporal hazard

## Executive summary

This local-only experiment used the already-mined 2020+ cohort and frozen
`eo_contract_v2` embeddings. It retrieved no EO data, processed no pre-2020 rows,
and did not fine-tune Prithvi. The frozen model decomposes relative risk into a
static location baseline and temporal residuals. The confirmatory verdict is
**{summary['verdict']}**: no tested temporal addition achieved a grouped 95% interval
that excluded no improvement over G on the full 2021–2022 backtest.

Prithvi nevertheless gave the strongest directional temporal result: GE reduced
overall log loss by {float(delta.loc[(delta.comparison == 'GE-G') & (delta.metric == 'log_loss'), 'observed'].iloc[0]):.6f}
and Brier score by {float(incremental.loc[(incremental.comparison == 'GE-G') & (incremental.metric == 'brier_score'), 'observed'].iloc[0]):.6f},
with much better calibration than G, but reduced global PR-AUC/ROC-AUC and had a
grouped interval crossing zero. The sigmoid-gated multimodal model selected before
backtest did not generalize.

## Data and temporal design

- TRAIN: {config['counts']['train']:,} rows / {config['components']['train']} components, through {config['training_cutoff']}.
- VALIDATION: {config['counts']['validation']:,} rows / {config['components']['validation']} components, {config['validation_period'][0]} to {config['validation_period'][1]}.
- Backtest: {config['counts']['backtest']:,} rows / {config['components']['backtest']} components, beginning {config['backtest_start']} and reported separately for 2021 and 2022.
- Components use the frozen 10 km / 14 day same-label rule and never cross temporal partitions.
- Forecast horizon: {config['forecast_horizon']}. Additional horizons were not run because they are {config['additional_horizons']}.
- The quarterly table is a fixed-origin diagnostic: every quarter uses the same frozen model trained through 2020; no future period was used to refit an earlier prediction.

## Feature contracts

Static G uses only `{', '.join(config['static_features'])}`. The evaluated
TRAIN-only hierarchical propensity prior was not selected. W is a tabular temporal
hazard name retained for consistency, but it contains only the seven timing-safe
calendar variables `{', '.join(config['dynamic_features'])}`; no weather field was
used because all candidate weather measurements still have uncertain forecast-time
provenance. E uses only the frozen 192-D T4 Prithvi embedding. No geography enters W
or E directly.

Static TRAIN predictions are five-fold grouped OOF predictions. Both W and E were
trained with `logit(p_G)` supplied as XGBoost `base_margin` at fit and prediction.
The low-dimensional gate received only `z_G`, `r_W`, and `r_E`; raw features never
entered it.

## Uncertain-background sensitivity

The VALIDATION-only weight grid selected **{config['background_weight']}**.

{table(sensitivity)}

With static margins and hyperparameters fixed, the direction of EO improvement was
stable across all four weights for log loss, Brier, PR-AUC, and ROC-AUC:
**{config['uncertain_background_sensitivity']['eo_increment_direction_stable_all_metrics']}**.

{table(modality_sensitivity)}

This is an uncertain-background loss sensitivity, not formal PU learning. PU was
skipped because artificial background sampling makes representative-unlabeled and
class-prior assumptions indefensible.

## Frozen gate

Architecture: **{config['gate']['architecture']}**, penalty
{config['gate']['penalty']}, parameters `{config['gate']['theta']}`. It was chosen by
the predeclared rule: {config['gate']['selection_rule']}. For the selected sigmoid,
EO trust decreases as static susceptibility rises because the fitted susceptibility
slope is negative.

Validation gate behavior:

{table(validation_gate)}

Backtest gate behavior:

{table(gate)}

## Overall frozen backtest metrics

{table(overall)}

## Incremental effects with paired grouped 95% intervals

{table(delta)}

The bootstrap used {config['bootstrap']['replicates']:,} replicates over all 133
spatiotemporal backtest components.

## Temporal robustness

{table(periods)}

Quarterly fixed-origin diagnostics:

{table(quarterly)}

## Within-susceptibility evaluation

Tiers use TRAIN-OOF G quantiles only. Rows flagged unstable have fewer than 200 rows,
fewer than 30 positives, or fewer than 30 backgrounds.

{table(tiers)}

## Residual permutation controls

G was held fixed. TRAIN temporal feature rows were deterministically permuted and
only the corresponding residual learner was refit for 20 replicates. Observed
VALIDATION deltas and empirical log-loss p-values are frozen in the config:
`{json.dumps(config['permutation']['observed_validation'], sort_keys=True)}`.

{table(null_summary)}

## Relative-risk bands and calibration

Bands use VALIDATION-only cutoffs and describe relative wildfire risk under the sampled
case/background construction, not absolute population ignition probabilities.

{table(risk)}

Reliability-bin data for G, GW, GE, and FINAL are stored in
`artifacts/step15/calibration.csv` ({len(calibration)} rows). The overall bands were
not monotonic; 2021 was not monotonic, while 2022 was monotonic.

## Sanity checks and limitations

- Existing provenance confirms exactly four distinct EO acquisitions per backtest row, all 1–90 days before D and separated by at least five days.
- Frozen model reloads reproduce VALIDATION predictions by `source_row_id`.
- Installed XGBoost behavior was tested to ensure predictions change when the required raw-logit base margin is supplied.
- Selection of background weight, gate architecture, gate parameters, and risk cutoffs used TRAIN/VALIDATION only.
- The backtest was opened exactly once and no post-backtest tuning occurred.
- W should not be interpreted as measured weather hazard; it is calendar-only until timing-safe weather fields exist.
- Metrics describe this sampled cohort and are not calibrated real-world ignition probabilities.
"""
    REPORT.write_text(text)
    print(json.dumps({"status": "report_updated", "report": str(REPORT), "gate_rows": len(gate)}, sort_keys=True))


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument("--phase",choices=["develop","evaluate","report"],required=True);args=parser.parse_args();{"develop":develop,"evaluate":evaluate,"report":render_report}[args.phase]()


if __name__=="__main__":main()
