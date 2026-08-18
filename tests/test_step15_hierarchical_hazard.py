"""Regression checks for Step 15 hierarchical temporal-hazard backtest."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_step15_hierarchical_hazard as step15  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "step15"
CONFIG = ROOT / "configs" / "step15_hierarchical_hazard_frozen.yaml"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_step15_development_design_and_loss_are_frozen() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    assert config["counts"] == {"train": 77_916, "validation": 5_176, "backtest": 17_717}
    assert config["components"] == {"train": 538, "validation": 125, "backtest": 133}
    assert config["background_candidates"] == [1.0, 0.75, 0.5, 0.25]
    assert config["background_weight"] == 0.75
    sensitivity = pd.read_csv(OUT / "background_weight_sensitivity.csv")
    assert set(sensitivity.background_weight) == {1.0, 0.75, 0.5, 0.25}
    assert float(sensitivity.sort_values(["log_loss", "pr_auc"]).iloc[0].background_weight) == 0.75
    modality = pd.read_csv(OUT / "uncertain_background_sensitivity.csv")
    assert len(modality) == 8
    assert set(modality.modality) == {"weather", "eo"}
    assert (modality.loc[modality.modality == "eo", "delta_log_loss_vs_G"] < 0).all()
    assert config["uncertain_background_sensitivity"]["eo_increment_direction_stable_all_metrics"] is True
    assert config["weather_features_used"] == []
    assert config["dynamic_features"] == [
        "is_holiday", "day_of_week", "day_of_year", "is_weekend", "year", "month", "season"
    ]


def test_step15_oof_and_gate_development_are_leakage_safe() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    g = pd.read_parquet(OUT / "static_oof_predictions.parquet")
    residual = pd.read_parquet(OUT / "residual_oof_predictions.parquet")
    validation = pd.read_parquet(OUT / "validation_predictions.parquet")
    assert len(g) == g.source_row_id.nunique() == 77_916
    assert len(residual) == residual.source_row_id.nunique() == 77_916
    assert len(validation) == validation.source_row_id.nunique() == 5_176
    assert g.groupby("component_id").fold.nunique().max() == 1
    assert np.isfinite(g[["p_G", "logit_G"]].to_numpy()).all()
    assert np.isfinite(residual[["p_GD_offset", "p_GE_offset", "r_D", "r_E"]].to_numpy()).all()
    assert np.isfinite(validation[["p_G", "p_GD_offset", "p_GE_offset", "p_final", "eo_gate"]].to_numpy()).all()
    assert config["gate"]["architecture"] in {"ungated_offset", "sigmoid_gate", "piecewise_gate", "learned_baseline"}
    assert config["gate"]["raw_features_used"] is False
    assert len(pd.read_csv(OUT / "temporal_model_trials.csv")) == 12
    assert not (OUT / "backtest_opened_once.json").exists() or json.loads((OUT / "backtest_opened_once.json").read_text())["status"] == "backtest_evaluated_exactly_once"


def test_step15_model_hashes_and_offset_contract_are_frozen() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    freeze = json.loads((OUT / "model_freeze.json").read_text())
    assert freeze["config_sha256"] == sha256(CONFIG)
    assert config["base_margin_semantics"]["training"] == "DMatrix base_margin=clipped logit_G"
    assert config["base_margin_semantics"]["prediction"] == "DMatrix base_margin=clipped logit_G"
    for definition in [config["prior"], *config["preprocessors"].values(), *config["models"].values()]:
        path = ROOT / (definition.get("path") or definition["model_path"])
        assert sha256(path) == (definition.get("sha256") or definition["model_sha256"])
    source = (ROOT / "scripts" / "run_step15_hierarchical_hazard.py").read_text()
    assert "margin=margin_g" in source
    assert "base_margin" in (ROOT / "scripts" / "run_step14_residual_hazard.py").read_text()


def test_step15_installed_xgboost_base_margin_changes_prediction() -> None:
    x = np.zeros((8, 1), np.float32)
    y = np.array([0, 1] * 4, np.float32)
    margin = np.linspace(-2, 2, len(y))
    train = xgb.DMatrix(x, label=y, base_margin=margin, feature_names=["x"])
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 1, "eta": 0.1, "seed": 15}, train, num_boost_round=2)
    with_margin = booster.predict(xgb.DMatrix(x, base_margin=margin, feature_names=["x"]))
    without_margin = booster.predict(xgb.DMatrix(x, feature_names=["x"]))
    assert not np.allclose(with_margin, without_margin)


def test_step15_existing_eo_provenance_obeys_temporal_contract() -> None:
    manifest = pd.read_csv(OUT / "backtest_manifest.csv")
    ids = set(manifest.loc[manifest.step15_role == "backtest", "source_row_id"].astype(int))
    provenance = pd.read_parquet(ROOT / "artifacts" / "step9" / "v2_full_provenance.parquet")
    provenance = provenance.loc[provenance.source_row_id.isin(ids)].copy()
    assert provenance.source_row_id.nunique() == len(ids) == 17_717
    assert (provenance.groupby("source_row_id").size() == 4).all()
    assert (provenance.groupby("source_row_id").product_id.nunique() == 4).all()
    assert provenance.days_before_target.between(1, 90).all()
    provenance["acquisition_date"] = pd.to_datetime(provenance.acquisition_date)
    gaps = provenance.sort_values(["source_row_id", "acquisition_date"]).groupby("source_row_id").acquisition_date.diff().dt.days.dropna()
    assert (gaps >= 5).all()


def test_step15_frozen_models_reproduce_validation_predictions_by_id() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    manifest = pd.read_csv(OUT / "backtest_manifest.csv")
    validation_ids = manifest.loc[manifest.step15_role == "validation"]
    frame = step15.s14.load_data(validation_ids, True).sort_values("source_row_id").reset_index(drop=True)
    expected = pd.read_parquet(OUT / "validation_predictions.parquet").sort_values("source_row_id").reset_index(drop=True)
    assert np.array_equal(frame.source_row_id.to_numpy(), expected.source_row_id.to_numpy())
    prior = step15.joblib.load(ROOT / config["prior"]["path"])
    preprocessor = step15.joblib.load(ROOT / config["preprocessors"]["G"]["path"])
    x_g = np.asarray(preprocessor.transform(step15.s14.apply_prior(frame, prior)[config["static_features"]]), np.float32)
    g = xgb.Booster(); g.load_model(ROOT / config["models"]["G"]["model_path"])
    p_g = g.predict(step15.s14.xgb_matrix(x_g, config["models"]["G"]["feature_names"]), iteration_range=(0, config["models"]["G"]["best_iteration"] + 1))
    assert np.allclose(p_g, expected.p_G, atol=1e-7)
    margin = step15.s14.clipped_logit(p_g)
    dynamic = step15.joblib.load(ROOT / config["preprocessors"]["W"]["path"])
    matrices = {
        "p_GD_offset": np.asarray(dynamic.transform(frame[config["dynamic_features"]]), np.float32),
        "p_GE_offset": np.stack(frame.embedding).astype(np.float32),
    }
    for column, model_name in [("p_GD_offset", "GD_offset"), ("p_GE_offset", "GE_offset")]:
        definition = config["models"][model_name]
        booster = xgb.Booster(); booster.load_model(ROOT / definition["model_path"])
        matrix = step15.s14.xgb_matrix(matrices[column], definition["feature_names"], margin=margin)
        prediction = booster.predict(matrix, iteration_range=(0, definition["best_iteration"] + 1))
        assert np.allclose(prediction, expected[column], atol=1e-7)


def test_step15_final_backtest_artifacts_are_complete() -> None:
    marker = json.loads((OUT / "backtest_opened_once.json").read_text())
    predictions = pd.read_parquet(OUT / "temporal_backtest_predictions.parquet")
    decomposition = pd.read_parquet(OUT / "prediction_decomposition.parquet")
    metric = pd.read_csv(OUT / "temporal_backtest_metrics.csv")
    incremental = pd.read_csv(OUT / "incremental_bootstrap.csv")
    tiers = pd.read_csv(OUT / "susceptibility_tier_metrics.csv")
    risk = pd.read_csv(OUT / "risk_bands.csv")
    calibration = pd.read_csv(OUT / "calibration.csv")
    quarterly = pd.read_csv(OUT / "quarterly_fixed_origin_metrics.csv")
    summary = json.loads((OUT / "result_summary.json").read_text())
    assert marker["status"] == "backtest_evaluated_exactly_once"
    assert marker["config_sha256"] == sha256(CONFIG)
    assert len(predictions) == predictions.source_row_id.nunique() == 17_717
    assert len(decomposition) == 17_717
    assert np.isfinite(predictions[["p_G", "p_GW", "p_GE", "p_final", "eo_gate"]].to_numpy()).all()
    assert len(metric) == 12 and set(metric.model) == {"G", "GW", "GE", "FINAL"}
    assert len(incremental) == 20 and set(incremental.valid_replicates) == {2_000}
    assert set(incremental.bootstrap_groups) == {133}
    assert len(tiers) == 20
    assert len(risk) == 15
    assert len(calibration) == 40
    assert len(quarterly) == 24
    assert summary["new_eo_retrieval"] is False
    assert summary["contains_credentials"] is False
    assert summary["contains_signed_urls"] is False
    assert summary["backtest_evaluated_once"] is True


def test_step15_required_report_and_figures_exist() -> None:
    for name in ["where_when_final.png", "backtest_comparison.png", "eo_gate_by_tier.png", "risk_bands.png", "calibration.png"]:
        assert (OUT / "figures" / name).is_file()
    report = ROOT / "reports" / "step15_hierarchical_temporal_hazard.md"
    assert report.is_file()
    assert "relative wildfire risk" in report.read_text()


def test_step15_outputs_contain_no_secret_material() -> None:
    for path in [CONFIG, ROOT / "reports" / "step15_hierarchical_temporal_hazard.md", OUT / "result_summary.json"]:
        text = path.read_text()
        assert "EARTHDATA_PASSWORD" not in text
        assert "Authorization:" not in text
        assert "sig=" not in text.lower()
