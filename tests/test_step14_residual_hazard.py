"""Regression checks for the frozen Step 14 residual-hazard experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "step14"
CONFIG = ROOT / "configs" / "step14_residual_hazard_frozen.yaml"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_step14_split_and_components_are_frozen() -> None:
    design = json.loads((OUT / "design_summary.json").read_text())
    assert {key: value["rows"] for key, value in design["counts"].items()} == {
        "train": 77_916,
        "validation": 5_176,
        "test": 17_717,
    }
    assert {key: value["components"] for key, value in design["counts"].items()} == {
        "train": 538,
        "validation": 125,
        "test": 133,
    }
    assert design["component_overlap"] == 0
    manifest = pd.read_csv(OUT / "split_manifest.csv")
    assert manifest.groupby("component_id").split.nunique().max() == 1


def test_step14_crossfitting_and_offset_inputs_are_leakage_safe() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    g = pd.read_parquet(OUT / "static_oof_predictions.parquet")
    residual = pd.read_parquet(OUT / "residual_oof_predictions.parquet")
    assert len(g) == g.source_row_id.nunique() == 77_916
    assert len(residual) == residual.source_row_id.nunique() == 77_916
    assert g.groupby("component_id").fold.nunique().max() == 1
    assert np.isfinite(g[["p_G", "logit_G"]].to_numpy()).all()
    assert np.isfinite(residual[["p_GD_offset", "p_GE_offset", "r_D", "r_E"]].to_numpy()).all()
    assert config["offset_semantics"]["verified_locally"] is True
    assert config["offset_semantics"]["training"] == "DMatrix base_margin=clipped logit_G"
    assert config["offset_semantics"]["prediction"] == "DMatrix base_margin=clipped logit_G"
    assert config["dynamic_features"] == [
        "is_holiday", "day_of_week", "day_of_year", "is_weekend", "year", "month", "season"
    ]
    assert config["weather_features_used"] == []


def test_step14_equal_tuning_and_residual_null_budgets() -> None:
    trials = pd.read_csv(OUT / "residual_model_trials.csv")
    assert trials.groupby("model").size().to_dict() == {
        "D": 12,
        "E": 12,
        "G": 12,
        "GD_offset": 12,
        "GE_offset": 12,
    }
    null = pd.read_csv(OUT / "residual_permutation_nulls.csv")
    assert null.groupby("kind").size().to_dict() == {"eo": 20, "tabular": 20}


def test_step14_frozen_hashes_and_exactly_once_marker() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    freeze = json.loads((OUT / "model_freeze.json").read_text())
    marker = json.loads((OUT / "test_opened_once.json").read_text())
    assert freeze["config_sha256"] == sha256(CONFIG)
    assert marker["status"] == "test_evaluated_exactly_once"
    assert marker["config_sha256"] == sha256(CONFIG)
    assert marker["test_rows"] == 17_717
    assert marker["predictions_sha256"] == sha256(OUT / "test_predictions.parquet")
    assert marker["summary_sha256"] == sha256(OUT / "result_summary.json")
    for definition in [config["prior"], *config["preprocessors"].values(), *config["models"].values(), config["meta_model"]]:
        path = ROOT / (definition.get("path") or definition["model_path"])
        expected = definition.get("sha256") or definition["model_sha256"]
        assert sha256(path) == expected


def test_step14_test_artifacts_are_complete() -> None:
    predictions = pd.read_parquet(OUT / "test_predictions.parquet")
    metrics = pd.read_csv(OUT / "base_models.csv")
    incremental = pd.read_csv(OUT / "incremental_bootstrap.csv")
    tiers = pd.read_csv(OUT / "susceptibility_tier_metrics.csv")
    temporal = pd.read_csv(OUT / "temporal_metrics.csv")
    risk = pd.read_csv(OUT / "risk_bands.csv")
    calibration = pd.read_csv(OUT / "calibration.csv")
    summary = json.loads((OUT / "result_summary.json").read_text())
    models = {"G", "D", "E", "GD_offset", "GE_offset", "GDE_residual"}
    assert len(predictions) == predictions.source_row_id.nunique() == 17_717
    assert np.isfinite(predictions[[f"p_{name}" for name in models]].to_numpy()).all()
    assert set(metrics.model) == models
    assert len(incremental) == 20
    assert set(incremental.valid_replicates) == {2_000}
    assert set(incremental.bootstrap_groups) == {133}
    assert len(tiers) == 20
    assert len(temporal) == 8
    assert len(risk) == 10
    assert len(calibration) == 40
    assert summary["test_evaluated_exactly_once"] is True
    assert summary["new_eo_retrieval"] is False
    assert summary["contains_credentials"] is False
    assert summary["contains_signed_urls"] is False
    assert summary["verdict"] == "STATIC SUSCEPTIBILITY ONLY"


def test_step14_required_figures_and_report_exist() -> None:
    for name in ["architecture.png", "performance.png", "incremental.png", "tiers.png", "risk_bands.png", "calibration.png"]:
        assert (OUT / "figures" / name).is_file()
    report = ROOT / "reports" / "step14_residual_dynamic_hazard.md"
    assert report.is_file()
    assert "STATIC SUSCEPTIBILITY ONLY" in report.read_text()
