"""Regression checks for the frozen Step 12 design and one-time TEST result."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "step12"
CONFIG = ROOT / "configs" / "step12_two_stage_final_models.yaml"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_step12_split_is_frozen_and_component_atomic() -> None:
    summary = json.loads((ARTIFACTS / "design_summary.json").read_text())
    assert summary["counts"]["train"]["rows"] == 77_916
    assert summary["counts"]["validation"]["rows"] == 3_273
    assert summary["counts"]["test"]["rows"] == 12_539
    assert sum(v["components"] for v in summary["counts"].values()) == 1_060
    assert summary["test_metrics_opened"] is False

    split = pd.read_csv(ARTIFACTS / "split_manifest.csv")
    assert split.groupby("component_id")["split"].nunique().max() == 1
    assert split.groupby("split").size().to_dict() == {
        "test": 12_539,
        "train": 77_916,
        "validation": 3_273,
    }


def test_step12_models_remain_frozen_and_test_was_evaluated_once() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    marker = json.loads((ARTIFACTS / "model_freeze.json").read_text())
    test_marker = json.loads((ARTIFACTS / "test_opened_once.json").read_text())
    assert config["status"] == "frozen_before_test"
    assert config["test_opened"] is False
    assert marker["test_opened"] is False
    assert marker["config_sha256"] == _sha256(CONFIG)
    assert test_marker["status"] == "test_evaluated_exactly_once"
    assert test_marker["config_sha256"] == _sha256(CONFIG)
    assert test_marker["test_rows"] == 12_539
    assert test_marker["summary_sha256"] == _sha256(ARTIFACTS / "result_summary.json")
    assert test_marker["predictions_sha256"] == _sha256(ARTIFACTS / "test_predictions.parquet")


def test_step12_equal_tuning_budgets_and_failed_permutation_gate() -> None:
    trials = pd.read_csv(ARTIFACTS / "model_trials.csv")
    assert trials.groupby("model").size().to_dict() == {"D": 24, "E": 24, "G": 24}

    permutations = pd.read_csv(ARTIFACTS / "permutation_controls_uniform.csv")
    assert permutations.groupby("model").size().to_dict() == {"D": 30, "E": 30}
    assert set(permutations["weighting"]) == {"uniform"}

    audit = json.loads((ARTIFACTS / "permutation_audit.json").read_text())
    assert audit["status"] == "FAIL"
    assert audit["clean"] is False
    assert audit["test_opened"] is False
    assert 0.45 <= audit["summary"]["D"]["mean_roc"] <= 0.55
    assert not 0.45 <= audit["summary"]["E"]["mean_roc"] <= 0.55


def test_step12_final_outputs_are_complete_and_predeclared() -> None:
    predictions = pd.read_parquet(ARTIFACTS / "test_predictions.parquet")
    metrics = pd.read_csv(ARTIFACTS / "test_metrics.csv")
    paired = pd.read_csv(ARTIFACTS / "paired_bootstrap.csv")
    risk = pd.read_csv(ARTIFACTS / "risk_bands.csv")
    strata = pd.read_csv(ARTIFACTS / "stratum_metrics.csv")
    temporal = pd.read_csv(ARTIFACTS / "temporal_metrics.csv")
    calibration = pd.read_csv(ARTIFACTS / "calibration.csv")
    summary = json.loads((ARTIFACTS / "result_summary.json").read_text())

    models = {"G", "D", "E", "GD", "GE", "GDE"}
    assert len(predictions) == predictions.source_row_id.nunique() == 12_539
    assert np.isfinite(predictions[[f"p_{model}" for model in models]].to_numpy()).all()
    assert set(metrics.model) == models
    assert len(paired) == 10
    assert set(paired.comparison) == {"GD-G", "GE-G", "GDE-GD", "GDE-GE", "GDE-G"}
    assert set(paired.metric) == {"pr_auc", "roc_auc"}
    assert set(paired.valid_replicates) == {2_000}
    assert set(paired.bootstrap_groups) == {303}
    assert len(risk) == 5
    assert len(strata) == 20
    assert len(temporal) == 18
    assert len(calibration) == 60
    assert summary["status"] == "complete"
    assert summary["test_evaluated_exactly_once"] is True
    assert summary["new_eo_retrieval"] is False
    assert summary["permutation_control"]["step12b_clean"] is True
    assert summary["contains_credentials"] is False
    assert summary["contains_signed_urls"] is False

    for name in [
        "architecture.png",
        "test_metrics.png",
        "incremental_value.png",
        "risk_bands.png",
        "stratum_robustness.png",
        "static_dynamic_contribution.png",
    ]:
        assert (ARTIFACTS / "figures" / name).is_file()
