"""Freeze, leakage, and artifact checks for the final Step 19 gate experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit, logit


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "step19"
CONFIG = ROOT / "configs" / "step19_final_monotone_gate.yaml"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_step19_freeze_precedes_and_binds_final_2022() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    freeze = json.loads((OUT / "pre_2022_freeze.json").read_text())
    marker = json.loads((OUT / "final_2022_opened_once.json").read_text())
    assert config["status"] == "frozen_before_final_2022"
    assert config["final_2022_opened"] is False
    assert freeze["status"] == "frozen_before_final_2022"
    assert freeze["final_2022_opened"] is False
    assert freeze["config_sha256"] == marker["config_sha256"] == sha256(CONFIG)
    assert marker["status"] == "final_2022_evaluated_exactly_once"
    assert marker["post_2022_retuning"] is False
    assert marker["predictions_sha256"] == sha256(OUT / "final_predictions.parquet")
    assert marker["result_summary_sha256"] == sha256(OUT / "result_summary.json")


def test_step19_development_selection_did_not_force_a_gate() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    trials = pd.read_csv(OUT / "gate_trials.csv")
    development = pd.read_parquet(OUT / "development_predictions.parquet")
    assert len(trials) == 6
    assert set(trials.family) == {"piecewise_monotone", "smooth_monotone"}
    assert set(trials.pooling_penalty) == {0.1, 1.0, 10.0}
    assert not trials.stability_pass.any()
    assert (trials.months_better_than_reference == 0).all()
    assert config["selected"] == {
        "family": "GE0", "pooling_penalty": 0.0,
        "parameters": {"gamma": 1.0}, "development_trial": None,
    }
    assert len(development) == development.source_row_id.nunique() == 12_771
    assert set(development.target_date.dt.year) == {2021}
    np.testing.assert_allclose(development.p_gate_final_fit, development.p_GE0, rtol=0, atol=1e-12)


def test_step19_final_predictions_have_exact_frozen_gate_identity() -> None:
    frame = pd.read_parquet(OUT / "final_predictions.parquet")
    marker = json.loads((OUT / "final_2022_opened_once.json").read_text())
    assert len(frame) == frame.source_row_id.nunique() == marker["rows"] == 10_122
    assert set(frame.target_date.dt.year) == {2022}
    assert np.isfinite(frame[["p_G", "p_GE0", "r_E", "gamma", "p_gate"]]).all().all()
    np.testing.assert_allclose(frame.gamma, 1.0, rtol=0, atol=0)
    np.testing.assert_allclose(frame.p_gate, frame.p_GE0, rtol=0, atol=2e-15)
    expected = expit(logit(np.clip(frame.p_G, 1e-6, 1 - 1e-6)) + frame.gamma * frame.r_E)
    np.testing.assert_allclose(frame.p_gate, expected, rtol=0, atol=2e-12)
    assert set(frame.confidence_quintile.astype(str)) == {"Q1", "Q2", "Q3", "Q4", "Q5"}
    assert set(frame.susceptibility_tier.astype(str)) == {"Very Low", "Low", "Moderate", "High", "Very High"}


def test_step19_metrics_bootstrap_and_temporal_outputs_are_complete() -> None:
    cumulative = pd.read_csv(OUT / "cumulative_metrics.csv")
    monthly = pd.read_csv(OUT / "monthly_metrics.csv")
    tiers = pd.read_csv(OUT / "tier_metrics.csv")
    bootstrap = pd.read_csv(OUT / "incremental_bootstrap.csv")
    summary = json.loads((OUT / "result_summary.json").read_text())
    assert set(cumulative.model) == {"G", "GE0", "GE_GATE_FINAL"}
    ge0 = cumulative.set_index("model").loc["GE0"]
    gate = cumulative.set_index("model").loc["GE_GATE_FINAL"]
    np.testing.assert_allclose(gate[["log_loss", "brier_score", "pr_auc", "roc_auc"]],
                               ge0[["log_loss", "brier_score", "pr_auc", "roc_auc"]], rtol=0, atol=1e-15)
    assert len(monthly) == 12 and monthly.period.nunique() == 12
    assert np.allclose(monthly.gate_minus_GE0_log_loss, 0, rtol=0, atol=2e-15)
    assert len(tiers) == 5 and set(tiers.susceptibility_tier) == {"Very Low", "Low", "Moderate", "High", "Very High"}
    np.testing.assert_allclose(tiers.mean_gamma, 1.0, rtol=0, atol=0)
    assert len(bootstrap) == 8 and set(bootstrap.replicates) == {2000} and set(bootstrap.groups) == {59}
    assert summary["verdict"] == "GATING FAILS"
    assert summary["months_improved"] == 6 and summary["months_harmed"] == 6
    assert summary["longest_improvement_streak"] == 4
    assert summary["post_2022_retuning"] is False


def test_step19_calibration_null_rescue_and_risk_outputs() -> None:
    calibration = pd.read_csv(OUT / "calibration.csv")
    nulls = pd.read_csv(OUT / "permutation_nulls.csv")
    rescue = pd.read_csv(OUT / "error_rescue.csv")
    risk = pd.read_csv(OUT / "risk_bands.csv")
    assert set(calibration.model) == {"G", "GE0", "GE_GATE_FINAL"}
    assert len(nulls) == 100 and nulls.repeat.nunique() == 100
    assert (nulls.mean_gamma == 1.0).all()
    assert (nulls.high_confidence_shrinkage_advantage == 0.0).all()
    assert {"G_uncertain_errors", "G_confident_errors", "G_confident_correct"}.issubset(set(rescue.subset))
    assert len(risk) == 10 and set(risk.model) == {"G", "GE_GATE_FINAL"}
    assert risk.groupby("model").monotonic_nonempty.first().all()


def test_step19_report_figures_and_no_external_access() -> None:
    report = ROOT / "reports" / "step19_final_monotone_gate.md"
    assert report.is_file()
    for name in [
        "gate_weight_vs_confidence.png", "cumulative_2022_metrics.png",
        "confidence_quintile_delta.png", "monthly_2022_delta.png",
        "risk_band_fire_rates.png",
    ]:
        assert (OUT / "figures" / name).is_file()
    script = (ROOT / "scripts" / "run_step19_final_monotone_gate.py").read_text()
    assert "earthaccess" not in script
    assert "planetary_computer" not in script
    config = yaml.safe_load(CONFIG.read_text())
    assert config["new_eo_retrieval"] is False
    assert config["new_embeddings"] is False
    assert config["prithvi_finetuned"] is False
    for path in [CONFIG, OUT / "frozen_gate.json", OUT / "result_summary.json", report]:
        text = path.read_text()
        assert "EARTHDATA_PASSWORD" not in text
        assert "Authorization:" not in text
        assert "sig=" not in text.lower()

