"""Regression checks for the bounded Step 16 regime-shift diagnosis."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "step16"
REPORT = ROOT / "reports" / "step16_2021_2022_regime_shift.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_step16_uses_exact_frozen_step15_backtest() -> None:
    summary = json.loads((OUT / "result_summary.json").read_text())
    marker_path = ROOT / "artifacts" / "step15" / "backtest_opened_once.json"
    marker = json.loads(marker_path.read_text())
    predictions = ROOT / "artifacts" / "step15" / "temporal_backtest_predictions.parquet"
    assert marker["status"] == "backtest_evaluated_exactly_once"
    assert marker["predictions_sha256"] == sha256(predictions)
    assert summary["step15_marker_sha256"] == sha256(marker_path)
    assert summary["counts"] == {"2021": 7_595, "2022": 10_122}
    assert summary["new_eo_retrieval"] is False
    assert summary["models_changed"] is False
    assert summary["eo_contract_changed"] is False


def test_step16_required_distribution_and_susceptibility_outputs() -> None:
    distribution = pd.read_csv(OUT / "year_distribution_comparison.csv")
    susceptibility = pd.read_csv(OUT / "susceptibility_year_comparison.csv")
    assert {"latitude", "longitude", "p_G", "categorical:susceptibility_tier", "count:row"}.issubset(set(distribution.feature))
    assert set(susceptibility.year) == {2021, 2022}
    assert len(susceptibility) == 10
    assert np.allclose(susceptibility.groupby("year").share.sum(), 1.0)
    high_2022 = susceptibility.loc[(susceptibility.year == 2022) & (susceptibility.tier == "Very High")].iloc[0]
    assert high_2022.share > 0.4


def test_step16_embedding_shift_and_year_classifiers_are_complete() -> None:
    shift = json.loads((OUT / "embedding_shift_metrics.json").read_text())
    classifier = pd.read_csv(OUT / "year_classifier_metrics.csv")
    conditional = pd.read_csv(OUT / "conditional_embedding_shift.csv")
    assert shift["counts"] == {"TRAIN": 77_916, "2021": 7_595, "2022": 10_122}
    assert shift["per_dimension_2022_minus_2021"]["mean_absolute_smd"] > 0
    assert shift["mmd_2021_vs_2022"]["sample_per_domain"] == 2_000
    assert set(classifier.representation) == {
        "static", "dynamic_calendar_without_year", "Prithvi_embedding", "G_score", "EO_residual"
    }
    assert classifier.roc_auc.between(0, 1).all()
    assert set(conditional.conditioning) == {"tier", "geography", "class"}


def test_step16_eo_quality_uses_existing_provenance_only() -> None:
    quality = pd.read_csv(OUT / "eo_quality_by_year.csv")
    assert quality.rows.sum() == 17_717
    assert (quality.frames == quality.rows * 4).all()
    assert (quality.candidate_count_mean == 4).all()
    assert (quality.selected_frame_count_mean == 4).all()
    assert (quality.cloud_fraction_available == 0).all()
    assert (quality.S30_only_fraction > 0.998).all()
    assert quality.days_before_mean.between(1, 90).all()
    assert quality.spacing_days_median.ge(5).all()


def test_step16_conditional_residual_calibration_and_drift_outputs() -> None:
    tier = pd.read_csv(OUT / "residual_effect_by_tier.csv")
    group = pd.read_csv(OUT / "residual_effect_by_group.csv")
    calibration = pd.read_csv(OUT / "calibration_by_year.csv")
    drift = pd.read_csv(OUT / "monthly_drift.csv")
    reweighted = pd.read_csv(OUT / "reweighted_year_comparison.csv")
    controls = pd.read_csv(OUT / "control_sampling_by_year.csv")
    assert set(tier.year) == {2021, 2022}
    assert group.stable.sum() >= 8
    assert {"G", "GE", "GE_with_2021_calibration_diagnostic", "GE_with_2022_in_sample_oracle_calibration"}.issubset(set(calibration.model))
    assert set(drift.frequency) == {"month", "quarter"}
    assert "2022Q3" in set(drift.period)
    assert set(reweighted.scheme) == {"native", "tier", "tier_geography", "tier_geography_prevalence"}
    assert len(controls) == 4


def test_step16_report_classifies_root_cause_without_running_fixes() -> None:
    summary = json.loads((OUT / "result_summary.json").read_text())
    text = REPORT.read_text()
    assert summary["root_cause"]["classification"] == "G. MIXED"
    assert len(summary["recommendations_not_run"]) == 3
    assert summary["report_complete"] is True
    assert "STATIC-COMPOSITION SHIFT" in text
    assert "EO INPUT/QUALITY SHIFT — not supported" in text
    assert "proposed only, not run" in text
    assert "No model, split, embedding, EO contract" in text


def test_step16_contains_no_retrieval_or_secret_material() -> None:
    assert not list(OUT.rglob("*.json")) == []
    assert not list(OUT.rglob("*.csv")) == []
    assert not list(OUT.rglob("*.joblib"))
    assert not list(OUT.rglob("*.model"))
    script = (ROOT / "scripts" / "run_step16_regime_shift.py").read_text()
    assert "earthaccess" not in script
    assert "planetary_computer" not in script
    for path in [OUT / "result_summary.json", REPORT]:
        text = path.read_text()
        assert "EARTHDATA_PASSWORD" not in text
        assert "Authorization:" not in text
        assert "sig=" not in text.lower()

