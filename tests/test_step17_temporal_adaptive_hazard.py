"""Regression checks for Step 17 past-only temporal adaptation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "step17"
CONFIG = ROOT / "configs" / "step17_temporal_adaptive_hazard_frozen.yaml"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_step17_development_selection_is_frozen_before_2022() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    freeze = json.loads((OUT / "model_freeze.json").read_text())
    trials = pd.read_csv(OUT / "development_trials.csv")
    assert config["status"] == "frozen_before_final_2022"
    assert config["final_2022_opened"] is False
    assert freeze == {
        "status": "frozen_before_final_2022",
        "config_sha256": sha256(CONFIG),
        "final_2022_opened": False,
    }
    assert len(trials) == 160
    assert set(trials.half_life) == {"none", "365d", "180d", "90d"}
    assert set(trials.gate_family) == {"none", "tier_pooled", "smooth_logistic", "monotone_tier"}
    assert set(trials.calibration_method) == {"none", "global_platt", "tier_platt", "isotonic"}
    best = trials.sort_values(["log_loss", "brier_score", "pr_auc"], ascending=[True, True, False]).iloc[0]
    assert config["selected"]["half_life"] == best.half_life
    assert config["selected"]["gate_family"] == best.gate_family
    assert config["selected"]["calibration_method"] == best.calibration_method


def test_step17_development_predictions_and_cutoffs_are_past_only() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    candidates = pd.read_parquet(OUT / "development_recency_predictions.parquet")
    selected = pd.read_parquet(OUT / "development_selected_predictions.parquet")
    manifest = pd.read_csv(OUT / "walk_forward_manifest.csv")
    source_manifest = pd.read_csv(ROOT / "artifacts" / "step15" / "backtest_manifest.csv")
    year = source_manifest.set_index("source_row_id").year
    assert len(candidates) == 4 * 12_771
    assert candidates.source_row_id.nunique() == 12_771
    assert (candidates.source_row_id.map(year) == 2021).all()
    assert len(selected) == selected.source_row_id.nunique() == 12_771
    assert set(manifest.phase) == {"development", "final_backtest"}
    assert len(manifest.loc[manifest.phase == "development"]) == 10
    assert len(manifest.loc[manifest.phase == "final_backtest"]) == 12
    for records in config["development_recency_provenance"].values():
        for record in records:
            assert pd.Timestamp(record["fit_max_date"]) <= pd.Timestamp(record["training_cutoff"])
            assert record["fit_rows"] > 0
    assert len(config["risk_band_cutoffs"]["G"]) == 4
    assert len(config["risk_band_cutoffs"]["GE_ADAPT"]) == 4


def test_step17_drift_reference_and_source_hashes_are_frozen() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    assert sha256(ROOT / config["drift_reference"]["pca_path"]) == config["drift_reference"]["pca_sha256"]
    assert sha256(ROOT / config["drift_reference"]["reference_path"]) == config["drift_reference"]["reference_sha256"]
    assert sha256(ROOT / "configs" / "step15_hierarchical_hazard_frozen.yaml") == config["step15_config_sha256"]
    assert sha256(ROOT / "artifacts" / "step15" / "temporal_backtest_predictions.parquet") == config["step15_predictions_sha256"]
    assert config["new_eo_retrieval"] is False


def test_step17_final_artifacts_are_complete_and_once_only() -> None:
    marker = json.loads((OUT / "final_2022_opened_once.json").read_text())
    summary = json.loads((OUT / "result_summary.json").read_text())
    predictions = pd.read_parquet(OUT / "walk_forward_predictions.parquet")
    blocks = pd.read_csv(OUT / "block_metrics.csv")
    bootstrap = pd.read_csv(OUT / "incremental_bootstrap.csv")
    assert marker["status"] == "final_2022_evaluated_exactly_once"
    assert marker["config_sha256"] == sha256(CONFIG)
    assert marker["predictions_sha256"] == sha256(OUT / "walk_forward_predictions.parquet")
    assert len(predictions) == predictions.source_row_id.nunique() == 10_122
    assert np.isfinite(predictions.filter(regex="^p_").to_numpy()).all()
    assert len(blocks) == 13 * 7
    assert set(blocks.model) == {"G", "GE0", "GE_GATE", "GE_CAL", "GE_GATE_CAL", "GE_RECENT", "GE_ADAPT"}
    assert len(bootstrap) == 24
    assert set(bootstrap.replicates) == {2_000}
    assert set(bootstrap.groups) == {59}
    assert summary["new_eo_retrieval"] is False
    assert summary["models_retuned_after_2022"] is False
    assert summary["final_2022_evaluated_once"] is True


def test_step17_conditional_drift_null_component_and_risk_outputs() -> None:
    tier = pd.read_csv(OUT / "tier_metrics.csv")
    calibration = pd.read_csv(OUT / "calibration_drift.csv")
    drift = pd.read_csv(OUT / "embedding_drift.csv")
    null = pd.read_csv(OUT / "adaptive_nulls.csv")
    component = pd.read_csv(OUT / "component_metrics.csv")
    risk = pd.read_csv(OUT / "risk_bands.csv")
    manifest = pd.read_csv(OUT / "walk_forward_manifest.csv")
    assert {"Very Low", "Low", "Moderate", "High", "Very High"}.issubset(set(tier.tier))
    assert set(calibration.model) == {"G", "GE0", "GE_GATE", "GE_CAL", "GE_GATE_CAL", "GE_RECENT", "GE_ADAPT"}
    assert len(drift) == 12
    assert len(null) == 20
    assert len(component) == 7 and set(component.components) == {59}
    assert len(risk) == 10 and set(risk.model) == {"G", "GE_ADAPT"}
    assert manifest.loc[manifest.phase == "final_backtest", "prevalence"].notna().all()


def test_step17_report_figures_and_no_external_retrieval() -> None:
    report = ROOT / "reports" / "step17_temporal_adaptive_hazard.md"
    assert report.is_file()
    for name in [
        "architecture.png", "walk_forward_timeline.png", "incremental_log_loss.png",
        "gate_by_tier.png", "metrics_through_time.png", "risk_bands.png",
    ]:
        assert (OUT / "figures" / name).is_file()
    script = (ROOT / "scripts" / "run_step17_temporal_adaptive_hazard.py").read_text()
    assert "earthaccess" not in script
    assert "planetary_computer" not in script
    for path in [CONFIG, OUT / "result_summary.json", report]:
        text = path.read_text()
        assert "EARTHDATA_PASSWORD" not in text
        assert "Authorization:" not in text
        assert "sig=" not in text.lower()

