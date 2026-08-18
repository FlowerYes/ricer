"""Regression and leakage checks for the Step 18 certainty diagnostic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit, logit
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "step18"
CONFIG = ROOT / "configs" / "step18_geographic_certainty_diagnostic.yaml"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_step18_contract_is_local_only_and_train_defined() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    freeze = json.loads((OUT / "analysis_freeze.json").read_text())
    assert config["status"] == "diagnostic_frozen_before_execution"
    assert config["scope"]["years"] == [2021, 2022]
    assert config["scope"]["new_eo_retrieval"] is False
    assert config["scope"]["new_embeddings"] is False
    assert config["certainty"]["cutoffs_source"] == "step15_TRAIN_OOF_G_predictions_only"
    assert freeze["contract_sha256"] == sha256(CONFIG)
    oof = pd.read_parquet(OUT.parent / "step15" / "residual_oof_predictions.parquet", columns=["p_G"])
    expected = np.quantile(np.abs(oof.p_G.to_numpy(float) - 0.5), [0.2, 0.4, 0.6, 0.8])
    np.testing.assert_allclose(freeze["certainty_internal_cutoffs"], expected, rtol=0, atol=1e-12)


def test_step18_row_mapping_probabilities_and_loss_identities() -> None:
    frame = pd.read_parquet(OUT / "row_level_incremental_value.parquet")
    assert len(frame) == frame.source_row_id.nunique() == 22_893
    assert frame.groupby("year").size().to_dict() == {2021: 12_771, 2022: 10_122}
    assert np.isfinite(frame[["p_G", "p_GE", "r_E", "confidence_G", "embedding_novelty"]]).all().all()
    assert frame.p_G.between(0, 1, inclusive="neither").all()
    assert frame.p_GE.between(0, 1, inclusive="neither").all()
    np.testing.assert_allclose(
        frame.p_GE,
        expit(logit(np.clip(frame.p_G, 1e-6, 1 - 1e-6)) + frame.r_E),
        rtol=0,
        atol=2e-6,
    )
    np.testing.assert_allclose(frame.delta_LL, frame.loss_G - frame.loss_GE, rtol=0, atol=1e-12)
    np.testing.assert_allclose(frame.delta_Brier, frame.brier_G - frame.brier_GE, rtol=0, atol=1e-12)
    assert set(frame.certainty_quintile.astype(str)) == {"Q1", "Q2", "Q3", "Q4", "Q5"}
    assert set(frame.susceptibility_tier.astype(str)) == {"Very Low", "Low", "Moderate", "High", "Very High"}


def test_step18_bin_metrics_and_continuous_results_are_reproducible() -> None:
    frame = pd.read_parquet(OUT / "row_level_incremental_value.parquet")
    bins = pd.read_csv(OUT / "certainty_bins.csv")
    tiers = pd.read_csv(OUT / "susceptibility_tiers.csv")
    summary = json.loads((OUT / "result_summary.json").read_text())
    assert bins.rows.sum() == tiers.rows.sum() == len(frame)
    np.testing.assert_allclose(
        bins.log_loss_improvement_G_minus_GE,
        -bins.delta_log_loss_GE_minus_G,
        rtol=0,
        atol=1e-12,
    )
    assert summary["verdict"] == "PARTIALLY SUPPORTED"
    assert summary["criteria_met"] == 3
    assert summary["production_model_retrained"] is False
    assert summary["new_eo_retrieval"] is False
    assert summary["new_embeddings"] is False
    assert np.isclose(summary["continuous_relationship"]["spearman_r"],
                      spearmanr(frame.confidence_G, frame.delta_LL).statistic)
    assert np.isclose(summary["continuous_relationship"]["pearson_r"],
                      pearsonr(frame.confidence_G, frame.delta_LL).statistic)


def test_step18_conditioning_matching_and_null_outputs_are_complete() -> None:
    years = pd.read_csv(OUT / "year_conditioned_effects.csv")
    groups = pd.read_csv(OUT / "group_conditioned_effects.csv")
    rescue = pd.read_csv(OUT / "static_error_rescue.csv")
    residual = pd.read_csv(OUT / "eo_residual_by_certainty.csv")
    drift = pd.read_csv(OUT / "drift_interaction.csv")
    models = pd.read_csv(OUT / "interaction_models.csv")
    nulls = pd.read_csv(OUT / "interaction_permutation_nulls.csv")
    matched = pd.read_csv(OUT / "matched_certainty_analysis.csv")
    assert set(years.year) == {2021, 2022}
    assert len(groups) >= 3
    assert {"G_uncertain_0.4_to_0.6", "G_confident_wrong", "G_confident_correct"}.issubset(set(rescue.subset))
    assert len(residual) == 10
    assert set(drift.certainty_class) == {"low_certainty", "high_certainty"}
    assert set(drift.embedding_shift) == {"familiar", "shifted"}
    assert {"development_delta_LL_confidence_year", "development_fire_logistic"}.issubset(set(models.model))
    assert len(nulls) == 200
    assert nulls.repeat.nunique() == 200
    assert len(matched) > 0 and matched.pair_id.nunique() == len(matched)


def test_step18_report_figures_and_no_external_access() -> None:
    report = ROOT / "reports" / "step18_geographic_certainty_vs_eo_value.md"
    assert report.is_file()
    for name in [
        "certainty_quintile_log_loss.png",
        "certainty_quintile_ranking.png",
        "susceptibility_tier_benefit.png",
        "static_error_rescue.png",
        "year_conditioned_certainty.png",
    ]:
        assert (OUT / "figures" / name).is_file()
    script = (ROOT / "scripts" / "run_step18_geographic_certainty.py").read_text()
    assert "earthaccess" not in script
    assert "planetary_computer" not in script
    for path in [CONFIG, OUT / "analysis_freeze.json", OUT / "result_summary.json", report]:
        text = path.read_text()
        assert "EARTHDATA_PASSWORD" not in text
        assert "Authorization:" not in text
        assert "sig=" not in text.lower()
