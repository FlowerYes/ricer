from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/step11"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_step11_frozen_gates_and_required_artifacts() -> None:
    required = [
        "permutation_repeats.csv", "permutation_summary.csv", "development_oof_predictions.parquet",
        "complementarity_summary.json", "fusion_family_trials.csv", "fresh_matched_cohort.csv",
        "fresh_confirmatory_split.csv", "fresh_validation_predictions.parquet", "fresh_test_predictions.parquet",
        "fresh_test_metrics.csv", "fresh_paired_bootstrap.csv", "fresh_risk_bands.csv", "result_summary.json",
    ]
    for name in required:
        assert (OUT / name).is_file(), name
    config_path = ROOT / "configs/step11_confirmatory_models.yaml"
    marker = json.loads((OUT / "fresh_test_opened_once.json").read_text())
    assert marker["status"] == "fresh_confirmatory_test_evaluated_exactly_once"
    assert marker["config_sha256"] == sha256(config_path)
    assert marker["summary_sha256"] == sha256(OUT / "result_summary.json")
    config = yaml.safe_load(config_path.read_text())
    assert config["status"] == "frozen_before_fresh_confirmatory_test"
    assert config["test_opened"] is False
    assert config["eo_contract_sha256"] == sha256(ROOT / "configs/eo_contract_v2.yaml")


def test_permutation_null_is_repeated_and_clean() -> None:
    repeats = pd.read_csv(OUT / "permutation_repeats.csv")
    summary = pd.read_csv(OUT / "permutation_summary.csv").set_index("mode")
    assert repeats.groupby("mode").size().to_dict() == {
        "global_density": 20, "within_group_density": 20, "global_uniform": 10,
    }
    assert summary.mean_roc_auc.between(.45, .55).all()
    assert ((summary.p05_roc_auc <= .5) & (summary.p95_roc_auc >= .5)).all()
    development = json.loads((OUT / "fusion_development_summary.json").read_text())
    assert development["permutation_clean"] is True
    assert development["test_rows_used_for_selection"] == 0
    assert development["spent_step10_test_metrics_used_for_selection"] is False


def test_fresh_cohort_is_new_disjoint_balanced_and_component_safe() -> None:
    cohort = pd.read_csv(OUT / "fresh_matched_cohort.csv")
    old = set(pd.read_csv(ROOT / "artifacts/step6/model_benchmark/matched_cohort.csv", usecols=["source_row_id"]).source_row_id.astype(int))
    step10 = set(pd.read_csv(ROOT / "artifacts/step10/matched_cohort.csv", usecols=["source_row_id"]).source_row_id.astype(int))
    assert cohort.source_row_id.is_unique
    assert not set(cohort.source_row_id.astype(int)) & (old | step10)
    assert cohort.groupby("component_id").split.nunique().max() == 1
    counts = cohort.split.value_counts().to_dict()
    assert counts == {"train": 2110, "validation": 2022, "test": 1600}
    groups = {split: set(part.supergroup) for split, part in cohort.groupby("split")}
    assert len(groups["test"]) == 10
    assert groups["train"].isdisjoint(groups["validation"])
    assert groups["test"].isdisjoint(groups["train"] | groups["validation"])
    for _, part in cohort.groupby("split"):
        assert int(part.is_fire.sum()) == len(part) // 2


def test_oof_and_fresh_predictions_are_finite_and_scientifically_bounded() -> None:
    oof = pd.read_parquet(OUT / "development_oof_predictions.parquet")
    assert oof.source_row_id.is_unique
    assert (oof.fold >= 0).all()
    assert np.isfinite(oof[["p_A", "p_B"]]).all().all()
    prediction = pd.read_parquet(OUT / "fresh_test_predictions.parquet")
    assert len(prediction) == 1600
    assert prediction.source_row_id.is_unique
    for model in ["G", "A", "B", "F"]:
        values = prediction[f"prob_{model}"].to_numpy(float)
        assert np.isfinite(values).all()
        assert ((values >= 0) & (values <= 1)).all()
    timing = json.loads((OUT / "fresh_eo_timing_audit.json").read_text())
    assert timing["passed"] is True
    assert timing["frames"] == 4 * timing["rows"]
    assert 1 <= timing["days_before_target_min"] <= timing["days_before_target_max"] <= 90


def test_fresh_geography_control_uncertainty_and_no_secrets() -> None:
    metrics = pd.read_csv(OUT / "fresh_test_metrics.csv").set_index("model")
    assert metrics.loc["G", "roc_auc"] < .75
    paired = pd.read_csv(OUT / "fresh_paired_bootstrap.csv")
    for comparison in ["B-A", "F-A", "F-B", "B-G", "F-G"]:
        for metric in ["pr_auc", "roc_auc"]:
            row = paired[(paired.comparison == comparison) & (paired.metric == metric)]
            assert len(row) == 1
            assert int(row.valid_replicates.iloc[0]) == 2000
    summary = json.loads((OUT / "result_summary.json").read_text())
    assert summary["local_only"] is True
    assert summary["new_eo_retrieval"] is False
    assert summary["contains_credentials"] is False
    assert summary["contains_signed_urls"] is False
    for path in [ROOT / "configs/step11_confirmatory_models.yaml", ROOT / "reports/step11_fusion_redesign_confirmatory.md", OUT / "result_summary.json"]:
        text = path.read_text().lower()
        assert "earthdata_password" not in text
        assert "authorization:" not in text
        assert "sig=" not in text
