from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/step10"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_step10_required_artifacts_and_one_time_gate() -> None:
    required = [
        "confirmatory_split.csv",
        "geography_control_diagnostics.csv",
        "matched_cohort.csv",
        "model_trials.csv",
        "validation_predictions.parquet",
        "confirmatory_test_predictions.parquet",
        "paired_bootstrap.csv",
        "stratum_metrics.csv",
        "risk_bands.csv",
        "calibration.csv",
        "result_summary.json",
    ]
    for name in required:
        assert (OUT / name).is_file(), name
    config = ROOT / "configs/step10_confirmatory_models.yaml"
    marker = json.loads((OUT / "confirmatory_test_opened_once.json").read_text())
    assert marker["status"] == "confirmatory_test_evaluated_exactly_once"
    assert marker["config_sha256"] == sha256(config)
    assert (ROOT / "reports/step10_confirmatory_2020plus_benchmark.md").is_file()
    for relative, expected in marker["artifacts"].items():
        assert sha256(ROOT / relative) == expected


def test_confirmatory_split_is_disjoint_balanced_and_exploratory_free() -> None:
    cohort = pd.read_csv(OUT / "confirmatory_split.csv")
    old = pd.read_csv(ROOT / "artifacts/step6/model_benchmark/matched_cohort.csv")
    assert cohort.source_row_id.is_unique
    assert not set(cohort.source_row_id.astype(int)) & set(old.source_row_id.astype(int))
    assert cohort.groupby("component_id").split.nunique().max() == 1
    assert cohort.groupby(["latitude", "longitude", "target_date"]).split.nunique().max() == 1
    counts = cohort.split.value_counts().to_dict()
    assert counts == {"train": 4738, "test": 4398, "validation": 1892}
    for split, part in cohort.groupby("split"):
        assert part.is_fire.value_counts().to_dict()[0] == part.is_fire.value_counts().to_dict()[1]
        assert part.supergroup.nunique() >= 6
    assert set(cohort.loc[cohort.split == "train", "supergroup"]).isdisjoint(
        set(cohort.loc[cohort.split == "validation", "supergroup"])
    )
    assert set(cohort.loc[cohort.split == "test", "supergroup"]).isdisjoint(
        set(cohort.loc[cohort.split != "test", "supergroup"])
    )


def test_frozen_feature_model_and_test_isolation_contract() -> None:
    config_path = ROOT / "configs/step10_confirmatory_models.yaml"
    config = yaml.safe_load(config_path.read_text())
    freeze = json.loads((OUT / "model_freeze.json").read_text())
    assert freeze["config_sha256"] == sha256(config_path)
    assert config["status"] == "frozen_before_confirmatory_test"
    assert config["test_metrics_opened"] is False
    assert config["dynamic_features"] == [
        "is_holiday", "day_of_week", "day_of_year", "is_weekend", "year", "month", "season"
    ]
    assert not set(config["dynamic_features"]) & {
        "latitude", "longitude", "sea_distance", "spatial_group", "station", "stratum", "supergroup"
    }
    assert config["equal_trial_count_per_base_model"] == 24
    trials = pd.read_csv(OUT / "model_trials.csv")
    assert trials.groupby("model").size().to_dict() == {"A": 24, "B": 24}
    assert config["geography_control"]["passed"] is True
    assert config["geography_control"]["maximum_validation_coordinate_static_roc_auc"] < .75


def test_test_predictions_embeddings_timing_and_uncertainty_are_valid() -> None:
    prediction = pd.read_parquet(OUT / "confirmatory_test_predictions.parquet")
    assert len(prediction) == 4398
    assert prediction.source_row_id.is_unique
    for model in ["G", "A", "B", "C", "perm_A", "perm_B"]:
        values = prediction[f"prob_{model}"].to_numpy(float)
        assert np.isfinite(values).all()
        assert ((values >= 0) & (values <= 1)).all()
    timing = json.loads((OUT / "eo_timing_audit.json").read_text())
    assert timing["passed"] is True
    assert timing["failures"] == 0
    assert timing["frames"] == 4 * timing["rows"]
    assert 1 <= timing["days_before_target_min"] <= timing["days_before_target_max"] <= 90
    duplicate = json.loads((OUT / "duplicate_component_audit.json").read_text())
    assert duplicate["passed"] is True
    paired = pd.read_csv(OUT / "paired_bootstrap.csv")
    for comparison in ["B-A", "C-A", "C-B", "B-G", "C-G"]:
        for metric in ["pr_auc", "roc_auc"]:
            row = paired[(paired.comparison == comparison) & (paired.metric == metric)]
            assert len(row) == 1
            assert int(row.valid_replicates.iloc[0]) == 2000


def test_no_credentials_or_signed_urls_in_step10_outputs() -> None:
    summary = json.loads((OUT / "result_summary.json").read_text())
    assert summary["local_only"] is True
    assert summary["new_eo_retrieval"] is False
    assert summary["contains_credentials"] is False
    assert summary["contains_signed_urls"] is False
    assert summary["scientific_verdict"] == "A. NO SIGNAL AFTER GEOGRAPHIC CONTROL"
    needles = ["earthdata_password", "authorization:", "planetarycomputer.io/api/sas", "sig="]
    for path in [
        ROOT / "configs/step10_confirmatory_models.yaml",
        ROOT / "reports/step10_confirmatory_2020plus_benchmark.md",
        OUT / "result_summary.json",
    ]:
        text = path.read_text().lower()
        assert not any(needle in text for needle in needles)
