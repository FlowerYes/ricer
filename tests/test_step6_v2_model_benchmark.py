from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/step6/model_benchmark"


def row_hash(frame: pd.DataFrame) -> str:
    payload = "\n".join(map(str, frame.source_row_id.sort_values().astype(int))).encode()
    return hashlib.sha256(payload).hexdigest()


def test_exact_matched_rows_and_disjoint_splits() -> None:
    cohort = pd.read_csv(OUTPUT / "matched_cohort.csv")
    freeze = json.loads((OUTPUT / "cohort_freeze.json").read_text())
    assert len(cohort) == 19_117
    assert cohort.source_row_id.nunique() == len(cohort)
    assert cohort.split.value_counts().to_dict() == {"train": 14_314, "validation": 2_944, "test": 1_859}
    sets = {name: set(cohort.loc[cohort.split == name, "source_row_id"]) for name in ["train", "validation", "test"]}
    assert not sets["train"] & sets["validation"]
    assert not sets["train"] & sets["test"]
    assert not sets["validation"] & sets["test"]
    for name in sets:
        assert row_hash(cohort[cohort.split == name]) == freeze["cohort_hashes"][name]


def test_all_matched_embeddings_are_finite_192d() -> None:
    cohort = pd.read_csv(OUTPUT / "matched_cohort.csv")
    embeddings = pq.read_table(ROOT / "artifacts/step6/v2_bounded_embeddings.parquet").to_pandas()
    embeddings = embeddings[embeddings.source_row_id.isin(cohort.source_row_id)]
    matrix = np.stack(embeddings.t4_embedding).astype(np.float32)
    assert matrix.shape == (19_117, 192)
    assert np.isfinite(matrix).all()


def test_model_feature_isolation_and_exact_fusion_union() -> None:
    final = yaml.safe_load((ROOT / "configs/step6_final_models.yaml").read_text())
    approved = final["tabular_transformed_features"]
    eo = [f"prithvi_{index:03d}" for index in range(192)]
    assert final["models"]["A"]["feature_names"] == approved
    assert final["models"]["B"]["feature_names"] == eo
    assert final["models"]["C"]["feature_names"] == approved + eo
    assert not any(name.startswith("prithvi_") for name in final["models"]["A"]["feature_names"])
    assert all(name.startswith("prithvi_") for name in final["models"]["B"]["feature_names"])
    forbidden = ["source_row_id", "spatial_group", "sensor_composition", "product_id", "is_fire"]
    assert not any(token in feature for model in "ABC" for feature in final["models"][model]["feature_names"] for token in forbidden)


def test_train_only_preprocessing_equal_tuning_budget_and_test_lock() -> None:
    final = yaml.safe_load((ROOT / "configs/step6_final_models.yaml").read_text())
    freeze = json.loads((OUTPUT / "cohort_freeze.json").read_text())
    marker = json.loads((OUTPUT / "final_models_freeze.json").read_text())
    trials = pd.read_csv(OUTPUT / "xgb_trials.csv")
    validation = pd.read_parquet(OUTPUT / "validation_predictions.parquet")
    assert final["preprocessor_fit_scope"] == "matched TRAIN rows only"
    assert final["preprocessor_fit_row_hash"] == freeze["cohort_hashes"]["train"]
    assert final["test_labels_loaded_during_tuning"] is False
    assert marker["test_evaluated"] is False
    assert trials.groupby("model").size().to_dict() == {"A": 12, "B": 12, "C": 12}
    assert set(validation.split) == {"validation"}
    assert validation.source_row_id.nunique() == len(validation) == 2_944
    assert all(name in validation for name in ["prob_A", "prob_B", "prob_C"])


def test_eo_contract_v2_and_secret_free_text_outputs() -> None:
    final = yaml.safe_load((ROOT / "configs/step6_final_models.yaml").read_text())
    freeze = json.loads((OUTPUT / "cohort_freeze.json").read_text())
    eo_path = ROOT / "configs/eo_contract_v2.yaml"
    digest = hashlib.sha256(eo_path.read_bytes()).hexdigest()
    assert final["eo_contract_version"] == 2
    assert final["eo_contract_sha256"] == digest == freeze["eo_contract_sha256"]
    forbidden = ["Authorization:", "sig=", "EARTHDATA_PASSWORD="]
    text_paths = [
        path for path in [ROOT / "configs/step6_final_models.yaml", *OUTPUT.rglob("*")]
        if path.is_file() and path.suffix.lower() in {".yaml", ".yml", ".json", ".csv", ".md", ".txt"}
    ]
    for path in text_paths:
        text = path.read_text(errors="ignore")
        assert not any(value in text for value in forbidden)


def test_sealed_test_predictions_and_one_time_config_hash() -> None:
    cohort = pd.read_csv(OUTPUT / "matched_cohort.csv")
    test = cohort[cohort.split == "test"].sort_values("source_row_id")
    prediction = pd.read_parquet(OUTPUT / "test_predictions.parquet").sort_values("source_row_id")
    marker = json.loads((OUTPUT / "test_evaluation_complete.json").read_text())
    final_path = ROOT / "configs/step6_final_models.yaml"
    assert marker["status"] == "one_time_frozen_test_evaluation_complete"
    assert marker["final_models_sha256"] == hashlib.sha256(final_path.read_bytes()).hexdigest()
    assert marker["test_cohort_hash"] == row_hash(test)
    assert prediction.source_row_id.tolist() == test.source_row_id.tolist()
    required = [
        "prob_A", "prob_B", "prob_C", "pred_A_05", "pred_B_05", "pred_C_05",
        "pred_A_frozen", "pred_B_frozen", "pred_C_frozen",
    ]
    assert all(name in prediction for name in required)
    assert np.isfinite(prediction[["prob_A", "prob_B", "prob_C"]].to_numpy()).all()


def test_final_metrics_paired_comparisons_and_figures_exist() -> None:
    metrics = pd.read_csv(OUTPUT / "test_metrics.csv")
    paired = pd.read_csv(OUTPUT / "paired_differences.csv")
    assert set(metrics.model) == {"A", "B", "C"}
    assert set(metrics.threshold_rule) == {"0.5", "validation_f1"}
    assert set(paired[paired.estimate_type == "paired_difference"].comparison) == {"B-A", "C-A", "C-B"}
    assert set(paired.metric) == {"pr_auc", "roc_auc"}
    assert (paired.valid_replicates == 2000).all()
    figures = OUTPUT / "figures"
    assert {path.name for path in figures.glob("*.png")} == {
        "test_pr_curve.png", "test_roc_curve.png", "test_pr_auc_ci.png", "test_calibration.png"
    }


def test_fusion_importance_is_partitioned_into_exact_families() -> None:
    aggregate = pd.read_csv(OUTPUT / "aggregate_feature_importance.csv")
    fusion = aggregate[aggregate.model == "C"]
    assert set(fusion.feature_family) == {"approved_tabular", "prithvi_embedding"}
    assert np.isclose(fusion.normalized_gain.sum(), 1.0)
