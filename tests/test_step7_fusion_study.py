from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/step7"


def row_hash(frame: pd.DataFrame) -> str:
    payload = "\n".join(map(str, frame.source_row_id.sort_values().astype(int))).encode()
    return hashlib.sha256(payload).hexdigest()


def test_step7_reuses_exact_frozen_cohort_and_contract() -> None:
    final = yaml.safe_load((ROOT / "configs/step7_final_fusion.yaml").read_text())
    final6 = yaml.safe_load((ROOT / "configs/step6_final_models.yaml").read_text())
    assert final["train_cohort_hash"] == final6["train_cohort_hash"]
    assert final["validation_cohort_hash"] == final6["validation_cohort_hash"]
    assert final["test_cohort_hash"] == final6["test_cohort_hash"]
    assert final["eo_contract_sha256"] == hashlib.sha256((ROOT / "configs/eo_contract_v2.yaml").read_bytes()).hexdigest()
    assert final["created_from_test_performance"] is False
    assert final["test_rows_read_during_development"] is False


def test_oof_predictions_are_train_only_complete_and_group_disjoint() -> None:
    oof = pd.read_parquet(OUT / "train_oof_predictions.parquet")
    development = pd.read_parquet(ROOT / "artifacts/step6/model_benchmark/development_cohort.parquet")
    train = development[development.split == "train"]
    assert len(oof) == oof.source_row_id.nunique() == len(train) == 14_314
    assert row_hash(oof) == row_hash(train)
    assert oof.fold.between(0, 4).all()
    assert np.isfinite(oof[["p_tab", "p_eo"]].to_numpy()).all()
    group_folds = oof.groupby("spatial_group").fold.nunique()
    assert (group_folds == 1).all()


def test_validation_selection_is_frozen_before_test_and_bounded() -> None:
    final_path = ROOT / "configs/step7_final_fusion.yaml"
    final = yaml.safe_load(final_path.read_text())
    freeze = json.loads((OUT / "final_fusion_freeze.json").read_text())
    assert freeze["final_fusion_sha256"] == hashlib.sha256(final_path.read_bytes()).hexdigest()
    assert freeze["created_from_test_performance"] is False
    assert final["selected_method"] in {"C2", "C3", "C4", "C5"}
    assert final["methods"]["C2"]["inputs"] == ["logit(p_tab)", "logit(p_eo)"]
    assert final["methods"]["C3"]["alpha"] in np.arange(0, 1.0001, .05)
    assert final["methods"]["C4"]["mode"] in {"use_A", "average_AB"}
    assert final["methods"]["C5"]["dimension"] in {8, 16, 32, 64}
    assert final["methods"]["C5"]["pca_fit_scope"] == "matched TRAIN only"
    trials = pd.read_csv(OUT / "c5_pca_xgb_trials.csv")
    assert trials.groupby("dimension").size().to_dict() == {8: 12, 16: 12, 32: 12, 64: 12}


def test_test_predictions_and_requested_paired_differences() -> None:
    final = yaml.safe_load((ROOT / "configs/step7_final_fusion.yaml").read_text())
    prediction = pd.read_parquet(OUT / "test_predictions.parquet")
    assert len(prediction) == prediction.source_row_id.nunique() == 1_859
    assert set(prediction.split) == {"test"}
    probabilities = [f"prob_{name}" for name in ["A", "B", "C1", "C2", "C3", "C4", "C5"]]
    assert np.isfinite(prediction[probabilities].to_numpy()).all()
    assert ((prediction[probabilities] >= 0) & (prediction[probabilities] <= 1)).all().all()
    paired = pd.read_csv(OUT / "paired_differences.csv")
    selected = final["selected_method"]
    assert set(paired.comparison) == {"B-A", f"{selected}-B", f"{selected}-A"}
    assert set(paired.metric) == {"pr_auc", "roc_auc"}
    assert (paired.valid_replicates == 2000).all()


def test_no_forbidden_fusion_or_secret_artifacts() -> None:
    final = yaml.safe_load((ROOT / "configs/step7_final_fusion.yaml").read_text())
    text = (ROOT / "reports/step7_bounded_fusion_study.md").read_text()
    assert "No EO data were retrieved" in text
    assert all(token not in final["methods"] for token in ["MLP", "LoRA", "neural_gate"])
    forbidden = ["Authorization:", "EARTHDATA_PASSWORD=", "sig="]
    paths = [ROOT / "configs/step7_final_fusion.yaml", ROOT / "reports/step7_bounded_fusion_study.md",
             *[p for p in OUT.rglob("*") if p.is_file() and p.suffix in {".json", ".csv", ".txt", ".md"}]]
    for path in paths:
        content = path.read_text(errors="ignore")
        assert not any(secret in content for secret in forbidden)
