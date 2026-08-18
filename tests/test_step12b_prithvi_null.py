"""Regression checks for the TEST-sealed Step 12B permutation diagnosis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STEP12 = ROOT / "artifacts" / "step12"
STEP12B = ROOT / "artifacts" / "step12b"


def test_step12b_alignment_orientation_and_test_seal() -> None:
    summary = json.loads((STEP12B / "null_debug_summary.json").read_text())
    assert summary["row_label_mismatch_count"] == 0
    assert set(summary["mismatch_detail"].values()) == {0}
    assert summary["positive_class_mapping"]["fire"] == 1
    assert summary["positive_class_mapping"]["background"] == 0
    assert summary["positive_class_mapping"]["roc_auc_positive_label"] == 1
    assert summary["immutable_hashes_before"] == summary["immutable_hashes_after"]
    assert summary["test_opened"] is False
    assert summary["test_artifacts_absent"] is True
    # The Step 12B record proves TEST was sealed during the null audit. The later,
    # explicitly authorized evaluation is guarded by its immutable one-time marker.
    marker = json.loads((STEP12 / "test_opened_once.json").read_text())
    assert marker["status"] == "test_evaluated_exactly_once"


def test_step12b_fixed_global_nulls_are_clean_and_oriented() -> None:
    summary = json.loads((STEP12B / "null_debug_summary.json").read_text())
    assert summary["null_control_clean"] is True
    for scenario in ["global_selected_weight", "global_uniform_weight", "logistic_global_uniform"]:
        result = summary["summaries"][scenario]
        assert result["repeats"] == 50
        assert result["roc_auc"]["p05"] <= 0.5 <= result["roc_auc"]["p95"]
        assert np.isclose(
            result["roc_auc"]["mean"] + result["roc_auc_complement"]["mean"], 1.0
        )
    assert 0.47 <= summary["summaries"]["global_selected_weight"]["roc_auc"]["mean"] <= 0.53
    assert 0.47 <= summary["summaries"]["global_uniform_weight"]["roc_auc"]["mean"] <= 0.53
    assert 0.47 <= summary["summaries"]["logistic_global_uniform"]["roc_auc"]["mean"] <= 0.53


def test_step12b_exact_old_seed_replay_explains_anomaly() -> None:
    replay = json.loads((STEP12B / "old_seed_replay_summary.json").read_text())
    assert replay["test_opened"] is False
    assert replay["immutable"] is True
    assert np.isclose(
        replay["summaries"]["coupled_model_seed"]["roc_auc"]["mean"],
        0.4302155547438405,
    )
    results = pd.read_csv(STEP12B / "permutation_results.csv")
    old = pd.read_csv(STEP12B / "old_seed_replay.csv")
    combined = pd.concat(
        [
            results.loc[results.scenario == "global_uniform_weight", "roc_auc"],
            old.loc[old.seed_policy == "fixed_model_seed", "roc_auc"],
        ],
        ignore_index=True,
    )
    assert len(combined) == 80
    assert 0.47 <= combined.mean() <= 0.53
    assert old.loc[old.seed_policy == "fixed_model_seed", "roc_auc"].std() > 0.10


def test_step12b_group_conditioning_preserves_geographic_signal() -> None:
    summary = json.loads((STEP12B / "null_debug_summary.json").read_text())
    grouped = summary["summaries"]["within_geographic_supergroup_uniform"]["roc_auc"]
    assert grouped["mean"] > 0.85
    component = summary["within_component_permutation"]
    assert component["feasible"] is False
    assert component["mixed_label_components"] == 0
