import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_step22_temporal_panel_models.py"
SPEC = importlib.util.spec_from_file_location("step22", SCRIPT)
STEP22 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(STEP22)


def test_dynamic_features_are_exactly_policy_approved_calendar_fields():
    assert STEP22.DYNAMIC == ["day_of_week", "day_of_year", "is_holiday", "is_weekend", "month", "season", "year"]
    assert "latitude" not in STEP22.DYNAMIC
    assert "NDVI" not in STEP22.DYNAMIC


def test_rank_grid_is_bounded_to_24_trials():
    assert len(STEP22.rank_trial_grid()) == 24


def test_random_tie_metrics_are_exact():
    frame = pd.DataFrame({"risk_set_id": ["a", "a", "a", "b", "b"], "target": [1, 0, 0, 1, 0]})
    metric = STEP22.matched_metrics(frame, np.zeros(len(frame)))
    expected_top1 = np.mean([1 / 3, 1 / 2])
    expected_mrr = np.mean([(1 + 1/2 + 1/3) / 3, (1 + 1/2) / 2])
    assert np.isclose(metric["top1"], expected_top1)
    assert np.isclose(metric["mrr"], expected_mrr)
    assert metric["concordance"] == .5


def test_frozen_panel_counts_and_atomic_splits_when_present():
    path = STEP22.OUT / "frozen_temporal_panel.csv"
    if not path.exists():
        return
    panel = pd.read_csv(path)
    assert len(panel) == 1613
    assert panel.risk_set_id.nunique() == 347
    assert panel.groupby("risk_set_id").split.nunique().max() == 1
    assert panel.groupby("event_id").split.nunique().max() == 1
    assert panel.groupby("split").risk_set_id.nunique().to_dict() == {"test": 23, "train": 224, "validation": 100}


def test_test_gate_and_no_new_eo_when_results_exist():
    path = STEP22.OUT / "result_summary.json"
    if not path.exists():
        return
    summary = json.loads(path.read_text())
    assert summary["status"] == "STEP22_COMPLETE"
    assert summary["new_eo_retrieval"] is False
    assert (STEP22.OUT / "test_2022_opened_once.json").exists()

