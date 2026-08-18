import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_step21_temporal_panel.py"
SPEC = importlib.util.spec_from_file_location("step21", SCRIPT)
STEP21 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(STEP21)


def test_cell_assignment_is_label_blind_and_deterministic():
    latitude = np.array([31.0, 31.01, 33.2])
    longitude = np.array([-7.0, -7.01, -5.4])
    first = STEP21.make_cell_ids(latitude, longitude, 5.0)
    second = STEP21.make_cell_ids(latitude, longitude, 5.0)
    assert np.array_equal(first, second)
    assert len(first) == len(latitude)


def test_requested_cell_grid_is_frozen_and_small():
    assert STEP21.CELL_SIZES_KM == [2.0, 5.0, 10.0]
    assert STEP21.SELECTED_DIAGNOSTIC_CELL_KM in STEP21.CELL_SIZES_KM
    assert STEP21.EVENT_DISTANCE_KM == 10.0
    assert STEP21.EVENT_DAYS == 14


def test_source_hash_is_immutable_when_source_exists():
    if STEP21.SOURCE.exists():
        assert STEP21.sha256(STEP21.SOURCE) == STEP21.SOURCE_SHA256


def test_infeasible_gate_never_materializes_panel_or_predictions_when_outputs_exist():
    coverage_path = ROOT / "artifacts" / "step21" / "panel_coverage.json"
    if not coverage_path.exists():
        return
    coverage = json.loads(coverage_path.read_text())
    assert coverage["status"] == "STOP_PANEL_INFEASIBLE"
    assert coverage["valid_panel_rows"] == 0
    assert coverage["models_run"] == []
    assert coverage["test_opened_for_modeling"] is False
    assert pd.read_csv(ROOT / "artifacts" / "step21" / "panel_rows.csv").empty


def test_prior_artifacts_and_sqlite_state_unchanged_when_manifest_exists():
    path = ROOT / "artifacts" / "step21" / "immutability_manifest.json"
    if not path.exists():
        return
    state = json.loads(path.read_text())
    assert state["unchanged"] is True
    assert state["before"] == state["after"]
