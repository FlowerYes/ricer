import importlib.util
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_step21_revised_panel_gate.py"
SPEC = importlib.util.spec_from_file_location("step21_revised", SCRIPT)
STEP21 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(STEP21)


def test_revision_uses_existing_label_blind_cell_size():
    assert STEP21.CELL_SIZE_KM == 10.0
    assert STEP21.PRIOR.name == "step21"
    assert STEP21.OUT.name == "step21_revised"


def test_prior_step21_remains_immutable_when_revised_manifest_exists():
    path = STEP21.OUT / "prior_immutability.json"
    if not path.exists():
        return
    manifest = json.loads(path.read_text())
    assert manifest["unchanged"] is True
    assert manifest["before"] == manifest["after"]
    assert STEP21.prior_state() == manifest["before"]


def test_reconstructed_panel_is_balanced_within_each_risk_set_when_present():
    path = STEP21.OUT / "panel_rows.csv"
    if not path.exists():
        return
    panel = pd.read_csv(path)
    balance = panel.groupby("risk_set_id").apply(
        lambda part: pd.Series({"case": part.loc[part.target == 1, "risk_set_weight"].sum(),
                                "control": part.loc[part.target == 0, "risk_set_weight"].sum()}),
        include_groups=False)
    assert balance.case.eq(1.0).all()
    assert balance.control.sub(1.0).abs().lt(1e-12).all()
    assert panel.groupby("risk_set_id").split.nunique().max() == 1


def test_coordinate_date_contradictions_are_absent_when_audit_exists():
    path = STEP21.OUT / "contradiction_audit.json"
    if not path.exists():
        return
    audit = json.loads(path.read_text())
    assert audit["full_source"]["cross_label_coordinate_date_contradictions"] == 0
    assert audit["existing_embedding_cohort"]["cross_label_coordinate_date_contradictions"] == 0


def test_temporal_models_are_not_run_at_geo_gate():
    path = STEP21.OUT / "gate_summary.json"
    if not path.exists():
        return
    summary = json.loads(path.read_text())
    assert summary["temporal_models_run"] is False
