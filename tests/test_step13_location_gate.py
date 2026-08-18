"""Checks for the Step 13 mandatory location-identity stop gate."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "step13"


def test_step13_location_gate_stops_before_modeling() -> None:
    result = json.loads((OUT / "location_definition.json").read_text())
    assert result["status"] == "STOP_LOCATION_IDENTITY_UNRELIABLE"
    assert result["decision"] == "DO_NOT_RUN_CASE_CROSSOVER_MODELS"
    assert result["selected_location_identity"] is None
    assert result["new_eo_retrieval"] is False
    assert result["test_created_or_opened"] is False
    assert not (OUT / "risk_sets.csv").exists()
    assert not (OUT / "test_riskset_predictions.parquet").exists()
    assert not (ROOT / "configs" / "step13_case_crossover_frozen.yaml").exists()


def test_step13_exact_and_station_identifiers_are_not_valid_locations() -> None:
    result = json.loads((OUT / "location_definition.json").read_text())
    preferred = result["preferred_identifier_audit"]
    assert preferred["row_id"]["repeated_ids"] == 0
    assert preferred["exact_observation_coordinates"]["both_class_ids"] == 0
    station = preferred["weather_station_coordinates"]
    assert station["unique_ids"] == 24
    assert station["observation_to_station_distance_km"]["median"] > 30
    assert station["observation_to_station_distance_km"]["maximum"] > 200


def test_step13_tight_fallbacks_are_insufficient() -> None:
    result = json.loads((OUT / "location_definition.json").read_text())
    tight = result["tight_geographic_fallbacks"]
    assert tight["0.005_degree"]["conservative_maximum_within_cell_span_km"] < 0.8
    assert tight["0.005_degree"]["matched_risk_sets"] == 33
    assert tight["0.005_degree"]["risk_sets_with_at_least_3_controls"] == 0
    assert tight["0.010_degree"]["conservative_maximum_within_cell_span_km"] < 1.6
    assert tight["0.010_degree"]["matched_risk_sets"] == 53
    assert tight["0.010_degree"]["risk_sets_with_at_least_3_controls"] == 0
    diagnostics = pd.read_csv(OUT / "control_matching_diagnostics.csv")
    assert len(diagnostics) == 2


def test_step13_report_exists_without_test_artifacts() -> None:
    report = ROOT / "reports" / "step13_case_crossover_dynamic_hazard.md"
    assert report.is_file()
    text = report.read_text()
    assert "reliable same-location identity could not be established" in text
    assert "No risk-set" in text
