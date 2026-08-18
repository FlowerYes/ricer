from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/bounded_leakage_bias_audit"


def test_audit_is_existing_artifact_only_and_marks_test_exploratory() -> None:
    summary = json.loads((OUT / "audit_summary.json").read_text())
    assert summary["status"] == "complete"
    assert summary["scope"] == "existing artifacts only"
    assert summary["eo_retrieval"] is False
    assert summary["population_mining"] is False
    assert summary["current_test_status"] == "EXPLORATORY / NO LONGER PRISTINE FOR FINAL CONFIRMATORY CLAIMS"


def test_no_exact_cross_split_rows_or_temporal_violations() -> None:
    summary = json.loads((OUT / "audit_summary.json").read_text())
    duplicate = summary["duplicate_summary"]
    assert duplicate["exact_source_row_id_cross_split"] == 0
    for key in ["exact_full_source_row", "exact_source_content_excluding_administrative_fields",
                "exact_coordinate_date", "repeated_row_id_across_splits",
                "identical_embedding_sha256", "identical_t4_chip_checksum_sequence"]:
        assert duplicate[key]["cross_split_pairs"] == 0
    temporal = summary["temporal_audit"]
    assert temporal["contract_pass"] is True
    assert temporal["test_rows_with_provenance"] == 1_859
    assert temporal["frames"] == 7_436


def test_clusters_shortcuts_and_permutation_controls_are_complete() -> None:
    clusters = pd.read_csv(OUT / "spatiotemporal_clusters.csv")
    assert list(zip(clusters.distance_km, clusters.days)) == [(1, 3), (5, 7), (10, 14)]
    assert (clusters.fire_cross_split_clusters == 0).all()
    assert (clusters.background_cross_split_clusters == 0).all()
    shortcuts = pd.read_csv(OUT / "shortcut_baselines.csv")
    assert set(shortcuts.model) == {"A_coordinates_only", "B_calendar_only", "C_coordinates_calendar", "D_spatial_group_only"}
    controls = pd.read_csv(OUT / "label_permutation_controls.csv")
    assert set(controls.model) == {"A", "B"}
    assert set(controls.split) == {"validation", "test"}


def test_future_holdout_uses_metadata_only_and_excludes_full_20k() -> None:
    future = json.loads((OUT / "future_confirmatory_holdout.json").read_text())
    assert future["labels_read"] is False
    assert future["rows"] == 88_881
    assert future["spatial_groups"] == 24
    assert "20,000 exploratory" in future["proposed_design"][0]
