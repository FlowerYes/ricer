"""Offline regression tests for the Step 5C CMR query repair."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import build_bbox_discovery_plan  # noqa: E402


def test_step5c_source_hash_and_contract_are_immutable() -> None:
    config = yaml.safe_load((ROOT / "configs/step5c_cmr_diagnostic.yaml").read_text())
    digest = hashlib.sha256((ROOT / config["source_parquet"]).read_bytes()).hexdigest()
    assert digest == "266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e"
    contract = yaml.safe_load((ROOT / config["eo_contract"]).read_text())
    assert contract["contract_version"] == 1
    assert contract["contract_status"] == "frozen"


def test_official_hls_collection_identities_are_distinct_and_resolved() -> None:
    identity = json.loads((ROOT / "artifacts/step5c_collection_identity.json").read_text())
    expected = {
        "HLSS30": ("C2021957295-LPCLOUD", "HLSS30V2", "HLSS30_2.0"),
        "HLSL30": ("C2021957657-LPCLOUD", "HLSL30V2", "HLSL30_2.0"),
    }
    for short_name, (concept, native_id, stac_id) in expected.items():
        row = identity[short_name]
        assert row["short_name"] == short_name
        assert row["version"] == "2.0"
        assert row["provider"] == "LPCLOUD"
        assert (row["collection_concept_id"], row["cmr_native_id"], row["cmr_stac_collection_id"]) == (
            concept,
            native_id,
            stac_id,
        )


def test_known_good_step3_granules_are_rediscovered() -> None:
    fixtures = pd.read_csv(ROOT / "artifacts/step5c_known_good_granules.csv")
    assert len(fixtures) == 3
    assert fixtures.source_row_id.nunique() == 3
    assert fixtures.product_id.nunique() == 3
    assert fixtures.rediscovered_by_cmr_stac_point.all()
    assert set(fixtures.collection) == {"HLSS30_2.0"}


def test_query_ladder_and_interface_crosscheck_find_known_product() -> None:
    ladder = pd.read_csv(ROOT / "artifacts/step5c_query_ladder.csv")
    assert set("ABCDE").issubset(set(ladder["query"]))
    assert (ladder.http_status == 200).all()
    assert ladder.known_product_present.all()
    assert {"CMR-STAC", "native CMR granule search"}.issubset(set(ladder.interface))


def test_multipoint_failure_and_bbox_union_are_observed_not_assumed() -> None:
    probe = json.loads((ROOT / "artifacts/step5c_spatial_probe.json").read_text())
    rows = {row["query"]: row for row in probe["rows"]}
    assert rows["point_302142"]["result_count"] == 1
    assert rows["point_876056"]["result_count"] == 1
    assert rows["multipoint_two"]["result_count"] == 0
    assert rows["bbox_two"]["result_count"] == 33
    assert all(rows["bbox_two"]["expected_products_present"].values())
    assert all(rows["polygon_two"]["expected_products_present"].values())


def test_invalid_zero_cache_is_explicitly_unusable() -> None:
    invalid = json.loads((ROOT / "artifacts/step5_grouped_discovery_validation.json").read_text())
    repaired = json.loads((ROOT / "artifacts/step5c_repaired_cache_validation.json").read_text())
    assert invalid["status"] == "INVALID_QUERY_SEMANTICS"
    assert invalid["grouped_candidate_rows_with_reuse"] == 0
    assert repaired["status"] == "VALIDATED_EQUIVALENT"
    assert repaired["invalid_cache_status_required"] == "INVALID_QUERY_SEMANTICS"


def test_geometry_coordinate_and_temporal_serialization() -> None:
    audit = json.loads((ROOT / "artifacts/step5c_geometry_temporal_audit.json").read_text())
    assert audit["antimeridian_relevant"] is False
    assert len(audit["invalid_multipoint_groups"]) == 8
    for group in audit["invalid_multipoint_groups"]:
        assert group["geometry_type"] == "MultiPoint"
        assert group["coordinate_order"] == "longitude,latitude"
        assert group["valid_ranges"] is True
        start, end = group["serialized_datetime"].split("/")
        assert datetime.fromisoformat(start) < datetime.fromisoformat(end)
        for longitude, latitude in group["serialized_geometry"]["coordinates"]:
            assert -180 <= longitude <= 180
            assert -90 <= latitude <= 90
    for group in audit["repaired_bbox_groups"]:
        west, south, east, north = group["query"]["bbox"]
        assert west < east and south < north
        assert -180 <= west < east <= 180
        assert -90 <= south < north <= 90
        start, end = group["query"]["datetime"].split("/")
        assert datetime.fromisoformat(start) < datetime.fromisoformat(end)


def test_bbox_plan_is_deterministic_and_preserves_scientific_selector() -> None:
    sample = pd.read_csv(ROOT / "artifacts/step5_fmask_sample.csv").head(30)
    contract = yaml.safe_load((ROOT / "configs/eo_contract_v1.yaml").read_text())
    catalog = yaml.safe_load((ROOT / "configs/step5c_cmr_diagnostic.yaml").read_text())["catalog"]
    first = build_bbox_discovery_plan(sample, contract, catalog)
    second = build_bbox_discovery_plan(sample.sample(frac=1, random_state=9), contract, catalog)
    assert first == second
    assert first["scientific_selector_changed"] is False
    assert all("bbox" in group["query"] and "intersects" not in group["query"] for group in first["groups"])
    assert all(group["query"]["collections"] == ["HLSS30_2.0", "HLSL30_2.0"] for group in first["groups"])


def test_reference_grouped_equivalence_is_exact() -> None:
    result = pd.read_csv(ROOT / "artifacts/step5c_candidate_equivalence.csv").fillna("")
    assert len(result) == 8
    assert (result.precision == 1.0).all()
    assert (result.recall == 1.0).all()
    assert (result.missing_ids == "").all()
    assert (result.extra_ids == "").all()


def test_step4_regression_and_tiny_train_pilot() -> None:
    regression = pd.read_csv(ROOT / "artifacts/step5c_step4_candidate_regression.csv")
    pilot = pd.read_csv(ROOT / "artifacts/step5c_tiny_discovery_pilot.csv")
    split = pd.read_csv(ROOT / "artifacts/splits/spatiotemporal_primary.csv")
    train_ids = set(split.loc[split.split.str.lower() == "train", "source_row_id"])
    assert 20 <= len(regression) <= 50
    assert regression.expected_to_match.all()
    assert regression.actually_returned.all()
    assert len(pilot) == 24
    assert set(pilot.source_row_id).issubset(train_ids)
    assert (pilot.candidate_count > 0).all()
    assert pilot.all_inside_frozen_window.all()
    assert pilot.deterministic_repeated_result.all()
    assert set(pilot.spatial_group) == {"station_04", "station_08", "station_12", "station_25"}


def test_step5c_artifacts_contain_no_secret_material() -> None:
    for path in (ROOT / "artifacts").glob("step5c*"):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for forbidden in ["authorization", "password", "cookie", "signed_url", "bearer "]:
            assert forbidden not in text, path
