"""Pre-scale safety gates for the resumable, label-free Step 6 EO pipeline."""

from __future__ import annotations

import hashlib
import inspect
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from rasterio.crs import CRS
from rasterio.transform import Affine


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_step6_grouped_metadata import group_candidates, materialize_group  # noqa: E402
import prithvi.authenticated_hls as authenticated_hls  # noqa: E402
from prithvi.authenticated_hls import (  # noqa: E402
    AssetReadMetrics,
    HLSCandidate,
    _planetary_unsigned_assets,
    evaluate_candidate,
    required_assets,
)
from prithvi.eo_retrieval import Observation  # noqa: E402
from prithvi.step6_state import (  # noqa: E402
    claim_row,
    connect,
    initialize_rows,
    mark_retryable_failure,
    mark_terminal_ineligible,
    recover_interrupted_rows,
    state_counts,
    store_complete_embedding,
)
from prithvi.step6_progress import progress_snapshot  # noqa: E402
from freeze_step6_matched_cohort import feature_manifest  # noqa: E402
from run_step6_retrieval import acquire_single_worker  # noqa: E402


def row(source_row_id: int, longitude: float = -6.0) -> dict:
    return {
        "source_row_id": source_row_id,
        "split": "train",
        "target_date": "2020-06-01",
        "latitude": 31.0,
        "longitude": longitude,
        "year": 2020,
        "season": "spring",
        "spatial_group": "station_00",
        "sensor_era": "s30_available",
    }


def candidate(product_id: str = "HLS.S30.T30STV.2020140T000000.v2.0") -> dict:
    return {
        "product_id": product_id,
        "collection": "HLSS30_2.0",
        "acquisition_time": "2020-05-19T10:00:00+00:00",
        "assets": {"Fmask": "https://example.test/Fmask.tif"},
        "granule_cloud_percent": 0.0,
        "stable_item_url": "https://example.test/item",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[-7, 30], [-5, 30], [-5, 32], [-7, 32], [-7, 30]]],
        },
    }


def frame(index: int) -> dict:
    return {
        "frame_index": index,
        "product_id": f"product-{index}",
        "collection": "HLSS30_2.0",
        "acquisition_time": f"2020-05-{1 + index * 6:02d}T10:00:00+00:00",
        "acquisition_date": f"2020-05-{1 + index * 6:02d}",
        "days_before_target": 30 - index * 6,
        "valid_fraction": 1.0,
        "cloud_fraction": 0.0,
        "cloud_shadow_fraction": 0.0,
        "snow_fraction": 0.0,
        "nodata_fraction": 0.0,
        "water_fraction": 0.0,
        "chip_sha256": hashlib.sha256(f"chip-{index}".encode()).hexdigest(),
        "fmask_sha256": hashlib.sha256(f"fmask-{index}".encode()).hexdigest(),
        "preprocessing_version": "eo_contract_v1",
        "eo_contract_version": 1,
    }


def test_state_initialization_is_idempotent_and_label_free(tmp_path: Path) -> None:
    state = connect(tmp_path / "state.sqlite")
    assert initialize_rows(state, [row(1), row(2)]) == 2
    assert initialize_rows(state, [row(1), row(2)]) == 0
    columns = {item[1] for item in state.execute("PRAGMA table_info(row_state)")}
    assert "is_fire" not in columns
    assert "target" not in columns
    assert state.execute("SELECT count(*) FROM row_state").fetchone()[0] == 2
    state.close()


def test_state_canonicalizes_legacy_midnight_target_dates_idempotently(tmp_path: Path) -> None:
    state = connect(tmp_path / "state.sqlite")
    legacy = row(1) | {"target_date": "2020-06-01 00:00:00"}
    assert initialize_rows(state, [legacy]) == 1
    assert state.execute("SELECT target_date FROM row_state").fetchone()[0] == "2020-06-01"
    assert initialize_rows(state, [legacy]) == 0
    state.close()


def test_group_materialization_is_atomic_resumable_and_exact(tmp_path: Path) -> None:
    state = connect(tmp_path / "state.sqlite")
    initialize_rows(state, [row(1), row(2, longitude=2.0)])
    rows = pd.DataFrame([row(1), row(2, longitude=2.0)])
    records = [candidate()]
    found = group_candidates(rows, records, 90, ["HLSS30_2.0", "HLSL30_2.0"])
    assert [item["product_id"] for item in found[1]] == [records[0]["product_id"]]
    assert found[2] == []
    group = {"group_id": "year_2020_spatial_station_00", "query_hash": "abc"}
    contract = {
        "lookback_window_days": 90,
        "temporal_selection_rule": {"collection_order": ["HLSS30_2.0", "HLSL30_2.0"]},
    }
    assert materialize_group(state, group, rows, records, contract) == (2, 1)
    assert materialize_group(state, group, rows, records, contract) == (2, 1)
    assert state.execute("SELECT count(*) FROM row_candidates").fetchone()[0] == 1
    statuses = dict(state.execute("SELECT source_row_id,status FROM row_state"))
    assert statuses == {1: "pending_fmask", 2: "terminal_ineligible"}
    state.close()


def test_progress_snapshot_is_compact_secret_free_and_counts_resume_state(tmp_path: Path) -> None:
    state = connect(tmp_path / "state.sqlite")
    initialize_rows(state, [row(1), row(2)])
    mark_terminal_ineligible(state, 1, "no_catalog_candidates", candidate_count=0)
    state.execute("UPDATE row_state SET status='retryable_failure' WHERE source_row_id=2")
    state.commit()
    config = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text())
    config["population"]["expected_rows"] = 2
    config["catalog"]["grouped_access_metrics_output"] = "missing.json"
    snapshot = progress_snapshot(state, tmp_path, config, "RUNNING")
    assert snapshot["status"] == "RUNNING"
    assert snapshot["rows_total"] == 2
    assert snapshot["rows_assessed"] == 2
    assert snapshot["terminally_ineligible"] == 1
    assert snapshot["retryable_failures"] == 1
    assert snapshot["embeddings_complete"] == 0
    assert snapshot["contains_credentials"] is False
    assert "password" not in json.dumps(snapshot).lower()
    state.close()


def test_terminal_and_retryable_failures_are_distinct(tmp_path: Path) -> None:
    state = connect(tmp_path / "state.sqlite")
    initialize_rows(state, [row(1), row(2)])
    mark_terminal_ineligible(state, 1, "no_catalog_candidates", candidate_count=0)
    mark_retryable_failure(state, 2, "RasterioIOError")
    assert state_counts(state) == {
        "retryable_failure": 1,
        "terminal_ineligible": 1,
    }
    assert state.execute("SELECT attempt_count FROM row_state WHERE source_row_id=2").fetchone()[0] == 1
    state.close()


def test_processing_claim_recovers_after_interruption_and_skips_terminal_rows(tmp_path: Path) -> None:
    state = connect(tmp_path / "state.sqlite")
    initialize_rows(state, [row(1), row(2)])
    state.execute("UPDATE row_state SET status='pending_fmask' WHERE source_row_id IN (1,2)")
    state.commit()
    assert claim_row(state, 1) is True
    assert claim_row(state, 1) is False
    assert recover_interrupted_rows(state) == 1
    status = state.execute(
        "SELECT status,attempt_count,last_error_code FROM row_state WHERE source_row_id=1"
    ).fetchone()
    assert tuple(status) == ("retryable_failure", 1, "interrupted_process")
    mark_terminal_ineligible(state, 2, "no_catalog_candidates", candidate_count=0)
    assert claim_row(state, 2) is False
    state.close()


def test_planetary_claim_scope_cannot_claim_historical_rows(tmp_path: Path) -> None:
    state = connect(tmp_path / "state.sqlite")
    historical = row(1) | {"target_date": "2019-06-01", "year": 2019}
    initialize_rows(state, [historical, row(2)])
    state.execute("UPDATE row_state SET status='pending_fmask'")
    state.commit()
    assert claim_row(state, 1, minimum_year=2020) is False
    assert claim_row(state, 2, minimum_year=2020) is True
    assert state.execute("SELECT status FROM row_state WHERE source_row_id=1").fetchone()[0] == "pending_fmask"
    assert recover_interrupted_rows(state, minimum_year=2020) == 1
    state.close()


def test_planetary_hls_paths_preserve_frozen_band_identity_and_reject_pre2020() -> None:
    s30 = _planetary_unsigned_assets("HLS.S30.T30STE.2020007T111431.v2.0", "HLSS30_2.0")
    l30 = _planetary_unsigned_assets("HLS.L30.T29RLN.2020088T111027.v2.0", "HLSL30_2.0")
    assert list(s30) == ["B02", "B03", "B04", "B8A", "B11", "B12", "Fmask"]
    assert list(l30) == ["B02", "B03", "B04", "B05", "B06", "B07", "Fmask"]
    assert all("?" not in value for value in [*s30.values(), *l30.values()])
    assert s30["B8A"].endswith(".B8A.tif")
    assert l30["B05"].endswith(".B05.tif")
    with pytest.raises(ValueError, match="restricted to 2020"):
        _planetary_unsigned_assets("HLS.L30.T29RKL.2013132T111327.v2.0", "HLSL30_2.0")


def test_progress_snapshot_can_be_strictly_scoped_to_2020_plus(tmp_path: Path) -> None:
    state = connect(tmp_path / "state.sqlite")
    initialize_rows(state, [row(1) | {"target_date": "2019-06-01", "year": 2019}, row(2)])
    mark_terminal_ineligible(state, 1, "historical", candidate_count=0)
    state.execute("UPDATE row_state SET status='pending_fmask' WHERE source_row_id=2")
    state.commit()
    config = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text())
    config["catalog"]["grouped_access_metrics_output"] = "missing.json"
    snapshot = progress_snapshot(state, tmp_path, config, "RUNNING", minimum_year=2020)
    assert snapshot["rows_total"] == 1
    assert snapshot["rows_assessed"] == 0
    assert snapshot["terminally_ineligible"] == 0
    assert snapshot["requests"] == 0
    assert snapshot["errors"] == 0
    assert snapshot["throttles"] == 0
    state.close()


def test_embedding_commit_is_atomic_idempotent_and_192d(tmp_path: Path) -> None:
    state = connect(tmp_path / "state.sqlite")
    initialize_rows(state, [row(1)])
    values = np.arange(192, dtype=np.float32)
    first = store_complete_embedding(state, 1, values, [frame(i) for i in range(4)], provenance_source="test")
    second = store_complete_embedding(state, 1, values, [frame(i) for i in range(4)], provenance_source="test")
    assert first == second
    assert state.execute("SELECT count(*) FROM embeddings").fetchone()[0] == 1
    assert state.execute("SELECT count(*) FROM selected_frames").fetchone()[0] == 4
    status = state.execute("SELECT status,selected_frame_count FROM row_state").fetchone()
    assert tuple(status) == ("embedding_complete", 4)
    state.close()


def test_embedding_commit_rejects_post_target_or_duplicate_frames(tmp_path: Path) -> None:
    state = connect(tmp_path / "state.sqlite")
    initialize_rows(state, [row(1)])
    values = np.arange(192, dtype=np.float32)
    duplicate = [frame(i) for i in range(4)]
    duplicate[3] = dict(duplicate[2], frame_index=3)
    with pytest.raises(ValueError, match="unique acquisitions"):
        store_complete_embedding(state, 1, values, duplicate, provenance_source="test")
    post_target = [frame(i) for i in range(4)]
    post_target[3] = dict(
        post_target[3], acquisition_date="2020-06-01",
        acquisition_time="2020-06-01T10:00:00+00:00", days_before_target=0,
    )
    with pytest.raises(ValueError, match=r"\[D-90,D\)"):
        store_complete_embedding(state, 1, values, post_target, provenance_source="test")
    assert state.execute("SELECT count(*) FROM embeddings").fetchone()[0] == 0
    state.close()


def test_step6_config_preserves_frozen_contract_and_no_monolithic_output() -> None:
    config = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text())
    contract = yaml.safe_load((ROOT / config["eo_contract"]).read_text())
    assert contract["contract_version"] == 1
    assert contract["contract_status"] == "frozen"
    assert config["population"]["contains_target_label"] is False
    assert config["state"]["sqlite_journal_mode"] == "WAL"
    assert config["state"]["sqlite_synchronous"] == "FULL"
    assert config["retrieval"]["bounded_cache_max_bytes"] <= 20 * 1024**3
    assert config["retrieval"]["processing_order"] == (
        "split_then_spatial_group_then_target_date_then_source_row_id"
    )
    assert 1 <= config["retrieval"]["maximum_rows_per_process"] <= 512
    assert Path(config["retrieval"]["fmask_window_cache_directory"]).is_relative_to(
        config["retrieval"]["bounded_cache_root"]
    )
    assert Path(config["retrieval"]["six_band_window_cache_directory"]).is_relative_to(
        config["retrieval"]["bounded_cache_root"]
    )
    assert config["modeling_gate"]["require_all_population_rows_terminal"] is True


def test_target_label_is_absent_from_eo_pipeline_signatures() -> None:
    for function in [group_candidates, materialize_group, initialize_rows, store_complete_embedding]:
        assert "is_fire" not in inspect.signature(function).parameters
        assert "target" not in inspect.signature(function).parameters


def test_retrieval_uses_single_process_lock_and_clears_auth_environment() -> None:
    source = inspect.getsource(sys.modules[acquire_single_worker.__module__])
    assert "LOCK_EX | fcntl.LOCK_NB" in source
    assert 'os.environ.pop(name, None)' in source
    assert 'claim_row(state, source_row_id, minimum_year=args.minimum_year)' in source
    assert 'args.backend == "planetary_computer"' in source


def test_feature_manifest_uses_only_frozen_allowed_policy_groups() -> None:
    config = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text())
    manifest = feature_manifest(config)
    assert manifest["feature_count"] == 10
    assert {row["policy_group"] for row in manifest["features"]} == {
        "ALLOWED_DYNAMIC", "ALLOWED_STATIC"
    }
    assert {row["feature"] for row in manifest["features"]} == {
        "latitude", "longitude", "sea_distance", "is_holiday", "day_of_week",
        "day_of_year", "is_weekend", "year", "month", "season",
    }
    assert manifest["fit_scope"] == "matched TRAIN rows only"


def test_fmask_and_six_band_windows_are_reused_from_bounded_cache(
    tmp_path: Path, monkeypatch: object
) -> None:
    contract = yaml.safe_load((ROOT / "configs/eo_contract_v1.yaml").read_text())
    assets = {name: f"https://example.test/{name}.tif" for name in required_assets(contract, "HLSS30_2.0")}
    item = HLSCandidate(
        product_id="HLS.S30.cache-test", collection="HLSS30_2.0",
        acquisition_time=pd.Timestamp("2020-05-19T10:00:00Z").to_pydatetime(),
        assets=assets, granule_cloud_percent=0.0, stable_item_url="https://example.test/item",
    )
    observation = Observation(1, 31.0, -6.0, "2020-06-01")
    calls: list[str] = []

    def fake_read(filesystem: object, href: str, observation: Observation, size: int,
                  fill_value: int, **kwargs: object) -> tuple[np.ndarray, Affine, CRS, AssetReadMetrics]:
        calls.append(href)
        dtype = np.uint8 if href.endswith("Fmask.tif") else np.int16
        value = 0 if dtype == np.uint8 else 1000
        array = np.full((size, size), value, dtype=dtype)
        return array, Affine(30, 0, 0, 0, -30, 0), CRS.from_epsg(32630), AssetReadMetrics(
            0.1, int(array.nbytes), size, size, bytes_returned_to_rasterio=int(array.nbytes)
        )

    monkeypatch.setattr(authenticated_hls, "read_remote_window", fake_read)
    retrieval = {
        "fsspec_block_size_bytes": 262144, "fsspec_cache_type": "blockcache",
        "read_six_bands_only_after_fmask_can_pass": True, "population_fmask_only": False,
        "asset_read_workers": 1,
        "fmask_window_cache_directory": str(tmp_path / "fmask"),
        "six_band_window_cache_directory": str(tmp_path / "bands"),
    }
    first = evaluate_candidate(item, observation, contract, object(), retrieval)
    assert first.accepted and len(calls) == 7
    assert first.fmask_read.persistent_cache_miss is True
    assert first.six_band_persistent_cache_miss is True
    calls.clear()
    second = evaluate_candidate(item, observation, contract, object(), retrieval)
    assert second.accepted and calls == []
    assert second.fmask_read.persistent_cache_hit is True
    assert second.six_band_persistent_cache_hit is True
    assert np.array_equal(first.chip.data, second.chip.data)
