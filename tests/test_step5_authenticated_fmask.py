"""Authentication-independent invariants for the bounded Step 5 Fmask pilot."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import prithvi.authenticated_hls as authenticated_hls  # noqa: E402

from prithvi.authenticated_hls import (  # noqa: E402
    AssetReadMetrics,
    EvaluatedCandidate,
    FmaskStatistics,
    HLSCandidate,
    evaluate_candidate,
    fmask_statistics,
    frame_is_acceptable,
    inspect_authentication,
    query_cmr_candidates,
    required_assets,
    select_evaluated_candidates,
    stable_provenance_key,
)
from prithvi.eo_retrieval import Observation  # noqa: E402
from prithvi.grouped_cmr import (  # noqa: E402
    build_bbox_discovery_plan,
    build_discovery_plan,
    hls_tile_from_product_id,
    mgrs_tile_id,
    records_for_observation,
)
from prithvi.multitemporal import stack_inputs  # noqa: E402
from prithvi.preprocessing import load_prithvi_input  # noqa: E402
from run_step5_authenticated_pilot import read_csv as read_checkpoint_csv  # noqa: E402


def load_yaml(path: str) -> dict:
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_stats(valid: float = 1.0, cloud: float = 0.0) -> FmaskStatistics:
    return FmaskStatistics(valid, cloud, 0.0, cloud, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50176, 50176)


def make_evaluated(product: str, collection: str, day: str, accepted: bool = True) -> EvaluatedCandidate:
    candidate = HLSCandidate(
        product,
        collection,
        datetime.fromisoformat(day).replace(tzinfo=timezone.utc),
        {},
        0.0,
        f"https://example.test/{product}",
    )
    return EvaluatedCandidate(
        candidate,
        accepted,
        "" if accepted else "quality",
        make_stats(),
        None,
        AssetReadMetrics(0.0, 0, 224, 224),
        0.0,
        0,
    )


def test_source_hash_and_frozen_contract_unchanged() -> None:
    contract = load_yaml("configs/eo_contract_v1.yaml")
    assert sha256(ROOT / contract["source_dataset"]) == "266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e"
    assert contract["contract_version"] == 1
    assert contract["contract_status"] == "frozen"


def test_step5_sample_is_bounded_train_only_and_stratified() -> None:
    sample = pd.read_csv(ROOT / "artifacts/step5_fmask_sample.csv")
    assert 300 <= len(sample) <= 600
    assert sample.source_row_id.nunique() == len(sample)
    assert set(sample.is_fire) == {0, 1}
    assert set(sample.year) == set(range(2013, 2021))
    assert set(sample.season) == {"winter", "spring", "summer", "autumn"}
    assert sample.spatial_group.nunique() == 20
    assert set(sample.sensor_era) == {"l30_dominant", "transition", "s30_available"}
    assert set(sample.step4_proxy_group) == {"proxy_qualified", "proxy_rejected"}
    con = duckdb.connect()
    con.register("sample", sample[["source_row_id"]])
    wrong = con.execute(
        "SELECT count(*) FROM sample s JOIN read_csv_auto(?,header=true) m USING(source_row_id) WHERE m.split<>'train'",
        [str(ROOT / "artifacts/splits/spatiotemporal_primary.csv")],
    ).fetchone()[0]
    con.close()
    assert wrong == 0


def test_fmask_decoding_and_water_policy() -> None:
    values = np.zeros((10, 10), dtype=np.uint8)
    values[0, 0] = 1 << 0
    values[0, 1] = 1 << 1
    values[0, 2] = 1 << 2
    values[0, 3] = 1 << 3
    values[0, 4] = 1 << 4
    values[0, 5] = 1 << 5
    values[0, 6] = 255
    spectral = np.ones((10, 10), dtype=bool)
    spectral[0, 7] = False
    stats, valid = fmask_statistics(values, spectral)
    assert stats.nonfill_pixels == 99
    assert np.isclose(stats.cloud_fraction, 4 / 99)
    assert np.isclose(stats.cloud_shadow_fraction, 1 / 99)
    assert np.isclose(stats.snow_fraction, 1 / 99)
    assert np.isclose(stats.water_fraction, 1 / 99)
    assert valid[0, 5]  # Water is permitted when otherwise clear.
    assert not valid[0, 6]
    assert not valid[0, 7]
    assert np.isclose(stats.valid_fraction, 93 / 100)


def test_fmask_threshold_logic_is_fixed_and_label_free() -> None:
    contract = load_yaml("configs/eo_contract_v1.yaml")
    assert frame_is_acceptable(make_stats(valid=0.90, cloud=0.10), contract) == (True, "")
    assert not frame_is_acceptable(make_stats(valid=0.8999, cloud=0.0), contract)[0]
    assert not frame_is_acceptable(make_stats(valid=1.0, cloud=0.1001), contract)[0]
    for function in [fmask_statistics, frame_is_acceptable, evaluate_candidate, query_cmr_candidates, select_evaluated_candidates]:
        assert "is_fire" not in inspect.signature(function).parameters
    assert "is_fire" not in Observation.__dataclass_fields__


def test_population_fmask_pass_never_reads_spectral_bands_and_reuses_cache(monkeypatch, tmp_path: Path) -> None:
    contract = load_yaml("configs/eo_contract_v1.yaml")
    assets = {name: f"https://example.test/{name}.tif" for name in required_assets(contract, "HLSS30_2.0")}
    candidate = HLSCandidate(
        "HLS.S30.T30STV.2020152T000000.v2.0",
        "HLSS30_2.0",
        datetime(2020, 5, 31, tzinfo=timezone.utc),
        assets,
        0.0,
        "https://example.test/item",
    )
    calls: list[str] = []

    def fake_read(_filesystem, href, _observation, size, _fill_value, **_kwargs):
        calls.append(Path(href).stem)
        return (
            np.zeros((size, size), dtype=np.uint8),
            rasterio.Affine.identity(),
            rasterio.crs.CRS.from_epsg(32630),
            AssetReadMetrics(0.01, 1024, size, size),
        )

    monkeypatch.setattr(authenticated_hls, "read_remote_window", fake_read)
    retrieval = {
        "fsspec_block_size_bytes": 262144,
        "fsspec_cache_type": "blockcache",
        "population_fmask_only": True,
        "read_six_bands_only_after_fmask_can_pass": True,
        "fmask_window_cache_directory": str(tmp_path),
    }
    result = evaluate_candidate(
        candidate,
        Observation(1, 31.0, -6.0, "2020-06-01"),
        contract,
        object(),
        retrieval,
    )
    assert result.accepted is True
    assert result.chip is None
    assert result.six_band_bytes_read_by_client == 0
    assert calls == ["Fmask"]
    repeated = evaluate_candidate(
        candidate,
        Observation(1, 31.0, -6.0, "2020-06-01"),
        contract,
        object(),
        retrieval,
    )
    assert repeated.accepted is True
    assert repeated.fmask_read.persistent_cache_hit is True
    assert repeated.fmask_read.bytes_read_by_client == 0
    assert calls == ["Fmask"]


def test_temporal_selector_cutoff_spacing_sensor_preference_and_determinism() -> None:
    contract = load_yaml("configs/eo_contract_v1.yaml")
    s30 = contract["eo_primary_collection"]["id"]
    l30 = contract["eo_fallback_collection"]["id"]
    evaluated = [
        make_evaluated("s30-d", s30, "2020-05-31T10:00:00"),  # target-day forbidden
        make_evaluated("s30-a", s30, "2020-05-29T10:00:00"),
        make_evaluated("s30-near-duplicate", s30, "2020-05-27T10:00:00"),
        make_evaluated("s30-b", s30, "2020-05-23T10:00:00"),
        make_evaluated("s30-c", s30, "2020-05-17T10:00:00"),
        make_evaluated("s30-old", s30, "2020-02-01T10:00:00"),  # outside 90 days
        make_evaluated("l30-nearer", l30, "2020-05-28T10:00:00"),
        make_evaluated("l30-fill", l30, "2020-05-11T10:00:00"),
    ]
    first = select_evaluated_candidates(evaluated, "2020-05-31", contract)
    second = select_evaluated_candidates(list(reversed(evaluated)), "2020-05-31", contract)
    assert [item.candidate.product_id for item in first] == [item.candidate.product_id for item in second]
    assert [item.candidate.product_id for item in first] == ["l30-fill", "s30-c", "s30-b", "s30-a"]
    dates = [item.candidate.acquisition_time.date() for item in first]
    assert len(set(dates)) == 4
    assert all((right - left).days >= 5 for left, right in zip(dates, dates[1:]))
    assert all(value < datetime(2020, 5, 31, tzinfo=timezone.utc).date() for value in dates)
    assert sum(item.candidate.collection == s30 for item in first) == 3
    assert first[0].candidate.collection == l30  # chronological output after S30-first selection


def test_band_order_dimensions_t4_shape_and_existing_finite_embeddings() -> None:
    contract = load_yaml("configs/eo_contract_v1.yaml")
    step3 = load_yaml("configs/step3_prithvi.yaml")
    assert contract["band_order"] == ["Blue", "Green", "Red", "Narrow NIR", "SWIR1", "SWIR2"]
    assert required_assets(contract, "HLSS30_2.0") == ["B02", "B03", "B04", "B8A", "B11", "B12", "Fmask"]
    assert required_assets(contract, "HLSL30_2.0") == ["B02", "B03", "B04", "B05", "B06", "B07", "Fmask"]
    frames = pd.read_csv(ROOT / "artifacts/step4_temporal_frames.csv")
    group = frames[frames.source_row_id == frames.source_row_id.iloc[0]].sort_values("frame_index")
    inputs = []
    for row in group.itertuples(index=False):
        with rasterio.open(ROOT / row.local_chip) as src:
            assert (src.count, src.height, src.width) == (6, 224, 224)
            assert list(src.descriptions) == contract["band_order"]
        inputs.append(
            load_prithvi_input(
                ROOT / row.local_chip, ROOT / row.local_fmask, row.eo_acquisition_date,
                row.latitude, row.longitude, step3["eo"], step3["model"],
            )
        )
    stacked = stack_inputs(inputs)
    assert tuple(stacked.pixels.shape) == (1, 6, 4, 224, 224)
    table = pq.read_table(ROOT / "artifacts/step4_temporal_embeddings.parquet").to_pandas()
    matrix = np.stack(table.t4_embedding)
    assert matrix.shape[1] == 192
    assert np.isfinite(matrix).all()


def test_provenance_stability_and_auth_status_contains_no_secret_values() -> None:
    observation = Observation(7, 31.0, -6.0, "2020-05-31")
    candidate = HLSCandidate(
        "HLS.S30.TEST", "HLSS30_2.0", datetime(2020, 5, 20, tzinfo=timezone.utc),
        {}, 3.0, "https://cmr.example.test/item",
    )
    assert stable_provenance_key(candidate, observation, 1) == stable_provenance_key(candidate, observation, 1)
    state = inspect_authentication()
    assert state.credentials_persisted_by_step5 is False
    status = json.loads((ROOT / "artifacts/step5_authentication_status.json").read_text())
    assert status["contains_credentials"] is False
    text = json.dumps(status).lower()
    assert "password" not in text
    assert "token\"" not in text


def test_blank_checkpoint_is_safe_to_resume(tmp_path: Path) -> None:
    checkpoint = tmp_path / "blank.csv"
    checkpoint.write_text("\n", encoding="utf-8")
    assert read_checkpoint_csv(checkpoint).empty


def test_no_persisted_earthdata_secret_assignments_or_netrc() -> None:
    assert not (ROOT / ".netrc").exists()
    assignment = re.compile(
        r"EARTHDATA_(?:USERNAME|PASSWORD|TOKEN)\s*[:=]\s*[\"'][^\"'$\{][^\"']*[\"']",
        re.IGNORECASE,
    )
    roots = [ROOT / "configs", ROOT / "scripts", ROOT / "src", ROOT / "reports", ROOT / "artifacts"]
    for base in roots:
        for path in base.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".py", ".yaml", ".yml", ".md", ".json", ".csv", ".txt"}:
                assert not assignment.search(path.read_text(encoding="utf-8", errors="ignore")), path


def test_real_protected_window_benchmark_is_secret_free_and_frozen_shape() -> None:
    result = json.loads((ROOT / "artifacts/step5_protected_window_benchmark.json").read_text())
    assert result["status"] == "success"
    assert result["authentication"] == "in_memory_nonpersistent"
    assert result["chip_shape"] == [6, 224, 224]
    assert result["accepted"] is True
    assert 0.0 <= result["cloud_fraction"] <= 1.0
    assert 0.0 <= result["valid_fraction"] <= 1.0
    serialized = json.dumps(result).lower()
    for forbidden in ["password", "authorization", "cookie", "signed_url", "token"]:
        assert forbidden not in serialized


def test_grouped_discovery_plan_is_deterministic_and_reduces_requests() -> None:
    sample = pd.read_csv(ROOT / "artifacts/step5_fmask_sample.csv")
    contract = load_yaml("configs/eo_contract_v1.yaml")
    catalog = load_yaml("configs/step5_fmask_pilot.yaml")["catalog"]
    first = build_discovery_plan(sample, contract, catalog)
    second = build_discovery_plan(sample.sample(frac=1.0, random_state=7), contract, catalog)
    assert first == second
    assert first["old_per_row_expected_requests"] == 480
    assert first["root_group_count"] == 8
    assert first["new_grouped_expected_requests"] < 100
    assert not first["scientific_selector_changed"]
    assert all(group["query"]["intersects"]["type"] == "MultiPoint" for group in first["groups"])


def test_repaired_full_plan_is_bounded_bbox_and_row_local() -> None:
    sample = pd.read_csv(ROOT / "artifacts/step5_fmask_sample.csv")
    contract = load_yaml("configs/eo_contract_v1.yaml")
    config = load_yaml("configs/step5_fmask_pilot.yaml")
    plan = build_bbox_discovery_plan(sample, contract, config["catalog"])
    assert plan["sample_rows"] == 480
    assert plan["unique_source_rows"] == 480
    assert plan["root_group_count"] == 139
    assert plan["scientific_selector_changed"] is False
    assert all("bbox" in group["query"] and "intersects" not in group["query"] for group in plan["groups"])
    assert config["catalog"]["metadata_cache_directory"] == "artifacts/step5_full_repaired_row_cache"
    assert config["retrieval"]["population_fmask_only"] is True
    assert config["retrieval"]["stop_after_deterministic_t4"] is True


def test_mgrs_and_stable_hls_granule_identity() -> None:
    sample = pd.read_csv(ROOT / "artifacts/step5_fmask_sample.csv")
    row = sample.loc[sample.source_row_id == 591083].iloc[0]
    assert mgrs_tile_id(float(row.latitude), float(row.longitude)) == "T30STE"
    assert hls_tile_from_product_id("HLS.S30.T30STE.2017214T105649.v2.0") == "T30STE"


def test_grouped_records_equal_independent_point_and_time_filter() -> None:
    contract = load_yaml("configs/eo_contract_v1.yaml")
    observation = Observation(1, 31.0, -6.0, "2020-06-01")
    geometry_here = {
        "type": "Polygon",
        "coordinates": [[[-7.0, 30.0], [-5.0, 30.0], [-5.0, 32.0], [-7.0, 32.0], [-7.0, 30.0]]],
    }
    geometry_elsewhere = {
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]],
    }

    def record(product: str, when: str, geometry: dict) -> dict:
        return {
            "product_id": product,
            "collection": "HLSS30_2.0",
            "acquisition_time": when,
            "assets": {},
            "granule_cloud_percent": 0.0,
            "stable_item_url": f"https://example.test/{product}",
            "hls_tile": "T30STV",
            "geometry": geometry,
            "bbox": None,
        }

    records = [
        record("HLS.S30.T30STV.2020152T000000.v2.0", "2020-05-31T23:00:00+00:00", geometry_here),
        record("HLS.S30.T30STV.2020153T000000.v2.0", "2020-06-01T00:00:00+00:00", geometry_here),
        record("HLS.S30.T30STV.2020061T000000.v2.0", "2020-03-01T00:00:00+00:00", geometry_here),
        record("HLS.S30.T31NAA.2020140T000000.v2.0", "2020-05-19T00:00:00+00:00", geometry_elsewhere),
    ]
    grouped = records_for_observation(records, observation, contract)
    # This is exactly the predicate used by an independent point/[D-90,D) query.
    expected = [records[0]]
    assert [item.product_id for item in grouped] == [item["product_id"] for item in expected]
    assert all(item.acquisition_time.date() < datetime(2020, 6, 1, tzinfo=timezone.utc).date() for item in grouped)


def test_cooldown_probes_were_single_request_and_secret_free() -> None:
    probes = [
        json.loads((ROOT / "artifacts/step5_grouped_cmr_probe_1.json").read_text()),
        json.loads((ROOT / "artifacts/step5_grouped_cmr_probe_2.json").read_text()),
    ]
    for probe in probes:
        assert probe["status_code"] == 200
        assert probe["worker_count"] == 1
        assert probe["concurrency"] == 0
        assert probe["retry_count"] == 0
        assert probe["result_count"] == 0
        serialized = json.dumps(probe).lower()
        for forbidden in ["password", "authorization", "cookie", "signed_url", "token"]:
            assert forbidden not in serialized
    assert probes[1]["wait_after_previous_probe_seconds"] == 10


def test_grouped_zero_result_mismatch_is_a_hard_scientific_gate() -> None:
    validation = json.loads(
        (ROOT / "artifacts/step5_grouped_discovery_validation.json").read_text()
    )
    metrics = json.loads(
        (ROOT / "artifacts/step5_grouped_discovery_metrics.json").read_text()
    )
    assert validation["status"] == "INVALID_QUERY_SEMANTICS"
    assert validation["step4_expected_candidate_rows_with_reuse"] == 10021
    assert validation["grouped_candidate_rows_with_reuse"] == 0
    assert set(validation["group_record_counts"].values()) == {0}
    assert metrics["status"] == "grouped_discovery_invalid_zero_results"
    assert metrics["run_metrics"]["successful_request_count"] == 6
    assert metrics["run_metrics"]["http_429_count"] == 0
    assert metrics["run_metrics"]["retry_count"] == 0


def test_completed_population_t4_artifacts_obey_frozen_temporal_and_qa_contract() -> None:
    availability = pd.read_csv(ROOT / "artifacts/step5_true_t4_availability.csv")
    frames = pd.read_csv(ROOT / "artifacts/step5_true_t4_frames.csv")
    assert len(availability) == 480
    assert availability.source_row_id.nunique() == 480
    assert set(availability.qa_evidence_level) == {"fmask_only"}
    assert int(availability.t4_available.sum()) == 343
    assert set(availability.usable_frame_category) <= {"0", "1", "2", "3", "4+"}
    successful = availability.loc[availability.t4_available]
    assert (successful.selected_frame_count == 4).all()

    assert len(frames) == 48 * 4
    assert frames.source_row_id.nunique() == 48
    assert (frames.groupby("source_row_id").size() == 4).all()
    assert (frames.groupby("source_row_id").product_id.nunique() == 4).all()
    assert (frames.valid_fraction >= 0.90).all()
    assert (frames.cloud_fraction <= 0.10).all()
    assert frames.local_chip.map(lambda value: (ROOT / value).is_file()).all()
    assert frames.local_fmask.map(lambda value: (ROOT / value).is_file()).all()

    for group in frames.groupby("source_row_id", sort=False):
        ordered = group[1].sort_values("frame_index")
        acquisitions = pd.to_datetime(ordered.eo_acquisition_date)
        target = pd.Timestamp(ordered.target_date.iloc[0])
        assert ordered.frame_index.tolist() == [0, 1, 2, 3]
        assert acquisitions.is_monotonic_increasing
        assert acquisitions.nunique() == 4
        assert (acquisitions < target).all()
        assert ((target - acquisitions).dt.days <= 90).all()
        assert (acquisitions.diff().dropna().dt.days >= 5).all()


def test_completed_embeddings_and_reproducibility_are_valid() -> None:
    table = pq.read_table(ROOT / "artifacts/step5_t4_embeddings.parquet").to_pandas()
    matrix = np.stack(table.t4_embedding)
    assert table.source_row_id.nunique() == len(table) == 48
    assert matrix.shape == (48, 192)
    assert np.isfinite(matrix).all()
    assert (matrix.var(axis=1) > 0).all()
    assert np.unique(matrix, axis=0).shape[0] == 48

    reproducibility = json.loads(
        (ROOT / "artifacts/step5_reproducibility.json").read_text()
    )
    assert reproducibility["rows"] == 8
    for key in [
        "all_product_ids_match",
        "all_acquisition_dates_match",
        "all_frame_orders_match",
        "all_qa_selections_match",
        "all_chip_checksums_match",
        "all_fmask_checksums_match",
        "all_preprocessing_exact",
        "all_metadata_cache_hits",
    ]:
        assert reproducibility[key] is True
    assert reproducibility["repeat_embedding_max_abs_difference"] == 0.0
    assert reproducibility["stored_embedding_max_abs_difference"] == 0.0


def test_repaired_catalog_completion_and_contract_approval_are_evidence_backed() -> None:
    metrics = json.loads(
        (ROOT / "artifacts/step5_full_repaired_discovery_metrics.json").read_text()
    )
    validation = json.loads(
        (ROOT / "artifacts/step5_full_repaired_discovery_validation.json").read_text()
    )
    summary = json.loads((ROOT / "artifacts/step5_summary_metrics.json").read_text())
    assert metrics["status"] == "grouped_discovery_complete"
    assert metrics["completed_groups"] == metrics["total_groups"] == 139
    assert metrics["run_metrics"]["request_count"] == 441
    assert metrics["run_metrics"]["http_429_count"] == 0
    assert metrics["run_metrics"]["retry_count"] == 0
    assert validation["status"] == "validated"
    assert summary["sample_rows"] == 480
    assert summary["embedding"]["rows"] == 48
    assert load_yaml("configs/step5_fmask_pilot.yaml")["contract_decision"] == "APPROVED"
    assert load_yaml("configs/eo_eligibility_v1.yaml")["status"] == "approved_after_step5_authenticated_evidence"
