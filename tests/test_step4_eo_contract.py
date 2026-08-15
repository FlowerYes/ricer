"""Contract and artifact invariants for the frozen Step 4 EO design."""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.multitemporal import select_temporal_frames  # noqa: E402


@pytest.fixture(scope="module")
def contract() -> dict:
    with (ROOT / "configs/eo_contract_v1.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def chunked_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_rows_train_only(frame: pd.DataFrame) -> None:
    con = duckdb.connect()
    con.register("sample", frame[["source_row_id"]].drop_duplicates())
    wrong = con.execute(
        "SELECT count(*) FROM sample s JOIN read_csv_auto(?,header=true) m "
        "ON s.source_row_id=m.source_row_id WHERE m.split<>'train'",
        [str(ROOT / "artifacts/splits/spatiotemporal_primary.csv")],
    ).fetchone()[0]
    con.close()
    assert wrong == 0


def test_source_hash_and_contract_parse(contract: dict) -> None:
    assert chunked_sha256(ROOT / contract["source_dataset"]) == contract["source_dataset_sha256"]
    assert contract["contract_version"] == 1
    assert contract["contract_status"] == "frozen"


def test_every_scale_critical_contract_field_is_explicit(contract: dict) -> None:
    required = {
        "prediction_task",
        "prediction_cutoff",
        "target_window",
        "forecast_horizon",
        "eo_primary_collection",
        "eo_fallback_collection",
        "archive_provider",
        "archive_endpoint",
        "spatial_resolution_m",
        "chip_height",
        "chip_width",
        "bands",
        "band_order",
        "qa_source",
        "qa_policy",
        "cloud_policy",
        "minimum_valid_fraction",
        "lookback_window_days",
        "temporal_mode",
        "num_frames",
        "minimum_frame_separation_days",
        "temporal_selection_rule",
        "missing_frame_policy",
        "no_imagery_policy",
        "reprojection_policy",
        "resampling_policy",
        "prithvi_model",
        "prithvi_revision",
        "prithvi_encoder_block",
        "metadata_policy",
        "pooling_method",
        "embedding_dimension",
        "embedding_dtype",
        "cache_policy",
    }
    assert required.issubset(contract)
    assert all(contract[key] is not None and contract[key] != "" for key in required)


def test_selection_policy_has_no_label_and_no_post_target_fallback(contract: dict) -> None:
    assert "is_fire" not in inspect.signature(select_temporal_frames).parameters
    assert contract["prediction_cutoff"]["post_target_fallback_allowed"] is False
    assert contract["prediction_cutoff"]["latest_allowed_date"] == "D-1"
    assert contract["temporal_selection_rule"]["candidate_interval"] == "[D-90 days, D)"
    assert "post-D" in contract["missing_frame_policy"]


def test_train_only_step4_development_rows() -> None:
    assert_rows_train_only(pd.read_csv(ROOT / "artifacts/eo_availability_sample.csv"))
    assert_rows_train_only(pd.read_csv(ROOT / "artifacts/step4_temporal_frames.csv"))


def test_temporal_frames_obey_cutoff_spacing_and_order(contract: dict) -> None:
    frames = pd.read_csv(ROOT / "artifacts/step4_temporal_frames.csv")
    assert len(frames) == 48
    assert frames.source_row_id.nunique() == 12
    acquisition = pd.to_datetime(frames.eo_acquisition_time, utc=True)
    target = pd.to_datetime(frames.target_date, utc=True)
    assert (acquisition < target).all()
    assert frames.days_before_target.between(1, contract["lookback_window_days"]).all()
    for _, group in frames.groupby("source_row_id"):
        ordered = group.sort_values("frame_index")
        dates = pd.to_datetime(ordered.eo_acquisition_date).dt.date.tolist()
        assert dates == sorted(dates)
        assert len(dates) == contract["num_frames"]
        assert min((b - a).days for a, b in zip(dates, dates[1:])) >= contract["minimum_frame_separation_days"]


def test_fewer_than_four_frames_is_unavailable_not_padded() -> None:
    audit = pd.read_csv(ROOT / "artifacts/step4_temporal_candidate_audit.csv")
    unavailable = audit[audit.status == "insufficient_frames_unavailable"]
    frames = pd.read_csv(ROOT / "artifacts/step4_temporal_frames.csv")
    assert len(unavailable) >= 1
    assert set(unavailable.source_row_id).isdisjoint(set(frames.source_row_id))


def test_band_qa_and_geometry_are_frozen(contract: dict) -> None:
    assert contract["band_order"] == ["Blue", "Green", "Red", "Narrow NIR", "SWIR1", "SWIR2"]
    assert contract["qa_source"] == "HLS v2 Fmask asset"
    assert set(contract["qa_policy"]["rejected_bits"]) == {0, 1, 2, 3, 4}
    assert contract["cloud_policy"]["maximum_cloud_fraction"] == 0.10
    assert contract["minimum_valid_fraction"] == 0.90
    assert (contract["chip_height"], contract["chip_width"], contract["spatial_resolution_m"]) == (224, 224, 30)


def test_t1_t4_shapes_metadata_embeddings_and_determinism(contract: dict) -> None:
    metrics = json.loads((ROOT / "artifacts/step4_temporal_metrics.json").read_text(encoding="utf-8"))
    assert metrics["t1"]["input_shape"] == [1, 6, 1, 224, 224]
    assert metrics["t4"]["input_shape"] == [1, 6, 4, 224, 224]
    assert metrics["t1"]["temporal_metadata_shape"] == [1, 1, 2]
    assert metrics["t4"]["temporal_metadata_shape"] == [1, 4, 2]
    assert metrics["t1"]["embedding_dimension"] == metrics["t4"]["embedding_dimension"] == contract["embedding_dimension"]
    assert metrics["t1"]["all_finite"] and metrics["t4"]["all_finite"]
    assert metrics["t1"]["repeat_max_abs_difference"] <= 1e-6
    assert metrics["t4"]["repeat_max_abs_difference"] <= 1e-6
    table = pq.read_table(ROOT / "artifacts/step4_temporal_embeddings.parquet").to_pandas()
    assert len(table) == 12
    assert np.stack(table.t1_embedding).shape == (12, 192)
    assert np.stack(table.t4_embedding).shape == (12, 192)
    assert np.isfinite(np.stack(table.t1_embedding)).all()
    assert np.isfinite(np.stack(table.t4_embedding)).all()


def test_cache_mapping_and_checksums_are_deterministic() -> None:
    frames = pd.read_csv(ROOT / "artifacts/step4_temporal_frames.csv")
    assert frames.cache_key.str.fullmatch(r"[0-9a-f]{64}").all()
    assert frames.cache_key.nunique() == len(frames)
    for row in frames.itertuples(index=False):
        assert chunked_sha256(ROOT / row.local_chip) == row.chip_sha256
        assert chunked_sha256(ROOT / row.local_fmask) == row.fmask_sha256


def test_bounded_availability_artifact_is_complete() -> None:
    sample = pd.read_csv(ROOT / "artifacts/eo_availability_sample.csv")
    assert 500 <= len(sample) <= 2000
    assert sample.source_row_id.nunique() == len(sample)
    assert set(sample.year) == set(range(2013, 2021))
    assert set(sample.is_fire) == {0, 1}
    assert sample.spatial_group.nunique() >= 4
    assert set(sample.season) == {"winter", "spring", "summer", "autumn"}
    assert not (sample.status == "catalog_error").any()
    assert sample.catalog_query_count.eq(1).all()
