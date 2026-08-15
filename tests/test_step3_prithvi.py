"""Artifact-backed scientific invariants for the Step 3 Prithvi smoke test."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.eo_retrieval import sha256_file  # noqa: E402
from prithvi.preprocessing import CANONICAL_BANDS, load_prithvi_input  # noqa: E402


@pytest.fixture(scope="module")
def config() -> dict:
    with (ROOT / "configs/step3_prithvi.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@pytest.fixture(scope="module")
def manifest(config: dict) -> pd.DataFrame:
    return pd.read_csv(ROOT / config["eo"]["manifest"])


def test_source_parquet_hash_remains_immutable(config: dict) -> None:
    source = ROOT / config["source"]["parquet"]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == config["source"]["sha256"]


def test_operational_smoke_rows_are_unique_training_only(config: dict) -> None:
    sample = pd.read_csv(ROOT / config["eo"]["operational_sample"])
    assert len(sample) == sample["source_row_id"].nunique() == 24
    assert set(sample["is_fire"]) == {0, 1}
    assert set(sample["season"]) == {"winter", "spring", "summer", "autumn"}
    con = duckdb.connect()
    con.register("sample", sample[["source_row_id"]])
    wrong = con.execute(
        "SELECT count(*) FROM sample s JOIN read_csv_auto(?,header=true) m "
        "ON s.source_row_id=m.source_row_id WHERE m.split<>'train'",
        [str(ROOT / config["source"]["primary_split"])],
    ).fetchone()[0]
    con.close()
    assert wrong == 0


def test_every_acquisition_is_strictly_pre_event(config: dict, manifest: pd.DataFrame) -> None:
    acquisition = pd.to_datetime(manifest["eo_acquisition_time"], utc=True)
    target = pd.to_datetime(manifest["target_date"], utc=True)
    assert (acquisition < target).all()
    assert (manifest["days_before_target"] > 0).all()
    assert (manifest["days_before_target"] <= config["eo"]["lookback_days"]).all()
    assert (manifest["valid_fraction"] >= config["eo"]["min_valid_fraction"]).all()
    assert (manifest["cloud_fraction"] <= config["eo"]["max_cloud_fraction"]).all()


def test_deterministic_row_to_image_mapping(config: dict, manifest: pd.DataFrame) -> None:
    assert len(manifest) == manifest["source_row_id"].nunique() == manifest["product_id"].count() == 24
    for row in manifest.itertuples(index=False):
        assert sha256_file(ROOT / row.local_chip) == row.chip_sha256
        assert sha256_file(ROOT / row.local_fmask) == row.fmask_sha256


def test_six_band_preprocessing_and_metadata(config: dict, manifest: pd.DataFrame) -> None:
    for row in manifest.itertuples(index=False):
        inputs = load_prithvi_input(
            ROOT / row.local_chip,
            ROOT / row.local_fmask,
            str(row.eo_acquisition_date),
            float(row.latitude),
            float(row.longitude),
            config["eo"],
            config["model"],
        )
        assert tuple(inputs.pixels.shape) == tuple(config["model"]["input_shape"])
        assert tuple(inputs.temporal_coords.shape) == (1, 1, 2)
        assert tuple(inputs.location_coords.shape) == (1, 2)
        assert tuple(inputs.valid_patch_mask.shape) == (1, 196)
        assert np.isfinite(inputs.pixels.numpy()).all()
        assert 1 <= int(inputs.temporal_coords[0, 0, 1]) <= 366
        assert -90 <= float(inputs.location_coords[0, 0]) <= 90
        assert -180 <= float(inputs.location_coords[0, 1]) <= 180
    assert tuple(config["eo"]["canonical_band_order"]) == CANONICAL_BANDS


def test_embeddings_are_finite_fixed_width_and_deterministic(config: dict) -> None:
    table = pq.read_table(ROOT / config["model"]["output_embeddings"])
    frame = table.to_pandas()
    matrix = np.stack(frame["embedding"].to_numpy())
    assert len(frame) == 24
    assert matrix.shape == (24, config["model"]["expected_embedding_dim"])
    assert np.isfinite(matrix).all()
    assert np.all(np.var(matrix, axis=1) > 0)
    assert np.unique(matrix, axis=0).shape[0] == 24
    metrics = json.loads((ROOT / config["model"]["embedding_metrics"]).read_text(encoding="utf-8"))
    assert metrics["repeat_sample_count"] >= 3
    assert metrics["repeat_max_abs_difference"] <= 1e-6
    assert metrics["metadata_ablation_all_changed"] is True
