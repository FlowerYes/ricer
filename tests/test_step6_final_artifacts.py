"""Post-completion integrity tests for the frozen Step 6 artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
MARKER = ROOT / "artifacts/step6/test_evaluation_complete.json"
pytestmark = pytest.mark.skipif(not MARKER.exists(), reason="Step 6 retrieval/modeling is not complete")


def load_config() -> dict:
    return yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def eligible_mask(series: pd.Series) -> pd.Series:
    return series if series.dtype == bool else series.eq("True")


def test_matched_cohort_is_complete_unique_and_split_disjoint() -> None:
    config = load_config()
    cohort = pd.read_csv(ROOT / config["outputs"]["matched_cohort"])
    assert len(cohort) == config["population"]["expected_rows"]
    assert cohort.source_row_id.nunique() == len(cohort)
    assert set(cohort.split) == {"train", "validation", "test"}
    sets = {name: set(cohort.loc[cohort.split == name, "source_row_id"]) for name in sets_names()}
    assert sets["train"].isdisjoint(sets["validation"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["validation"].isdisjoint(sets["test"])


def sets_names() -> tuple[str, str, str]:
    return "train", "validation", "test"


def test_all_eligible_embeddings_are_finite_192d_and_exactly_mapped() -> None:
    config = load_config()
    cohort = pd.read_csv(ROOT / config["outputs"]["matched_cohort"])
    eligible = set(cohort.loc[eligible_mask(cohort.eo_eligible), "source_row_id"].astype(int))
    found: set[int] = set()
    parquet = pq.ParquetFile(ROOT / config["outputs"]["embeddings"])
    assert parquet.schema_arrow.field("t4_embedding").type.list_size == 192
    count = 0
    total = np.zeros(192, dtype=np.float64)
    total_squared = np.zeros(192, dtype=np.float64)
    for batch in parquet.iter_batches(batch_size=2048, columns=["source_row_id", "t4_embedding"]):
        frame = batch.to_pandas()
        matrix = np.stack(frame.t4_embedding).astype(np.float32)
        assert matrix.shape == (len(frame), 192)
        assert np.isfinite(matrix).all()
        count += len(matrix)
        total += matrix.sum(axis=0, dtype=np.float64)
        total_squared += np.square(matrix, dtype=np.float64).sum(axis=0)
        found.update(frame.source_row_id.astype(int))
    assert found == eligible
    variance = total_squared / count - np.square(total / count)
    assert np.any(variance > 0)


def test_all_provenance_obeys_frozen_t4_cutoff_and_spacing() -> None:
    config = load_config()
    provenance = str(ROOT / config["outputs"]["provenance"])
    cohort = str(ROOT / config["outputs"]["matched_cohort"])
    connection = duckdb.connect()
    bad_count = connection.execute(
        """WITH p AS (SELECT * FROM read_parquet(?)),
                  c AS (SELECT * FROM read_csv_auto(?)),
                  counts AS (
                    SELECT source_row_id,count(*) n,count(DISTINCT acquisition_time) timestamps,
                           count(DISTINCT product_id) products
                    FROM p GROUP BY source_row_id
                  ),
                  gaps AS (
                    SELECT source_row_id,acquisition_date,
                           lag(acquisition_date) OVER (
                             PARTITION BY source_row_id ORDER BY frame_index
                           ) previous_date
                    FROM p
                  )
            SELECT
              (SELECT count(*) FROM counts WHERE n<>4 OR timestamps<>4 OR products<>4) +
              (SELECT count(*) FROM p JOIN c USING(source_row_id)
               WHERE CAST(p.acquisition_date AS DATE)>=CAST(c.target_date AS DATE)
                  OR p.days_before_target<1 OR p.days_before_target>90
                  OR p.eo_contract_version<>1) +
              (SELECT count(*) FROM gaps WHERE previous_date IS NOT NULL
               AND date_diff('day',CAST(previous_date AS DATE),CAST(acquisition_date AS DATE))<5)
        """,
        [provenance, cohort],
    ).fetchone()[0]
    connection.close()
    assert bad_count == 0


def test_final_models_have_exact_representations_and_no_diagnostic_predictors() -> None:
    config = load_config()
    final = yaml.safe_load((ROOT / config["outputs"]["final_models"]).read_text(encoding="utf-8"))
    approved = set(final["tabular_transformed_features"])
    a = set(final["models"]["A"]["feature_names"])
    b = set(final["models"]["B"]["feature_names"])
    c = set(final["models"]["C"]["feature_names"])
    embedding = {f"prithvi_{index:03d}" for index in range(192)}
    assert a == approved and not (a & embedding)
    assert b == embedding
    assert c == approved | embedding
    for forbidden in ["source_row_id", "is_fire", "spatial_group", "sensor_era",
                      "sensor_composition", "product_id"]:
        assert not any(forbidden in feature for feature in a | b | c)


def test_prediction_artifacts_use_exact_frozen_rows_for_all_three_models() -> None:
    config = load_config()
    cohort = pd.read_csv(ROOT / config["outputs"]["matched_cohort"])
    eligible = eligible_mask(cohort.eo_eligible)
    for split, relative in [
        ("validation", "artifacts/step6/predictions_validation.parquet"),
        ("test", config["outputs"]["predictions_test"]),
    ]:
        predictions = pd.read_parquet(ROOT / relative)
        expected = set(cohort.loc[eligible & cohort.split.eq(split), "source_row_id"].astype(int))
        assert set(predictions.source_row_id.astype(int)) == expected
        assert predictions.source_row_id.nunique() == len(predictions)
        for model in ["a", "b", "c"]:
            assert predictions[f"prob_model_{model}"].notna().all()
            assert predictions[f"pred_model_{model}"].notna().all()


def test_final_configuration_was_hashed_before_one_time_test_evaluation() -> None:
    config = load_config()
    final_path = ROOT / config["outputs"]["final_models"]
    freeze = json.loads((ROOT / "artifacts/step6/final_models_freeze.json").read_text())
    marker = json.loads(MARKER.read_text())
    assert freeze["status"] == "frozen_before_test_evaluation"
    assert freeze["test_evaluated"] is False
    assert freeze["final_models_sha256"] == digest(final_path)
    assert marker["final_models_sha256"] == digest(final_path)
    assert marker["status"] == "one_time_frozen_test_evaluation_complete"
