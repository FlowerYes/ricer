"""Integrity tests for the immutable Step 2 source and derived split contracts."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import duckdb
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "fire_dataset_v1.0.0.parquet"
EXPECTED_SHA256 = "266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e"
EXPECTED_ROWS = 934_586
DUPLICATE_RETAIN = 378_492
DUPLICATE_EXCLUDE = 413_391
MANIFESTS = {
    "temporal_reference": ROOT / "artifacts/splits/temporal_reference.csv",
    "spatial_holdout": ROOT / "artifacts/splits/spatial_holdout.csv",
    "spatiotemporal_primary": ROOT / "artifacts/splits/spatiotemporal_primary.csv",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def db() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    source_sql = str(SOURCE).replace("'", "''")
    connection.execute(
        f"CREATE VIEW source AS SELECT * FROM read_parquet('{source_sql}', file_row_number=true)"
    )
    for name, path in MANIFESTS.items():
        path_sql = str(path).replace("'", "''")
        connection.execute(
            f"CREATE TABLE {name} AS SELECT * FROM read_csv_auto('{path_sql}', header=true)"
        )
    yield connection
    connection.close()


def split_groups(db: duckdb.DuckDBPyConnection, manifest: str, split: str) -> set[str]:
    return {
        row[0]
        for row in db.execute(
            f"SELECT DISTINCT station_or_spatial_group FROM {manifest} WHERE split=?", [split]
        ).fetchall()
    }


def test_source_sha256_and_physical_row_identifier(db: duckdb.DuckDBPyConnection) -> None:
    assert sha256(SOURCE) == EXPECTED_SHA256
    count, unique_rows, first_row, last_row, id_mismatches = db.execute(
        "SELECT count(*),count(DISTINCT file_row_number),min(file_row_number),max(file_row_number),"
        "count(*) FILTER (WHERE file_row_number<>row_id) FROM source"
    ).fetchone()
    assert (count, unique_rows, first_row, last_row, id_mismatches) == (
        EXPECTED_ROWS,
        EXPECTED_ROWS,
        0,
        EXPECTED_ROWS - 1,
        0,
    )


@pytest.mark.parametrize("manifest", MANIFESTS)
def test_manifest_row_source_and_target_integrity(
    db: duckdb.DuckDBPyConnection, manifest: str
) -> None:
    stats = db.execute(
        f"SELECT count(*),count(DISTINCT source_row_id),min(source_row_id),max(source_row_id),"
        "count(*) FILTER (WHERE split IN ('train','validation','test')) "
        f"FROM {manifest}"
    ).fetchone()
    assert stats[:4] == (EXPECTED_ROWS, EXPECTED_ROWS, 0, EXPECTED_ROWS - 1)
    assert stats[4] > 0
    mismatches = db.execute(
        f"SELECT count(*) FROM {manifest} m JOIN source s ON m.source_row_id=s.file_row_number "
        "WHERE m.target<>s.is_fire OR m.year<>s.year"
    ).fetchone()[0]
    assert mismatches == 0


@pytest.mark.parametrize("manifest", MANIFESTS)
def test_manifest_exclusion_reasons_are_consistent(
    db: duckdb.DuckDBPyConnection, manifest: str
) -> None:
    included_with_reason, excluded_without_reason = db.execute(
        f"SELECT count(*) FILTER (WHERE split<>'excluded' AND coalesce(exclusion_reason,'')<>''),"
        "count(*) FILTER (WHERE split='excluded' AND coalesce(exclusion_reason,'')='') "
        f"FROM {manifest}"
    ).fetchone()
    assert included_with_reason == 0
    assert excluded_without_reason == 0


def test_temporal_integrity(db: duckdb.DuckDBPyConnection) -> None:
    violations = db.execute(
        "SELECT count(*) FROM temporal_reference WHERE "
        "(split='train' AND year NOT BETWEEN 2013 AND 2020) OR "
        "(split='validation' AND year<>2021) OR (split='test' AND year<>2022)"
    ).fetchone()[0]
    assert violations == 0
    assert db.execute(
        "SELECT max(year)<(SELECT min(year) FROM temporal_reference WHERE split='validation') "
        "FROM temporal_reference WHERE split='train'"
    ).fetchone()[0]
    assert db.execute(
        "SELECT max(year)<(SELECT min(year) FROM temporal_reference WHERE split='test') "
        "FROM temporal_reference WHERE split='validation'"
    ).fetchone()[0]


def test_spatial_holdout_groups_are_disjoint(db: duckdb.DuckDBPyConnection) -> None:
    train = split_groups(db, "spatial_holdout", "train")
    validation = split_groups(db, "spatial_holdout", "validation")
    test = split_groups(db, "spatial_holdout", "test")
    assert train and validation and test
    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)


def test_primary_spatiotemporal_integrity(db: duckdb.DuckDBPyConnection) -> None:
    violations = db.execute(
        "SELECT count(*) FROM spatiotemporal_primary WHERE "
        "(split='train' AND year NOT BETWEEN 2013 AND 2020) OR "
        "(split='validation' AND year<>2021) OR (split='test' AND year<>2022)"
    ).fetchone()[0]
    assert violations == 0
    train = split_groups(db, "spatiotemporal_primary", "train")
    validation = split_groups(db, "spatiotemporal_primary", "validation")
    test = split_groups(db, "spatiotemporal_primary", "test")
    assert train and validation and test
    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)


@pytest.mark.parametrize("manifest", MANIFESTS)
def test_exact_space_date_event_proxy_does_not_cross_splits(
    db: duckdb.DuckDBPyConnection, manifest: str
) -> None:
    # No explicit event ID exists. Exact target date + point coordinate is the
    # strongest source-supported event proxy; wider fire-complex grouping remains unresolved.
    crossings = db.execute(
        f"SELECT count(*) FROM (SELECT s.acq_date,s.latitude,s.longitude "
        f"FROM {manifest} m JOIN source s ON m.source_row_id=s.file_row_number "
        "WHERE m.split IN ('train','validation','test') GROUP BY 1,2,3 "
        "HAVING count(DISTINCT m.split)>1)"
    ).fetchone()[0]
    assert crossings == 0


@pytest.mark.parametrize("manifest", MANIFESTS)
def test_duplicate_pair_is_retained_and_excluded(
    db: duckdb.DuckDBPyConnection, manifest: str
) -> None:
    rows = dict(
        db.execute(
            f"SELECT source_row_id,split FROM {manifest} WHERE source_row_id IN (?,?)",
            [DUPLICATE_RETAIN, DUPLICATE_EXCLUDE],
        ).fetchall()
    )
    assert rows[DUPLICATE_RETAIN] in {"train", "validation", "test"}
    assert rows[DUPLICATE_EXCLUDE] == "excluded"
    reason = db.execute(
        f"SELECT exclusion_reason FROM {manifest} WHERE source_row_id=?", [DUPLICATE_EXCLUDE]
    ).fetchone()[0]
    assert reason == f"duplicate_of_{DUPLICATE_RETAIN}"


def test_feature_policy_assigns_every_source_column_exactly_once(db: duckdb.DuckDBPyConnection) -> None:
    with (ROOT / "configs/feature_policy.yaml").open(encoding="utf-8") as handle:
        policy = yaml.safe_load(handle)
    grouped = [feature for group in policy["groups"].values() for feature in group["features"]]
    source_columns = {row[0] for row in db.execute("DESCRIBE source").fetchall()} - {
        "file_row_number"
    }
    assert len(grouped) == len(set(grouped)) == 241
    assert set(grouped) == source_columns
    assert set(policy["per_feature"]) == source_columns
    for name, group in policy["groups"].items():
        assert group["count"] == len(group["features"]), name


def test_smoke_sample_is_small_diverse_and_training_only(
    db: duckdb.DuckDBPyConnection,
) -> None:
    with (ROOT / "artifacts/prithvi_smoke_sample.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert 16 <= len(rows) <= 32
    assert {int(row["is_fire"]) for row in rows} == {0, 1}
    assert len({row["year"] for row in rows}) >= 4
    assert len({row["spatial_group"] for row in rows}) >= 4
    assert {row["season"] for row in rows} == {"winter", "spring", "summer", "autumn"}
    ids = [int(row["source_row_id"]) for row in rows]
    placeholders = ",".join("?" for _ in ids)
    wrong_partition = db.execute(
        f"SELECT count(*) FROM spatiotemporal_primary WHERE source_row_id IN ({placeholders}) AND split<>'train'",
        ids,
    ).fetchone()[0]
    assert wrong_partition == 0
    assert len(ids) == len(set(ids))
