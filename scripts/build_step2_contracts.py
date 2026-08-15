#!/usr/bin/env python3
"""Build Step 2 data contracts, diagnostics, and leakage-safe split manifests.

The immutable parquet is opened read-only. Every output is a compact config,
report-support table, or row-reference manifest; source features are never
rewritten or copied into a modeling table.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import duckdb
import numpy as np
import pyarrow.parquet as pq
import yaml
from scipy import stats


EXPECTED_SHA256 = "266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e"
RANDOM_SEED = 20260815
DUPLICATE_RETAIN = 378492
DUPLICATE_EXCLUDE = 413391
POLICY_GROUPS = (
    "ALLOWED_DYNAMIC",
    "ALLOWED_STATIC",
    "EXCLUDED_LEAKAGE",
    "EXCLUDED_REDUNDANT",
    "EXCLUDED_MISSINGNESS",
    "UNCERTAIN_TIMING",
    "DIAGNOSTIC_ONLY",
)
LAG_FAMILIES = (
    "average_temperature",
    "maximum_temperature",
    "minimum_temperature",
    "precipitation",
    "wind_speed",
    "maximum_sustained_wind_speed",
    "wind_gust",
    "dew_point",
    "fog",
    "thunder",
)
NUMERIC_SHIFT_FEATURES = (
    "latitude",
    "longitude",
    "NDVI",
    "SoilMoisture",
    "sea_distance",
    "average_temperature_lag_1",
    "maximum_temperature_lag_1",
    "minimum_temperature_lag_1",
    "precipitation_lag_1",
    "wind_speed_lag_1",
    "dew_point_lag_1",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build deterministic Step 2 contracts and manifests without modifying source parquet.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", type=Path, default=Path("fire_dataset_v1.0.0.parquet"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory-limit", default="8GB")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--minimum-evaluation-class-rows",
        type=int,
        default=5_000,
        help="Minimum negatives and positives in each optimized validation/test slice.",
    )
    return parser.parse_args(argv)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def quote_literal(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    cursor = con.execute(sql)
    names = [item[0] for item in cursor.description]
    return [dict(zip(names, values)) for values in cursor.fetchall()]


def dump_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False, width=120), encoding="utf-8")


def build_station_map(con: duckdb.DuckDBPyConnection, artifact_dir: Path) -> dict[tuple[float, float], str]:
    coordinates = con.execute(
        "SELECT DISTINCT station_lat::DOUBLE, station_lon::DOUBLE FROM source_data ORDER BY 1,2"
    ).fetchall()
    mapping = {tuple(values): f"station_{index:02d}" for index, values in enumerate(coordinates)}
    con.execute("CREATE TEMP TABLE station_lookup(station_lat DOUBLE, station_lon DOUBLE, station_group VARCHAR)")
    con.executemany(
        "INSERT INTO station_lookup VALUES (?, ?, ?)",
        [(lat, lon, group) for (lat, lon), group in mapping.items()],
    )
    con.execute(
        "CREATE VIEW data AS SELECT s.*, l.station_group FROM source_data s "
        "JOIN station_lookup l ON s.station_lat::DOUBLE=l.station_lat AND s.station_lon::DOUBLE=l.station_lon"
    )
    rows = fetch_dicts(
        con,
        "SELECT station_group, station_lat, station_lon, count(*)::BIGINT AS rows, "
        "count(*) FILTER(WHERE is_fire=0)::BIGINT AS negatives, "
        "count(*) FILTER(WHERE is_fire=1)::BIGINT AS positives, round(100*avg(is_fire),6) AS positive_rate, "
        "min(year) AS first_year, max(year) AS last_year, count(DISTINCT year)::INTEGER AS observed_years, "
        "count(DISTINCT CAST(acq_date AS DATE))::INTEGER AS observed_dates, "
        "min(latitude) AS min_latitude, max(latitude) AS max_latitude, "
        "min(longitude) AS min_longitude, max(longitude) AS max_longitude, "
        "round(100*avg(precipitation_outlier_flag::INTEGER),6) AS precipitation_flag_rate "
        "FROM data GROUP BY 1,2,3 ORDER BY 1",
    )
    write_csv(
        artifact_dir / "station_groups.csv",
        [
            "station_group",
            "station_lat",
            "station_lon",
            "rows",
            "negatives",
            "positives",
            "positive_rate",
            "first_year",
            "last_year",
            "observed_years",
            "observed_dates",
            "min_latitude",
            "max_latitude",
            "min_longitude",
            "max_longitude",
            "precipitation_flag_rate",
        ],
        rows,
    )
    return mapping


def validate_source_rows(con: duckdb.DuckDBPyConnection, artifact_dir: Path, source_hash: str) -> None:
    row = con.execute(
        "SELECT count(*)::BIGINT, count(DISTINCT file_row_number)::BIGINT, "
        "min(file_row_number)::BIGINT, max(file_row_number)::BIGINT, "
        "count(*) FILTER(WHERE file_row_number<>row_id)::BIGINT, "
        "count(DISTINCT row_id)::BIGINT FROM source_data"
    ).fetchone()
    metrics = [
        {"metric": "source_sha256", "value": source_hash, "expected": EXPECTED_SHA256, "status": "pass"},
        {"metric": "row_count", "value": row[0], "expected": 934586, "status": "pass" if row[0] == 934586 else "fail"},
        {"metric": "unique_physical_row_indices", "value": row[1], "expected": row[0], "status": "pass" if row[1] == row[0] else "fail"},
        {"metric": "minimum_source_row_id", "value": row[2], "expected": 0, "status": "pass" if row[2] == 0 else "fail"},
        {"metric": "maximum_source_row_id", "value": row[3], "expected": row[0] - 1, "status": "pass" if row[3] == row[0] - 1 else "fail"},
        {"metric": "physical_index_row_id_mismatches", "value": row[4], "expected": 0, "status": "pass" if row[4] == 0 else "fail"},
        {"metric": "unique_existing_row_ids", "value": row[5], "expected": row[0], "status": "pass" if row[5] == row[0] else "fail"},
    ]
    write_csv(artifact_dir / "source_row_id_validation.csv", ["metric", "value", "expected", "status"], metrics)
    if any(item["status"] != "pass" for item in metrics):
        raise RuntimeError("Stable source_row_id validation failed")


def lag_consistency(con: duckdb.DuckDBPyConnection, output: Path) -> None:
    rows: list[dict[str, Any]] = []
    for family in LAG_FAMILIES:
        values = ",".join(
            f"any_value({quote_identifier(f'{family}_lag_{index}')}) AS l{index}" for index in range(1, 16)
        )
        comparisons = ",".join(
            f"count(*) FILTER(WHERE a.l{index} IS NOT DISTINCT FROM b.l{index + 1})::BIGINT AS m{index},"
            f"count(*) FILTER(WHERE a.l{index} IS DISTINCT FROM b.l{index + 1})::BIGINT AS x{index}"
            for index in range(1, 15)
        )
        result = con.execute(
            "WITH station_day AS (SELECT station_group, CAST(acq_date AS DATE) AS d, "
            + values
            + " FROM data GROUP BY 1,2), checks AS (SELECT "
            + comparisons
            + " FROM station_day a JOIN station_day b ON a.station_group=b.station_group AND b.d=a.d+1) SELECT * FROM checks"
        ).fetchone()
        matches = int(sum(result[0::2]))
        mismatches = int(sum(result[1::2]))
        rows.append(
            {
                "feature_family": family,
                "cross_day_shift_matches": matches,
                "cross_day_shift_mismatches": mismatches,
                "match_percent": round(100.0 * matches / (matches + mismatches), 6),
                "interpretation": "Sequence order is internally coherent; this does not prove lag_1 is anchored to D-1.",
            }
        )
    write_csv(
        output,
        ["feature_family", "cross_day_shift_matches", "cross_day_shift_mismatches", "match_percent", "interpretation"],
        rows,
    )


def negative_control_artifacts(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    totals = {int(target): int(count) for target, count in con.execute("SELECT is_fire,count(*) FROM data GROUP BY 1").fetchall()}
    temporal_rows: list[dict[str, Any]] = []
    for dimension in ("year", "month", "season", "day_of_year"):
        q = quote_identifier(dimension)
        for value, negatives, positives in con.execute(
            f"SELECT {q}, count(*) FILTER(WHERE is_fire=0)::BIGINT, "
            f"count(*) FILTER(WHERE is_fire=1)::BIGINT FROM data GROUP BY 1 ORDER BY 1"
        ).fetchall():
            temporal_rows.append(
                {
                    "dimension": dimension,
                    "value": value,
                    "negative_count": negatives,
                    "positive_count": positives,
                    "total_count": negatives + positives,
                    "positive_rate": round(100.0 * positives / (negatives + positives), 6),
                    "negative_share_within_class": round(100.0 * negatives / totals[0], 6),
                    "positive_share_within_class": round(100.0 * positives / totals[1], 6),
                    "absolute_count_difference": abs(positives - negatives),
                }
            )
    write_csv(
        output_dir / "temporal_comparison.csv",
        [
            "dimension",
            "value",
            "negative_count",
            "positive_count",
            "total_count",
            "positive_rate",
            "negative_share_within_class",
            "positive_share_within_class",
            "absolute_count_difference",
        ],
        temporal_rows,
    )
    daily = fetch_dicts(
        con,
        "SELECT CAST(acq_date AS DATE) AS date, count(*) FILTER(WHERE is_fire=0)::BIGINT AS negative_count, "
        "count(*) FILTER(WHERE is_fire=1)::BIGINT AS positive_count, "
        "abs(count(*) FILTER(WHERE is_fire=1)-count(*) FILTER(WHERE is_fire=0))::BIGINT AS absolute_difference "
        "FROM data GROUP BY 1 ORDER BY 1",
    )
    write_csv(output_dir / "daily_matching.csv", ["date", "negative_count", "positive_count", "absolute_difference"], daily)

    station_rows = fetch_dicts(
        con,
        "SELECT station_group,station_lat,station_lon,count(*) FILTER(WHERE is_fire=0)::BIGINT AS negative_count, "
        "count(*) FILTER(WHERE is_fire=1)::BIGINT AS positive_count, round(100*avg(is_fire),6) AS positive_rate, "
        "count(DISTINCT year)::INTEGER AS observed_years FROM data GROUP BY 1,2,3 ORDER BY 1",
    )
    write_csv(
        output_dir / "station_comparison.csv",
        ["station_group", "station_lat", "station_lon", "negative_count", "positive_count", "positive_rate", "observed_years"],
        station_rows,
    )
    spatial_rows = fetch_dicts(
        con,
        "SELECT is_fire AS target, count(*)::BIGINT AS rows, count(DISTINCT (latitude,longitude))::BIGINT AS unique_points, "
        "min(latitude) AS min_latitude, quantile_cont(latitude,0.25) AS q1_latitude, median(latitude) AS median_latitude, "
        "quantile_cont(latitude,0.75) AS q3_latitude, max(latitude) AS max_latitude, "
        "min(longitude) AS min_longitude, quantile_cont(longitude,0.25) AS q1_longitude, median(longitude) AS median_longitude, "
        "quantile_cont(longitude,0.75) AS q3_longitude, max(longitude) AS max_longitude, "
        "avg(sea_distance) AS mean_sea_distance FROM data GROUP BY 1 ORDER BY 1",
    )
    write_csv(
        output_dir / "spatial_comparison.csv",
        list(spatial_rows[0].keys()),
        spatial_rows,
    )

    adjacency = con.execute(
        "WITH ordered AS (SELECT file_row_number,is_fire,acq_date,station_group,latitude,longitude, "
        "lag(is_fire) OVER(ORDER BY file_row_number) AS previous_target, "
        "lag(acq_date) OVER(ORDER BY file_row_number) AS previous_date, "
        "lag(station_group) OVER(ORDER BY file_row_number) AS previous_station "
        "FROM data) SELECT count(*) FILTER(WHERE previous_target IS NOT NULL)::BIGINT, "
        "count(*) FILTER(WHERE is_fire<>previous_target)::BIGINT, "
        "count(*) FILTER(WHERE is_fire<>previous_target AND acq_date=previous_date)::BIGINT, "
        "count(*) FILTER(WHERE is_fire<>previous_target AND station_group=previous_station)::BIGINT, "
        "corr(is_fire,previous_target) FROM ordered"
    ).fetchone()
    exact = con.execute(
        "SELECT "
        "(SELECT count(*) FROM (SELECT latitude,longitude FROM data GROUP BY 1,2 HAVING min(is_fire)<>max(is_fire))),"
        "(SELECT count(*) FROM (SELECT acq_date,latitude,longitude FROM data GROUP BY 1,2,3 HAVING min(is_fire)<>max(is_fire))),"
        "(SELECT count(*) FROM (SELECT station_group,CAST(acq_date AS DATE) d FROM data GROUP BY 1,2 HAVING min(is_fire)<>max(is_fire))),"
        "(SELECT count(DISTINCT n.file_row_number) FROM data n JOIN "
        "(SELECT DISTINCT station_group,CAST(acq_date AS DATE) d FROM data WHERE is_fire=1) p "
        "ON n.station_group=p.station_group AND CAST(n.acq_date AS DATE)=p.d WHERE n.is_fire=0)"
    ).fetchone()

    con.execute(
        "CREATE TEMP TABLE near_pairs AS SELECT n.file_row_number::BIGINT AS negative_source_row_id, "
        "p.file_row_number::BIGINT AS positive_source_row_id, CAST(n.acq_date AS DATE) AS negative_date, "
        "CAST(p.acq_date AS DATE) AS positive_date, "
        "abs(CAST(n.acq_date AS DATE)-CAST(p.acq_date AS DATE))::INTEGER AS day_difference, "
        "6371.0088*2*asin(sqrt(pow(sin(radians((n.latitude-p.latitude)/2)),2)+"
        "cos(radians(n.latitude))*cos(radians(p.latitude))*pow(sin(radians((n.longitude-p.longitude)/2)),2))) AS distance_km, "
        "n.latitude AS negative_latitude,n.longitude AS negative_longitude,p.latitude AS positive_latitude,p.longitude AS positive_longitude, "
        "n.station_group AS negative_station_group,p.station_group AS positive_station_group "
        "FROM data n JOIN data p ON n.is_fire=0 AND p.is_fire=1 "
        "AND abs(CAST(n.acq_date AS DATE)-CAST(p.acq_date AS DATE))<=1 "
        "AND abs(n.latitude-p.latitude)<=0.1 AND abs(n.longitude-p.longitude)<=0.12"
    )
    proximity_summary = con.execute(
        "WITH nearest AS (SELECT negative_source_row_id,min(distance_km) FILTER(WHERE day_difference=0) AS same_day_km, "
        "min(distance_km) AS plusminus1_km FROM near_pairs GROUP BY 1) SELECT "
        "count(*) FILTER(WHERE same_day_km<=1),count(*) FILTER(WHERE same_day_km<=5),count(*) FILTER(WHERE same_day_km<=10),"
        "count(*) FILTER(WHERE plusminus1_km<=1),count(*) FILTER(WHERE plusminus1_km<=5),count(*) FILTER(WHERE plusminus1_km<=10) FROM nearest"
    ).fetchone()
    candidates = fetch_dicts(
        con,
        "WITH ranked AS (SELECT *,row_number() OVER(PARTITION BY negative_source_row_id "
        "ORDER BY distance_km,day_difference,positive_source_row_id) AS rn FROM near_pairs WHERE distance_km<=5) "
        "SELECT negative_source_row_id,positive_source_row_id,negative_date,positive_date,day_difference,distance_km,"
        "negative_latitude,negative_longitude,positive_latitude,positive_longitude,negative_station_group,positive_station_group "
        "FROM ranked WHERE rn=1 ORDER BY negative_source_row_id",
    )
    write_csv(output_dir / "proximity_candidates.csv", list(candidates[0].keys()), candidates)

    metrics = [
        ("adjacent_row_comparisons", adjacency[0]),
        ("adjacent_opposite_label_pairs", adjacency[1]),
        ("adjacent_opposite_label_same_date", adjacency[2]),
        ("adjacent_opposite_label_same_station", adjacency[3]),
        ("adjacent_label_correlation", adjacency[4]),
        ("exact_coordinates_shared_across_classes", exact[0]),
        ("exact_date_coordinates_shared_across_classes", exact[1]),
        ("station_dates_with_both_classes", exact[2]),
        ("negative_rows_sharing_station_date_with_positive", exact[3]),
        ("negative_within_1km_same_day", proximity_summary[0]),
        ("negative_within_5km_same_day", proximity_summary[1]),
        ("negative_within_10km_same_day", proximity_summary[2]),
        ("negative_within_1km_plusminus_1day", proximity_summary[3]),
        ("negative_within_5km_plusminus_1day", proximity_summary[4]),
        ("negative_within_10km_plusminus_1day", proximity_summary[5]),
    ]
    write_csv(
        output_dir / "pairing_and_contamination_summary.csv",
        ["metric", "value"],
        ({"metric": key, "value": value} for key, value in metrics),
    )


def precipitation_artifacts(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    queries = {
        "by_class.csv": (
            "SELECT is_fire AS target,count(*)::BIGINT AS rows,sum(precipitation_outlier_flag::INTEGER)::BIGINT AS flagged,"
            "round(100*avg(precipitation_outlier_flag::INTEGER),6) AS flagged_percent FROM data GROUP BY 1 ORDER BY 1"
        ),
        "by_year.csv": (
            "SELECT year,count(*)::BIGINT AS rows,sum(precipitation_outlier_flag::INTEGER)::BIGINT AS flagged,"
            "round(100*avg(precipitation_outlier_flag::INTEGER),6) AS flagged_percent FROM data GROUP BY 1 ORDER BY 1"
        ),
        "by_station.csv": (
            "SELECT station_group,count(*)::BIGINT AS rows,sum(precipitation_outlier_flag::INTEGER)::BIGINT AS flagged,"
            "round(100*avg(precipitation_outlier_flag::INTEGER),6) AS flagged_percent FROM data GROUP BY 1 ORDER BY 1"
        ),
    }
    for name, query in queries.items():
        rows = fetch_dicts(con, query)
        write_csv(output_dir / name, list(rows[0].keys()), rows)

    columns = [f"precipitation_lag_{index}" for index in range(1, 16)]
    maximum = "greatest(" + ",".join(quote_identifier(column) for column in columns) + ")"
    total = "+".join(f"coalesce({quote_identifier(column)},0)" for column in columns)
    missing = "+".join(f"({quote_identifier(column)} IS NULL)::INTEGER" for column in columns)
    rows = fetch_dicts(
        con,
        "SELECT precipitation_outlier_flag AS flag,count(*)::BIGINT AS rows,"
        f"avg({maximum}) AS mean_15day_max,median({maximum}) AS median_15day_max,"
        f"quantile_cont({maximum},0.9) AS p90_15day_max,quantile_cont({maximum},0.99) AS p99_15day_max,"
        f"min({maximum}) AS minimum_15day_max,max({maximum}) AS maximum_15day_max,"
        f"avg({total}) AS mean_15day_sum,median({total}) AS median_15day_sum,avg({missing}) AS mean_missing_lags "
        "FROM data GROUP BY 1 ORDER BY 1",
    )
    write_csv(output_dir / "flag_value_diagnostics.csv", list(rows[0].keys()), rows)


def missingness_artifacts(
    con: duckdb.DuckDBPyConnection,
    schema_audit_path: Path,
    output_dir: Path,
) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with schema_audit_path.open(newline="", encoding="utf-8") as handle:
        schema_rows = list(csv.DictReader(handle))
    missingness = {row["column"]: float(row["null_percent"]) for row in schema_rows}
    high = [column for column, percent in missingness.items() if percent >= 20.0]
    overall = []
    for column in high:
        percent = missingness[column]
        overall.append(
            {
                "feature": column,
                "missing_percent": percent,
                "decision": "excluded_primary" if percent > 50.0 else "secondary_ablation_only",
                "decision_basis": (
                    "More values are missing than observed; primary results would be dominated by missing-data handling."
                    if percent > 50.0
                    else "Substantial structured missingness; not primary, and timing remains unresolved."
                ),
            }
        )
    write_csv(
        output_dir / "overall.csv",
        ["feature", "missing_percent", "decision", "decision_basis"],
        overall,
    )

    grouping_specs = {
        "by_class.csv": ("is_fire", "target"),
        "by_year.csv": ("year", "year"),
        "by_station.csv": ("station_group", "station_group"),
    }
    for filename, (group_column, output_name) in grouping_specs.items():
        rows: list[dict[str, Any]] = []
        group_q = quote_identifier(group_column)
        for feature in high:
            feature_q = quote_identifier(feature)
            values = con.execute(
                f"SELECT {group_q},count(*)::BIGINT,count(*) FILTER(WHERE {feature_q} IS NULL)::BIGINT,"
                f"round(100.0*count(*) FILTER(WHERE {feature_q} IS NULL)/count(*),6) "
                f"FROM data GROUP BY 1 ORDER BY 1"
            ).fetchall()
            rows.extend(
                {
                    "feature": feature,
                    output_name: group_value,
                    "rows": count,
                    "missing_count": null_count,
                    "missing_percent": null_percent,
                }
                for group_value, count, null_count, null_percent in values
            )
        write_csv(filename and output_dir / filename, ["feature", output_name, "rows", "missing_count", "missing_percent"], rows)
    return missingness


def feature_policy_for(column: str, category: str, missingness: dict[str, float]) -> tuple[str, dict[str, str]]:
    calendar = {"is_holiday", "day_of_week", "day_of_year", "is_weekend", "year", "month", "season"}
    static_allowed = {"latitude", "longitude", "sea_distance"}
    diagnostic = {
        "row_id",
        "acq_date",
        "station_lat",
        "station_lon",
        "ml_split",
        "source_file",
        "missing_required_flag",
        "invalid_coordinate_flag",
        "temperature_outlier_flag",
        "precipitation_outlier_flag",
        "soil_moisture_outlier_flag",
    }
    if column in calendar:
        return "ALLOWED_DYNAMIC", {
            "time_varying": "yes",
            "known_before_prediction": "yes",
            "availability_status": "allowed",
            "timing_evidence": "Deterministically known from target calendar date before the day begins.",
            "recommended_use": "primary benchmark; encode calendar variables without using target outcomes",
            "notes": "Absolute year can represent trend and must be interpreted under future-year testing.",
        }
    if column in static_allowed:
        return "ALLOWED_STATIC", {
            "time_varying": "no",
            "known_before_prediction": "yes",
            "availability_status": "static",
            "timing_evidence": "Static point/geographic attribute present independently of event timing.",
            "recommended_use": "primary benchmark only under spatially blocked evaluation",
            "notes": "Coordinate CRS and sea-distance units remain undocumented.",
        }
    if column in {"is_fire", "invalid_label_flag"}:
        return "EXCLUDED_LEAKAGE", {
            "time_varying": "yes" if column == "is_fire" else "unknown",
            "known_before_prediction": "no",
            "availability_status": "forbidden",
            "timing_evidence": "Target or explicitly target-derived QA metadata.",
            "recommended_use": "never as predictor",
            "notes": "Retained only for target validation/quality reporting.",
        }
    if re.fullmatch(r"(?:lat|lon)_lag_(?:[1-9]|1[0-5])", column):
        return "EXCLUDED_REDUNDANT", {
            "time_varying": "no",
            "known_before_prediction": "yes",
            "availability_status": "redundant",
            "timing_evidence": "Step 1 verified exact equality to station coordinates on all 934,586 rows.",
            "recommended_use": "exclude",
            "notes": "Use station_group for grouping; do not retain 30 duplicate coordinate predictors.",
        }
    if re.fullmatch(r"wind_gust_lag_(?:[1-9]|1[0-5])", column) or re.fullmatch(
        r"wind_gust_last_[123]_year", column
    ):
        return "EXCLUDED_MISSINGNESS", {
            "time_varying": "yes",
            "known_before_prediction": "unknown",
            "availability_status": "forbidden",
            "timing_evidence": "Timing provenance absent; overall missingness exceeds 50%.",
            "recommended_use": "exclude from primary benchmark",
            "notes": f"Observed missingness: {missingness.get(column, float('nan')):.6f}%.",
        }
    if column in diagnostic:
        return "DIAGNOSTIC_ONLY", {
            "time_varying": "yes" if column == "acq_date" else "unknown",
            "known_before_prediction": "yes" if column not in {"temperature_outlier_flag", "precipitation_outlier_flag", "soil_moisture_outlier_flag"} else "unknown",
            "availability_status": "forbidden",
            "timing_evidence": "Grouping, partition, source, or QA metadata—not an approved causal predictor.",
            "recommended_use": "diagnostics/grouping only",
            "notes": "Must not enter predictor matrices.",
        }
    return "UNCERTAIN_TIMING", {
        "time_varying": "yes",
        "known_before_prediction": "unknown",
        "availability_status": "uncertain",
        "timing_evidence": (
            "Lag sequences shift coherently across station-days, but no ETL/source field proves lag_1 is D-1."
            if "lag_" in column
            else "No source timestamp, compositing window, or feature-generation provenance is available."
        ),
        "recommended_use": (
            "secondary ablation only after timing is resolved"
            if "wind_gust_last_" in column and "monthly_mean" in column
            else "exclude from primary benchmark until timing is resolved"
        ),
        "notes": f"Schema category: {category}; missingness {missingness.get(column, 0.0):.6f}%.",
    }


def write_feature_policy(
    columns: Sequence[tuple[str, str]],
    missingness: dict[str, float],
    config_path: Path,
    availability_path: Path,
) -> dict[str, list[str]]:
    groups = {name: [] for name in POLICY_GROUPS}
    availability_rows = []
    decisions: dict[str, dict[str, str]] = {}
    for column, category in columns:
        group, detail = feature_policy_for(column, category, missingness)
        groups[group].append(column)
        decisions[column] = {"policy": group, **detail}
        availability_rows.append(
            {"feature": column, "category": category, **detail, "policy_group": group}
        )
    policy = {
        "policy_version": 1,
        "prediction_cutoff": "Immediately before target calendar day D; timezone unresolved.",
        "primary_benchmark_rule": "Only ALLOWED_DYNAMIC and ALLOWED_STATIC may be predictors.",
        "missingness_rule": {
            "primary_exclusion": "overall_missing_percent > 50",
            "rationale": "When most values are absent, the primary result would measure missing-data handling more than the observed variable.",
            "secondary_ablation": "20 <= overall_missing_percent <= 50, subject to timing resolution",
        },
        "groups": {
            name: {
                "count": len(groups[name]),
                "features": sorted(groups[name]),
            }
            for name in POLICY_GROUPS
        },
        "per_feature": decisions,
    }
    dump_yaml(config_path, policy)
    write_csv(
        availability_path,
        [
            "feature",
            "category",
            "time_varying",
            "known_before_prediction",
            "availability_status",
            "timing_evidence",
            "recommended_use",
            "notes",
            "policy_group",
        ],
        availability_rows,
    )
    return groups


def select_station_subset(
    station_year: dict[str, dict[int, tuple[int, int]]],
    available: set[str],
    years: set[int],
    minimum_class_rows: int,
) -> tuple[tuple[str, ...], int, int, dict[str, Any]]:
    for group_count in range(3, min(8, len(available) + 1)):
        candidates = []
        for combination in itertools.combinations(sorted(available), group_count):
            negatives = sum(station_year[group].get(year, (0, 0))[0] for group in combination for year in years)
            positives = sum(station_year[group].get(year, (0, 0))[1] for group in combination for year in years)
            if negatives < minimum_class_rows or positives < minimum_class_rows:
                continue
            imbalance = abs(positives - negatives) / (positives + negatives)
            candidates.append((imbalance, positives + negatives, combination, negatives, positives))
        if candidates:
            best = min(candidates)
            return best[2], best[3], best[4], {
                "minimum_group_count": 3,
                "selected_group_count": group_count,
                "minimum_rows_per_class": minimum_class_rows,
                "objective_1": "minimum station-group count satisfying class floors",
                "objective_2": "minimum absolute class imbalance among feasible subsets",
                "objective_3": "minimum total rows, then lexical station IDs",
                "imbalance_fraction": best[0],
            }
    raise RuntimeError(f"No feasible station subset for years={sorted(years)}")


def write_manifest(con: duckdb.DuckDBPyConnection, path: Path, split_case: str, reason_case: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    query = (
        "SELECT file_row_number::BIGINT AS source_row_id, "
        + split_case
        + " AS split,is_fire::INTEGER AS target,year::INTEGER AS year,station_group AS station_or_spatial_group,"
        + reason_case
        + " AS exclusion_reason FROM data ORDER BY file_row_number"
    )
    con.execute(
        f"COPY ({query}) TO {quote_literal(path.resolve())} (FORMAT CSV, HEADER TRUE, DELIMITER ',')"
    )


def station_list_sql(groups: Sequence[str]) -> str:
    return "(" + ",".join(quote_literal(group) for group in groups) + ")"


def split_manifests(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    minimum_class_rows: int,
) -> dict[str, Any]:
    rows = con.execute(
        "SELECT station_group,year,count(*) FILTER(WHERE is_fire=0)::BIGINT,"
        "count(*) FILTER(WHERE is_fire=1)::BIGINT FROM data GROUP BY 1,2 ORDER BY 1,2"
    ).fetchall()
    station_year: dict[str, dict[int, tuple[int, int]]] = {}
    for group, year, negatives, positives in rows:
        station_year.setdefault(group, {})[int(year)] = (int(negatives), int(positives))
    all_groups = set(station_year)

    spatial_test, st_n0, st_n1, spatial_test_rule = select_station_subset(
        station_year, all_groups, set(range(2013, 2023)), minimum_class_rows
    )
    spatial_validation, sv_n0, sv_n1, spatial_validation_rule = select_station_subset(
        station_year, all_groups - set(spatial_test), set(range(2013, 2023)), minimum_class_rows
    )
    spatial_train = tuple(sorted(all_groups - set(spatial_test) - set(spatial_validation)))

    primary_test, pt_n0, pt_n1, primary_test_rule = select_station_subset(
        station_year, all_groups, {2022}, minimum_class_rows
    )
    primary_validation, pv_n0, pv_n1, primary_validation_rule = select_station_subset(
        station_year, all_groups - set(primary_test), {2021}, minimum_class_rows
    )
    primary_train = tuple(sorted(all_groups - set(primary_test) - set(primary_validation)))

    temporal_path = output_dir / "temporal_reference.csv"
    write_manifest(
        con,
        temporal_path,
        f"CASE WHEN file_row_number={DUPLICATE_EXCLUDE} THEN 'excluded' ELSE ml_split END",
        f"CASE WHEN file_row_number={DUPLICATE_EXCLUDE} THEN 'duplicate_of_{DUPLICATE_RETAIN}' ELSE '' END",
    )
    spatial_path = output_dir / "spatial_holdout.csv"
    write_manifest(
        con,
        spatial_path,
        f"CASE WHEN file_row_number={DUPLICATE_EXCLUDE} THEN 'excluded' "
        f"WHEN station_group IN {station_list_sql(spatial_test)} THEN 'test' "
        f"WHEN station_group IN {station_list_sql(spatial_validation)} THEN 'validation' ELSE 'train' END",
        f"CASE WHEN file_row_number={DUPLICATE_EXCLUDE} THEN 'duplicate_of_{DUPLICATE_RETAIN}' ELSE '' END",
    )
    primary_path = output_dir / "spatiotemporal_primary.csv"
    write_manifest(
        con,
        primary_path,
        f"CASE WHEN file_row_number={DUPLICATE_EXCLUDE} THEN 'excluded' "
        f"WHEN year<=2020 AND station_group IN {station_list_sql(primary_train)} THEN 'train' "
        f"WHEN year=2021 AND station_group IN {station_list_sql(primary_validation)} THEN 'validation' "
        f"WHEN year=2022 AND station_group IN {station_list_sql(primary_test)} THEN 'test' ELSE 'excluded' END",
        f"CASE WHEN file_row_number={DUPLICATE_EXCLUDE} THEN 'duplicate_of_{DUPLICATE_RETAIN}' "
        f"WHEN year<=2020 AND station_group IN {station_list_sql(primary_train)} THEN '' "
        f"WHEN year=2021 AND station_group IN {station_list_sql(primary_validation)} THEN '' "
        f"WHEN year=2022 AND station_group IN {station_list_sql(primary_test)} THEN '' "
        "ELSE 'off_diagonal_year_station' END",
    )

    assignments = []
    for protocol, train, validation, test in (
        ("spatial_holdout", spatial_train, spatial_validation, spatial_test),
        ("spatiotemporal_primary", primary_train, primary_validation, primary_test),
    ):
        for split, groups in (("train", train), ("validation", validation), ("test", test)):
            assignments.extend(
                {"protocol": protocol, "station_group": group, "assigned_split": split} for group in groups
            )
    write_csv(output_dir / "station_assignments.csv", ["protocol", "station_group", "assigned_split"], assignments)
    design = {
        "selection_rule": {
            "minimum_station_groups_per_evaluation_split": 3,
            "minimum_rows_per_class": minimum_class_rows,
            "no_randomness_used": True,
            "tie_break": "lexical station_group",
        },
        "spatial_holdout": {
            "train_groups": list(spatial_train),
            "validation_groups": list(spatial_validation),
            "test_groups": list(spatial_test),
            "validation_source_counts": {"negative": sv_n0, "positive": sv_n1},
            "test_source_counts": {"negative": st_n0, "positive": st_n1},
            "validation_rule": spatial_validation_rule,
            "test_rule": spatial_test_rule,
        },
        "spatiotemporal_primary": {
            "train_years": [2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020],
            "validation_years": [2021],
            "test_years": [2022],
            "train_groups": list(primary_train),
            "validation_groups": list(primary_validation),
            "test_groups": list(primary_test),
            "validation_source_counts": {"negative": pv_n0, "positive": pv_n1},
            "test_source_counts": {"negative": pt_n0, "positive": pt_n1},
            "validation_rule": primary_validation_rule,
            "test_rule": primary_test_rule,
            "off_diagonal_rows": "excluded, not reassigned",
        },
    }
    dump_yaml(output_dir / "split_design.yaml", design)
    return {
        "design": design,
        "paths": {
            "temporal_reference": temporal_path,
            "spatial_holdout": spatial_path,
            "spatiotemporal_primary": primary_path,
        },
    }


def total_variation(left: dict[str, int], right: dict[str, int]) -> float:
    left_total = sum(left.values())
    right_total = sum(right.values())
    keys = set(left) | set(right)
    return 0.5 * sum(abs(left.get(key, 0) / left_total - right.get(key, 0) / right_total) for key in keys)


def distribution_artifacts(
    con: duckdb.DuckDBPyConnection,
    protocol: str,
    manifest: Path,
    output_dir: Path,
    seed: int,
) -> dict[str, Any]:
    view = "manifest_" + protocol
    joined = "joined_" + protocol
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {view} AS SELECT * FROM read_csv_auto({quote_literal(manifest.resolve())},header=true)"
    )
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {joined} AS SELECT m.source_row_id,m.split,m.exclusion_reason,d.* "
        f"FROM {view} m JOIN data d ON m.source_row_id=d.file_row_number"
    )
    summary = fetch_dicts(
        con,
        f"SELECT split,count(*)::BIGINT AS rows,count(*) FILTER(WHERE is_fire=0)::BIGINT AS negatives,"
        f"count(*) FILTER(WHERE is_fire=1)::BIGINT AS positives,round(100*avg(is_fire),6) AS positive_rate,"
        f"count(DISTINCT station_group)::INTEGER AS stations,min(year) AS first_year,max(year) AS last_year,"
        f"min(latitude) AS min_latitude,max(latitude) AS max_latitude,min(longitude) AS min_longitude,max(longitude) AS max_longitude "
        f"FROM {joined} GROUP BY 1 ORDER BY CASE split WHEN 'train' THEN 1 WHEN 'validation' THEN 2 WHEN 'test' THEN 3 ELSE 4 END",
    )
    write_csv(output_dir / f"{protocol}_summary.csv", list(summary[0].keys()), summary)

    numeric_summary: list[dict[str, Any]] = []
    numeric_shift: list[dict[str, Any]] = []
    exact: dict[tuple[str, str], dict[str, float]] = {}
    for feature in NUMERIC_SHIFT_FEATURES:
        q = quote_identifier(feature)
        for split in ("train", "validation", "test"):
            row = con.execute(
                f"SELECT count(*)::BIGINT,count({q})::BIGINT,avg({q}),stddev_samp({q}),min({q}),"
                f"quantile_cont({q},0.25),median({q}),quantile_cont({q},0.75),max({q}) "
                f"FROM {joined} WHERE split={quote_literal(split)}"
            ).fetchone()
            total, observed = int(row[0]), int(row[1])
            item = {
                "feature": feature,
                "split": split,
                "rows": total,
                "observed": observed,
                "missing_percent": round(100.0 * (total - observed) / total, 6) if total else math.nan,
                "mean": row[2],
                "stddev": row[3],
                "minimum": row[4],
                "q1": row[5],
                "median": row[6],
                "q3": row[7],
                "maximum": row[8],
            }
            numeric_summary.append(item)
            exact[(feature, split)] = item
        train = con.execute(
            f"SELECT {q} FROM {joined} WHERE split='train' AND {q} IS NOT NULL "
            f"ORDER BY hash(source_row_id,{seed}) LIMIT 50000"
        ).fetchnumpy()[feature].astype(float)
        for split in ("validation", "test"):
            compare = con.execute(
                f"SELECT {q} FROM {joined} WHERE split={quote_literal(split)} AND {q} IS NOT NULL "
                f"ORDER BY hash(source_row_id,{seed}) LIMIT 50000"
            ).fetchnumpy()[feature].astype(float)
            train_info, compare_info = exact[(feature, "train")], exact[(feature, split)]
            pooled = math.sqrt((float(train_info["stddev"] or 0) ** 2 + float(compare_info["stddev"] or 0) ** 2) / 2)
            smd = (float(compare_info["mean"]) - float(train_info["mean"])) / pooled if pooled else math.nan
            ks = stats.ks_2samp(train, compare, method="auto")
            numeric_shift.append(
                {
                    "feature": feature,
                    "comparison": f"{split}_vs_train",
                    "standardized_mean_difference": smd,
                    "ks_statistic": ks.statistic,
                    "wasserstein_distance": stats.wasserstein_distance(train, compare),
                    "train_sample_n": len(train),
                    "comparison_sample_n": len(compare),
                    "sampling": f"deterministic hash-order cap 50000, seed {seed}",
                }
            )
    write_csv(output_dir / f"{protocol}_numeric_summary.csv", list(numeric_summary[0].keys()), numeric_summary)
    write_csv(output_dir / f"{protocol}_numeric_shift.csv", list(numeric_shift[0].keys()), numeric_shift)

    categorical_distribution: list[dict[str, Any]] = []
    categorical_shift: list[dict[str, Any]] = []
    for variable, expression in (
        ("target", "is_fire::VARCHAR"),
        ("year", "year::VARCHAR"),
        ("month", "month::VARCHAR"),
        ("station_group", "station_group"),
    ):
        distributions: dict[str, dict[str, int]] = {}
        for split in ("train", "validation", "test"):
            values = {
                str(value): int(count)
                for value, count in con.execute(
                    f"SELECT {expression},count(*)::BIGINT FROM {joined} WHERE split={quote_literal(split)} GROUP BY 1"
                ).fetchall()
            }
            distributions[split] = values
            total = sum(values.values())
            categorical_distribution.extend(
                {
                    "variable": variable,
                    "split": split,
                    "value": value,
                    "count": count,
                    "percent": round(100.0 * count / total, 6),
                }
                for value, count in sorted(values.items())
            )
        for split in ("validation", "test"):
            categorical_shift.append(
                {
                    "variable": variable,
                    "comparison": f"{split}_vs_train",
                    "total_variation_distance": total_variation(distributions["train"], distributions[split]),
                }
            )
    write_csv(
        output_dir / f"{protocol}_categorical_distribution.csv",
        ["variable", "split", "value", "count", "percent"],
        categorical_distribution,
    )
    write_csv(
        output_dir / f"{protocol}_categorical_shift.csv",
        ["variable", "comparison", "total_variation_distance"],
        categorical_shift,
    )
    return {"summary": summary, "numeric_shift": numeric_shift, "categorical_shift": categorical_shift}


def smoke_sample(con: duckdb.DuckDBPyConnection, primary_manifest: Path, output: Path, seed: int) -> None:
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW primary_manifest AS SELECT * FROM read_csv_auto({quote_literal(primary_manifest.resolve())},header=true)"
    )
    rows = fetch_dicts(
        con,
        "WITH candidates AS (SELECT m.source_row_id,d.latitude,d.longitude,CAST(d.acq_date AS DATE) AS target_date,"
        "d.is_fire,d.station_group AS spatial_group,d.year,d.season,"
        f"row_number() OVER(PARTITION BY d.is_fire,d.season ORDER BY hash(m.source_row_id,{seed})) AS rank_in_stratum "
        "FROM primary_manifest m JOIN data d ON m.source_row_id=d.file_row_number WHERE m.split='train') "
        "SELECT source_row_id,latitude,longitude,target_date,is_fire,spatial_group,year,season "
        "FROM candidates WHERE rank_in_stratum<=3 ORDER BY is_fire,season,source_row_id",
    )
    write_csv(
        output,
        ["source_row_id", "latitude", "longitude", "target_date", "is_fire", "spatial_group", "year", "season"],
        rows,
    )


def write_contracts(
    config_dir: Path,
    source: Path,
    source_hash: str,
    feature_groups: dict[str, list[str]],
    split_info: dict[str, Any],
    seed: int,
) -> None:
    research_contract = {
        "contract_version": 1,
        "source_dataset": str(source.name),
        "source_sha256": source_hash,
        "source_row_identifier": {
            "name": "source_row_id",
            "definition": "Zero-based physical row position from DuckDB read_parquet(file_row_number=true).",
            "validation": "Equals source row_id on all 934,586 rows.",
            "stability_scope": "Valid only for this exact immutable source SHA-256 and deterministic physical row order.",
        },
        "target": "is_fire",
        "task_description": (
            "Binary fire-vs-background classification: whether the sampled geographic point-date carries is_fire=1 "
            "rather than an unverified sampled control label. This is not validated wildfire-probability estimation."
        ),
        "spatial_unit": {
            "value": "geographic sampling point associated with one of 29 weather stations",
            "point_footprint": "unresolved",
            "station_role": "weather covariate/grouping unit, not the target location itself",
        },
        "temporal_unit": {
            "value": "calendar date from acq_date",
            "time_of_day": "unresolved",
            "timezone": "unresolved",
        },
        "prediction_cutoff": {
            "provisional": "immediately before the start of target calendar day D",
            "operational_notation": "t_predict = end of D-1; timezone unresolved",
        },
        "target_window": {
            "provisional": "calendar day D, [start(D), start(D+1))",
            "event_semantics": "is_fire label source/detection semantics unresolved",
        },
        "forecast_horizon": {
            "value": "provisional next-day D-1 to D classification",
            "status": "environmental dynamic predictors are not cleared until lag anchoring is documented",
            "same_day_nowcast": "not defensible because event time and unlagged feature timing are absent",
            "multi_day": "not supported by a verified feature/target alignment",
        },
        "primary_split": "artifacts/splits/spatiotemporal_primary.csv",
        "reference_splits": [
            "artifacts/splits/temporal_reference.csv",
            "artifacts/splits/spatial_holdout.csv",
        ],
        "allowed_feature_groups": ["ALLOWED_DYNAMIC", "ALLOWED_STATIC"],
        "excluded_feature_groups": [
            "EXCLUDED_LEAKAGE",
            "EXCLUDED_REDUNDANT",
            "EXCLUDED_MISSINGNESS",
            "UNCERTAIN_TIMING",
            "DIAGNOSTIC_ONLY",
        ],
        "feature_policy": "configs/feature_policy.yaml",
        "feature_counts": {name: len(values) for name, values in feature_groups.items()},
        "negative_control_status": "PLAUSIBLE BUT UNVERIFIED",
        "negative_control_claim": "unverified sampled background controls; no calibrated occurrence-probability claim",
        "duplicate_policy": {
            "group": [DUPLICATE_RETAIN, DUPLICATE_EXCLUDE],
            "retain_source_row_id": DUPLICATE_RETAIN,
            "exclude_source_row_id": DUPLICATE_EXCLUDE,
            "rule": "retain minimum source_row_id; encode exclusion in every manifest without changing source",
        },
        "random_seed": seed,
        "split_design": split_info["design"],
        "unresolved": [
            "negative sampling/provenance and absence definition",
            "positive fire catalogue/detection definition",
            "timezone and within-day event time",
            "lag_1 anchor relative to target date",
            "NDVI and SoilMoisture acquisition/compositing timestamps",
            "coordinate CRS, point footprint, units, and event grouping",
        ],
    }
    dump_yaml(config_dir / "research_contract.yaml", research_contract)

    eo_policy = {
        "policy_version": 1,
        "status": "blocked_pending_timing_and_imagery_provenance",
        "spatial_center_fields": ["latitude", "longitude"],
        "spatial_crs": "unresolved; coordinates appear lon/lat but no CRS is declared",
        "target_date_field": "acq_date",
        "prediction_cutoff_reference": "configs/research_contract.yaml",
        "latest_allowed_imagery": {
            "rule": "Acquisition and processing availability must both be no later than t_predict.",
            "provisional_calendar_bound": "target date D-1 or earlier",
            "exact_timestamp": "unresolved until timezone/cutoff is established",
        },
        "post_event_imagery": {"allowed": False, "rule": "Never backfill with D or later imagery."},
        "pre_event_lookback_window": "unresolved; Step 3 must evaluate availability before selecting a window",
        "product_family": {
            "preferred": "NASA HLS V2 (Harmonized Landsat and Sentinel-2), 30 m",
            "alternative": "Sentinel-2 L2A only under a documented harmonization/normalization policy",
        },
        "required_prithvi_bands_in_order": [
            {"name": "Blue", "sentinel_2": "B02"},
            {"name": "Green", "sentinel_2": "B03"},
            {"name": "Red", "sentinel_2": "B04"},
            {"name": "Narrow NIR", "sentinel_2": "B8A"},
            {"name": "SWIR1", "sentinel_2": "B11"},
            {"name": "SWIR2", "sentinel_2": "B12"},
        ],
        "cloud_quality_requirements": [
            "use product quality/Fmask information",
            "reject cloud, cloud shadow, snow, fill, and invalid pixels",
            "record usable-pixel fraction and acquisition/processing timestamps",
            "apply the same quality rule to both target classes and all splits",
        ],
        "missing_imagery_rules": [
            "do not substitute post-cutoff imagery",
            "mark imagery unavailable with a reason code",
            "do not silently widen the lookback window",
            "analyze missingness by target, year, station, and split before any model",
        ],
        "step3_smoke_sample": "artifacts/prithvi_smoke_sample.csv",
        "prohibited_in_step2": ["imagery download", "scene-scale query", "Prithvi inference", "embedding extraction"],
    }
    dump_yaml(config_dir / "eo_sampling_policy.yaml", eo_policy)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.project_root.expanduser().resolve()
    source = (root / args.source).resolve() if not args.source.is_absolute() else args.source.resolve()
    source_hash = sha256(source)
    if source_hash != EXPECTED_SHA256:
        raise SystemExit(f"SOURCE SHA-256 MISMATCH: expected {EXPECTED_SHA256}, found {source_hash}")

    artifact_dir = root / "artifacts"
    config_dir = root / "configs"
    negative_dir = artifact_dir / "negative_controls"
    quality_dir = artifact_dir / "quality" / "precipitation"
    missing_dir = artifact_dir / "missingness"
    split_dir = artifact_dir / "splits"
    for path in (negative_dir, quality_dir, missing_dir, split_dir, config_dir):
        path.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads={int(args.threads)}")
    con.execute(f"SET memory_limit={quote_literal(args.memory_limit)}")
    con.execute("SET preserve_insertion_order=false")
    con.execute("SET enable_progress_bar=false")
    con.execute(
        f"CREATE VIEW source_data AS SELECT * FROM read_parquet({quote_literal(source)},file_row_number=true)"
    )
    validate_source_rows(con, artifact_dir, source_hash)
    build_station_map(con, artifact_dir)
    lag_consistency(con, artifact_dir / "feature_lag_consistency.csv")
    negative_control_artifacts(con, negative_dir)
    precipitation_artifacts(con, quality_dir)
    missingness = missingness_artifacts(con, artifact_dir / "schema_audit.csv", missing_dir)

    schema = pq.ParquetFile(source).schema_arrow
    with (artifact_dir / "schema_audit.csv").open(newline="", encoding="utf-8") as handle:
        schema_categories = {row["column"]: row["category"] for row in csv.DictReader(handle)}
    columns = [(field.name, schema_categories[field.name]) for field in schema]
    feature_groups = write_feature_policy(
        columns,
        missingness,
        config_dir / "feature_policy.yaml",
        artifact_dir / "feature_availability.csv",
    )
    split_info = split_manifests(con, split_dir, args.minimum_evaluation_class_rows)
    distribution_dir = split_dir / "distribution"
    distribution_dir.mkdir(parents=True, exist_ok=True)
    for protocol, manifest in split_info["paths"].items():
        distribution_artifacts(con, protocol, manifest, distribution_dir, args.seed)
    smoke_sample(con, split_info["paths"]["spatiotemporal_primary"], artifact_dir / "prithvi_smoke_sample.csv", args.seed)
    write_contracts(config_dir, source, source_hash, feature_groups, split_info, args.seed)

    print(f"Source verified: {source_hash}")
    print(f"Rows: {con.execute('SELECT count(*) FROM data').fetchone()[0]:,}; stations: {con.execute('SELECT count(DISTINCT station_group) FROM data').fetchone()[0]}")
    print(f"Step 2 artifacts: {artifact_dir}")
    print(f"Step 2 configs: {config_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
