#!/usr/bin/env python3
"""Memory-conscious, deterministic audit of one or more parquet datasets.

The script never writes to a parquet input. It uses parquet metadata for file
inventory and DuckDB scans for bounded/exact summaries, writing only CSV and
Markdown outputs to explicitly configured output paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Iterable, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit parquet files without loading the full dataset into pandas. "
            "Input files are opened read-only; outputs are CSV/Markdown summaries."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Parquet file(s) and/or directories to search recursively.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for CSV audit artifacts.",
    )
    parser.add_argument(
        "--inventory-report",
        type=Path,
        default=Path("reports/dataset_inventory.md"),
        help="Markdown inventory report path.",
    )
    parser.add_argument("--target", help="Target/label column for class summaries.")
    parser.add_argument("--date-column", help="Acquisition date or timestamp column.")
    parser.add_argument("--year-column", help="Existing year column; derived from date if omitted.")
    parser.add_argument("--month-column", help="Existing month column; derived from date if omitted.")
    parser.add_argument("--latitude-column", help="Latitude column for spatial summaries.")
    parser.add_argument("--longitude-column", help="Longitude column for spatial summaries.")
    parser.add_argument("--region-column", help="Optional named region/province column.")
    parser.add_argument(
        "--source-column",
        default="source_file",
        help="Optional source/shard metadata column.",
    )
    parser.add_argument(
        "--split-column",
        default="ml_split",
        help="Optional pre-existing split metadata column.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=10_000,
        help="Bounded deterministic reservoir sample used only for example values.",
    )
    parser.add_argument("--seed", type=int, default=20260815, help="Reservoir sample seed.")
    parser.add_argument("--threads", type=int, default=4, help="DuckDB worker threads.")
    parser.add_argument(
        "--memory-limit",
        default="4GB",
        help="DuckDB memory limit (for example 2GB or 4096MB).",
    )
    parser.epilog = (
        "Example:\n"
        "  python3 scripts/audit_dataset.py . --target is_fire "
        "--date-column acq_date --year-column year --month-column month "
        "--latitude-column latitude --longitude-column longitude"
    )
    args = parser.parse_args(argv)
    if args.sample_rows < 1:
        parser.error("--sample-rows must be positive")
    if args.threads < 1:
        parser.error("--threads must be positive")
    return args


def require_dependencies() -> tuple[Any, Any]:
    missing: list[str] = []
    try:
        import duckdb  # type: ignore
    except ImportError:
        duckdb = None
        missing.append("duckdb")
    try:
        import pyarrow.parquet as parquet  # type: ignore
    except ImportError:
        parquet = None
        missing.append("pyarrow")
    if missing:
        print(
            "Missing required package(s): " + ", ".join(missing) + ". "
            "Install them in an isolated environment before running the audit.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return duckdb, parquet


def discover_parquet(paths: Iterable[Path]) -> list[Path]:
    discovered: set[Path] = set()
    for raw_path in paths:
        path = raw_path.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")
        if path.is_file():
            if path.suffix.lower() != ".parquet":
                raise ValueError(f"Input file is not parquet: {path}")
            discovered.add(path)
        else:
            discovered.update(p.resolve() for p in path.rglob("*.parquet") if p.is_file())
    if not discovered:
        raise FileNotFoundError("No .parquet files were found under the supplied path(s)")
    return sorted(discovered, key=lambda p: str(p))


def quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def parquet_scan_expression(paths: Sequence[Path]) -> str:
    values = ", ".join(quote_literal(str(path)) for path in paths)
    return f"read_parquet([{values}], union_by_name=true)"


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def scalar_text(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return format(value, ".8g")
    text = str(value).replace("\n", "\\n")
    return text if len(text) <= 80 else text[:77] + "..."


def unique_examples(values: Iterable[Any], limit: int = 3) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = scalar_text(value)
        if text in seen:
            continue
        seen.add(text)
        result.append(text)
        if len(result) == limit:
            break
    return result


def classify_column(column: str) -> str:
    name = column.lower()
    if name in {"is_fire", "fire", "wildfire", "target", "label"} or name.startswith("fire_class"):
        return "target / label"
    if any(token in name for token in ("confidence", "brightness", "radiative", "frp", "satellite", "instrument")):
        return "fire-observation metadata"
    if name in {"row_id", "id", "ml_split", "source_file"} or name.endswith("_id"):
        return "identifier / partition metadata"
    if name.endswith("_flag"):
        return "data-quality metadata"
    if (
        name in {"acq_date", "date", "timestamp", "year", "month", "day", "season"}
        or "date" in name
        or "time" in name
        or "day_of_" in name
        or name in {"is_holiday", "is_weekend"}
    ):
        return "temporal"
    if (
        name in {"latitude", "longitude", "geometry", "region", "province", "elevation", "sea_distance"}
        or "latitude" in name
        or "longitude" in name
        or name.startswith(("lat_", "lon_", "station_lat", "station_lon", "grid", "tile"))
    ):
        return "spatial"
    if any(
        token in name
        for token in (
            "ndvi",
            "ndwi",
            "sentinel",
            "hls",
            "raster",
            "product",
            "scene",
            "embedding",
            "b02",
            "b03",
            "b04",
            "b8a",
            "b11",
            "b12",
            "blue",
            "green",
            "narrow_nir",
            "swir",
        )
    ):
        return "earth observation / vegetation"
    if any(
        token in name
        for token in (
            "temperature",
            "precipitation",
            "humidity",
            "wind",
            "dew_point",
            "soilmoisture",
            "soil_moisture",
            "solar",
            "fog",
            "thunder",
        )
    ):
        return "meteorological"
    return "other"


def leakage_assessment(column: str, category: str) -> tuple[str, str]:
    name = column.lower()
    if category == "target / label":
        return "yes", "Outcome itself; never include as a predictor."
    if name == "row_id" or name == "id" or name.endswith("_id"):
        return "yes", "Identifier can memorize rows/events; exclude unless proven to encode a deployable quantity."
    if name == "ml_split":
        return "yes", "Preassigned partition membership is unavailable as a causal feature; exclude from predictors."
    if name == "source_file":
        return "yes", "Shard/export identity can encode construction artifacts; exclude from predictors."
    if "invalid_label" in name:
        return "yes", "Explicitly derived from label validity; exclude. Verify the label-QA construction record."
    if category == "fire-observation metadata":
        return "yes", "Likely measured after fire detection; exclude unless a documented forecast timestamp proves availability."
    if name.endswith("_flag"):
        return "review", "QA/outlier flag may use full-dataset thresholds or label knowledge; exclude until its recipe is replayed using training-only data."
    if name in {"ndvi", "ndwi"} or category == "earth observation / vegetation":
        return "review", "Observation timing could be contemporaneous/post-fire; require source timestamp, compositing window, and cloud-mask provenance."
    if name in {"soilmoisture", "soil_moisture"}:
        return "review", "Unlagged observation may be contemporaneous with the target date; require source timestamp and forecast-cutoff provenance."
    if name.startswith(("lat_lag_", "lon_lag_")):
        return "review", "Lagged coordinates may be redundant station/location proxies; verify grouping/order and remove duplicates before modeling."
    if "lag_" in name or "last_" in name:
        return "review", "Name implies backward-looking data, but availability depends on sorting, grouping, and forecast cutoff; verify feature-generation code."
    return "no", "No direct target-time leakage is evident from name/type; provenance and prediction-time availability still require confirmation."


def inventory_files(parquet: Any, files: Sequence[Path]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    inventory: list[dict[str, Any]] = []
    schema_rows: list[dict[str, str]] = []
    for path in files:
        parquet_file = parquet.ParquetFile(path)
        fields = list(parquet_file.schema_arrow)
        signature = [{"column": field.name, "dtype": str(field.type)} for field in fields]
        inventory.append(
            {
                "path": str(path),
                "file_size_bytes": path.stat().st_size,
                "row_count": parquet_file.metadata.num_rows,
                "column_count": parquet_file.metadata.num_columns,
                "row_group_count": parquet_file.metadata.num_row_groups,
                "column_names": json.dumps([field.name for field in fields], ensure_ascii=False),
                "dtypes": json.dumps({field.name: str(field.type) for field in fields}, ensure_ascii=False, sort_keys=True),
                "created_by": parquet_file.metadata.created_by or "",
                "format_version": parquet_file.metadata.format_version or "",
                "schema_signature": json.dumps(signature, ensure_ascii=False, separators=(",", ":")),
            }
        )
        schema_rows.extend(
            {"path": str(path), "column": field.name, "dtype": str(field.type)} for field in fields
        )
    return inventory, schema_rows


def write_inventory_report(
    path: Path,
    inventory: Sequence[dict[str, Any]],
    schema_rows: Sequence[dict[str, str]],
) -> None:
    signatures = {row["schema_signature"] for row in inventory}
    total_rows = sum(int(row["row_count"]) for row in inventory)
    lines = [
        "# Dataset inventory",
        "",
        "All values below come from parquet metadata; source files were opened read-only.",
        "",
        "## File summary",
        "",
        "| Path | Bytes | Rows | Columns | Row groups | Writer | Parquet version |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for row in inventory:
        lines.append(
            f"| `{row['path']}` | {row['file_size_bytes']:,} | {row['row_count']:,} | "
            f"{row['column_count']:,} | {row['row_group_count']:,} | {row['created_by']} | "
            f"{row['format_version']} |"
        )
    lines.extend(
        [
            "",
            "## Logical-dataset assessment",
            "",
            f"Physical parquet files discovered: **{len(inventory):,}**. Metadata row total: **{total_rows:,}**.",
            "",
            (
                "All physical files have an identical ordered schema and can be queried as one logical dataset."
                if len(signatures) == 1 and len(inventory) > 1
                else "Only one physical parquet file is present, so cross-file schema/shard equivalence is not applicable."
                if len(inventory) == 1
                else "Schemas differ; use union-by-name only after investigating product/partition semantics."
            ),
            "",
            "## Columns and dtypes",
            "",
            "| File | Column | Arrow dtype |",
            "|---|---|---|",
        ]
    )
    for row in schema_rows:
        lines.append(f"| `{row['path']}` | `{row['column']}` | `{row['dtype']}` |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def column_stats(
    con: Any,
    columns: Sequence[str],
    dtypes: dict[str, str],
    row_count: int,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    expressions: list[str] = []
    for index, column in enumerate(columns):
        quoted = quote_identifier(column)
        expressions.append(
            f"count(*) FILTER (WHERE {quoted} IS NULL)::BIGINT AS null_{index}"
        )
        expressions.append(f"approx_count_distinct({quoted})::BIGINT AS unique_{index}")
    aggregate = con.execute("SELECT " + ", ".join(expressions) + " FROM audit_data").fetchone()
    null_counts = {column: int(aggregate[2 * i]) for i, column in enumerate(columns)}
    estimates = {column: int(aggregate[2 * i + 1]) for i, column in enumerate(columns)}

    important = {
        value
        for value in (
            args.target,
            args.date_column,
            args.year_column,
            args.month_column,
            args.latitude_column,
            args.longitude_column,
            args.region_column,
            args.source_column,
            args.split_column,
            "row_id",
            "season",
            "day_of_week",
            "day_of_year",
            "is_holiday",
            "is_weekend",
        )
        if value in columns
    }
    exact_columns = [
        column
        for column in columns
        if estimates[column] <= 1_000 or column in important or dtypes[column] == "bool"
    ]
    exact_values: dict[str, int] = {}
    if exact_columns:
        exact_query = ", ".join(
            f"count(DISTINCT {quote_identifier(column)})::BIGINT" for column in exact_columns
        )
        exact_row = con.execute("SELECT " + exact_query + " FROM audit_data").fetchone()
        exact_values = {column: int(exact_row[i]) for i, column in enumerate(exact_columns)}

    sample_query = (
        "SELECT * FROM audit_data USING SAMPLE reservoir("
        f"{args.sample_rows} ROWS) REPEATABLE({args.seed})"
    )
    sample = con.execute(sample_query).to_arrow_table()
    examples = {
        column: unique_examples(sample.column(column).to_pylist()) for column in columns
    }

    rows: list[dict[str, Any]] = []
    for column in columns:
        category = classify_column(column)
        leakage, leakage_note = leakage_assessment(column, category)
        exact = column in exact_values
        unique = exact_values[column] if exact else estimates[column]
        cardinality_note = (
            "Exact distinct count."
            if exact
            else "Approximate distinct count from DuckDB approx_count_distinct over all rows."
        )
        rows.append(
            {
                "column": column,
                "dtype": dtypes[column],
                "category": category,
                "null_count": null_counts[column],
                "null_percent": round(100.0 * null_counts[column] / row_count, 6) if row_count else 0.0,
                "n_unique": unique,
                "example_values": json.dumps(examples[column], ensure_ascii=False),
                "possible_leakage": leakage,
                "notes": cardinality_note + " " + leakage_note,
            }
        )
    return rows


def query_rows(con: Any, sql: str, fieldnames: Sequence[str]) -> list[dict[str, Any]]:
    return [dict(zip(fieldnames, values)) for values in con.execute(sql).fetchall()]


def add_percent(rows: list[dict[str, Any]], count_field: str, percent_field: str) -> None:
    total = sum(int(row[count_field]) for row in rows)
    for row in rows:
        row[percent_field] = round(100.0 * int(row[count_field]) / total, 6) if total else 0.0


def configured_column(name: str | None, columns: Sequence[str], option: str) -> str | None:
    if not name:
        return None
    if name not in columns:
        raise ValueError(f"{option} column {name!r} is not present in the logical schema")
    return name


def write_distribution_artifacts(
    con: Any,
    output_dir: Path,
    columns: Sequence[str],
    args: argparse.Namespace,
) -> None:
    target = configured_column(args.target, columns, "target")
    date_column = configured_column(args.date_column, columns, "date")
    year_column = configured_column(args.year_column, columns, "year")
    month_column = configured_column(args.month_column, columns, "month")
    region_column = configured_column(args.region_column, columns, "region")
    source_column = args.source_column if args.source_column in columns else None
    split_column = args.split_column if args.split_column in columns else None

    year_expr = quote_identifier(year_column) if year_column else (
        f"year({quote_identifier(date_column)})" if date_column else None
    )
    month_expr = quote_identifier(month_column) if month_column else (
        f"month({quote_identifier(date_column)})" if date_column else None
    )

    if year_expr:
        rows = query_rows(
            con,
            f"SELECT {year_expr} AS year, count(*)::BIGINT AS record_count "
            "FROM audit_data GROUP BY 1 ORDER BY 1",
            ["year", "record_count"],
        )
        add_percent(rows, "record_count", "percent")
        write_csv(output_dir / "records_by_year.csv", ["year", "record_count", "percent"], rows)

    if year_expr and month_expr:
        rows = query_rows(
            con,
            f"SELECT {year_expr} AS year, {month_expr} AS month, count(*)::BIGINT AS record_count "
            "FROM audit_data GROUP BY 1,2 ORDER BY 1,2",
            ["year", "month", "record_count"],
        )
        write_csv(output_dir / "records_by_month.csv", ["year", "month", "record_count"], rows)

    if date_column:
        date_q = quote_identifier(date_column)
        gap_rows = query_rows(
            con,
            "WITH dates AS (SELECT DISTINCT CAST(" + date_q + " AS DATE) AS observation_date FROM audit_data), "
            "ordered AS (SELECT observation_date, lag(observation_date) OVER (ORDER BY observation_date) AS previous_date FROM dates) "
            "SELECT previous_date, observation_date AS next_date, "
            "(observation_date - previous_date - 1)::BIGINT AS missing_days "
            "FROM ordered WHERE observation_date - previous_date > 1 ORDER BY previous_date",
            ["previous_date", "next_date", "missing_days"],
        )
        write_csv(output_dir / "temporal_gaps.csv", ["previous_date", "next_date", "missing_days"], gap_rows)

    if target:
        target_q = quote_identifier(target)
        rows = query_rows(
            con,
            f"SELECT {target_q} AS target_value, count(*)::BIGINT AS count "
            "FROM audit_data GROUP BY 1 ORDER BY 1",
            ["target_value", "count"],
        )
        add_percent(rows, "count", "percent")
        write_csv(output_dir / "target_distribution.csv", ["target_value", "count", "percent"], rows)

        if year_expr:
            rows = query_rows(
                con,
                f"SELECT {year_expr} AS year, {target_q} AS target_value, count(*)::BIGINT AS count, "
                "round(100.0 * count(*) / sum(count(*)) OVER (PARTITION BY " + year_expr + "), 6) AS within_year_percent "
                "FROM audit_data GROUP BY 1,2 ORDER BY 1,2",
                ["year", "target_value", "count", "within_year_percent"],
            )
            write_csv(
                output_dir / "target_by_year.csv",
                ["year", "target_value", "count", "within_year_percent"],
                rows,
            )

        if region_column:
            region_q = quote_identifier(region_column)
            rows = query_rows(
                con,
                f"SELECT {region_q} AS region, {target_q} AS target_value, count(*)::BIGINT AS count, "
                "round(100.0 * count(*) / sum(count(*)) OVER (PARTITION BY " + region_q + "), 6) AS within_region_percent "
                "FROM audit_data GROUP BY 1,2 ORDER BY 1,2",
                ["region", "target_value", "count", "within_region_percent"],
            )
            write_csv(
                output_dir / "target_by_region.csv",
                ["region", "target_value", "count", "within_region_percent"],
                rows,
            )

        for column, filename, label in (
            (source_column, "target_by_source.csv", "source"),
            (split_column, "target_by_split.csv", "split"),
        ):
            if not column:
                continue
            column_q = quote_identifier(column)
            rows = query_rows(
                con,
                f"SELECT {column_q} AS {label}, {target_q} AS target_value, count(*)::BIGINT AS count, "
                "round(100.0 * count(*) / sum(count(*)) OVER (PARTITION BY " + column_q + "), 6) AS within_group_percent "
                "FROM audit_data GROUP BY 1,2 ORDER BY 1,2",
                [label, "target_value", "count", "within_group_percent"],
            )
            write_csv(
                output_dir / filename,
                [label, "target_value", "count", "within_group_percent"],
                rows,
            )


def write_spatial_artifacts(
    con: Any,
    output_dir: Path,
    columns: Sequence[str],
    args: argparse.Namespace,
) -> None:
    latitude = configured_column(args.latitude_column, columns, "latitude")
    longitude = configured_column(args.longitude_column, columns, "longitude")
    target = configured_column(args.target, columns, "target")
    date_column = configured_column(args.date_column, columns, "date")
    if not latitude or not longitude:
        return

    lat_q, lon_q = quote_identifier(latitude), quote_identifier(longitude)
    fields = [
        "min_latitude",
        "max_latitude",
        "min_longitude",
        "max_longitude",
        "unique_locations",
        "repeated_locations",
        "maximum_observations_per_location",
        "total_rows",
    ]
    values = con.execute(
        "WITH locations AS (SELECT " + lat_q + " AS latitude, " + lon_q + " AS longitude, count(*) AS n "
        "FROM audit_data GROUP BY 1,2) "
        "SELECT min(latitude), max(latitude), min(longitude), max(longitude), count(*)::BIGINT, "
        "count(*) FILTER (WHERE n > 1)::BIGINT, max(n)::BIGINT, sum(n)::BIGINT FROM locations"
    ).fetchone()
    rows = [{"metric": field, "value": value} for field, value in zip(fields, values)]

    if date_column:
        date_q = quote_identifier(date_column)
        duplicate_values = con.execute(
            "WITH groups AS (SELECT " + date_q + ", " + lat_q + ", " + lon_q + ", count(*) AS n "
            "FROM audit_data GROUP BY 1,2,3 HAVING count(*) > 1) "
            "SELECT count(*)::BIGINT, coalesce(sum(n-1),0)::BIGINT, coalesce(max(n),1)::BIGINT FROM groups"
        ).fetchone()
        rows.extend(
            {"metric": key, "value": value}
            for key, value in zip(
                ("duplicate_date_location_groups", "extra_rows_in_duplicate_date_locations", "largest_date_location_group"),
                duplicate_values,
            )
        )
    write_csv(output_dir / "spatial_summary.csv", ["metric", "value"], rows)

    if not target:
        return
    target_q = quote_identifier(target)
    target_rows = query_rows(
        con,
        f"SELECT {target_q} AS target_value, count(*)::BIGINT AS record_count, "
        f"count(DISTINCT ({lat_q}, {lon_q}))::BIGINT AS unique_locations"
        + (f", count(DISTINCT CAST({quote_identifier(date_column)} AS DATE))::BIGINT AS unique_dates " if date_column else " ")
        + "FROM audit_data GROUP BY 1 ORDER BY 1",
        ["target_value", "record_count", "unique_locations"] + (["unique_dates"] if date_column else []),
    )
    diagnostics: list[dict[str, Any]] = []
    for row in target_rows:
        for metric in ("record_count", "unique_locations", "unique_dates"):
            if metric in row:
                diagnostics.append(
                    {"metric": f"target_{row['target_value']}_{metric}", "value": row[metric], "notes": "Exact count."}
                )
    values = con.execute(
        "SELECT count(*)::BIGINT FROM (SELECT " + lat_q + ", " + lon_q + " FROM audit_data "
        f"GROUP BY 1,2 HAVING min({target_q}) <> max({target_q}))"
    ).fetchone()
    diagnostics.append(
        {"metric": "locations_shared_across_target_classes", "value": values[0], "notes": "Exact coordinate-pair overlap."}
    )

    if date_column:
        date_q = quote_identifier(date_column)
        date_metrics = con.execute(
            "WITH per_date AS (SELECT CAST(" + date_q + " AS DATE) AS d, "
            f"count(*) FILTER (WHERE {target_q}=0) AS n0, count(*) FILTER (WHERE {target_q}=1) AS n1 "
            "FROM audit_data GROUP BY 1) SELECT count(*)::BIGINT, count(*) FILTER (WHERE n0=n1)::BIGINT, "
            "sum(abs(n0-n1))::BIGINT, max(abs(n0-n1))::BIGINT, corr(n0,n1) FROM per_date"
        ).fetchone()
        for metric, value, note in zip(
            (
                "observed_dates",
                "dates_with_equal_class_counts",
                "sum_absolute_per_date_class_count_difference",
                "maximum_per_date_class_count_difference",
                "per_date_class_count_correlation",
            ),
            date_metrics,
            (
                "Exact.",
                "Low values argue against strict date-matched negative sampling.",
                "Exact aggregate mismatch.",
                "Exact largest date-level mismatch.",
                "Pearson correlation between daily negative and positive counts.",
            ),
        ):
            diagnostics.append({"metric": metric, "value": value, "notes": note})
    write_csv(output_dir / "negative_sample_diagnostics.csv", ["metric", "value", "notes"], diagnostics)


def write_quality_and_eo_artifacts(
    con: Any,
    output_dir: Path,
    columns: Sequence[str],
) -> None:
    flag_columns = [column for column in columns if column.lower().endswith("_flag")]
    quality_rows: list[dict[str, Any]] = []
    for column in flag_columns:
        q = quote_identifier(column)
        values = con.execute(
            f"SELECT count(*) FILTER (WHERE {q}=true)::BIGINT, "
            f"count(*) FILTER (WHERE {q}=false)::BIGINT, "
            f"count(*) FILTER (WHERE {q} IS NULL)::BIGINT FROM audit_data"
        ).fetchone()
        quality_rows.append(
            {"column": column, "true_count": values[0], "false_count": values[1], "null_count": values[2]}
        )
    if quality_rows:
        write_csv(
            output_dir / "data_quality_flags.csv",
            ["column", "true_count", "false_count", "null_count"],
            quality_rows,
        )

    aliases = {
        "blue": {"blue", "b02"},
        "green": {"green", "b03"},
        "red": {"red", "b04"},
        "narrow_nir": {"narrow_nir", "nir_narrow", "b8a"},
        "swir1": {"swir1", "swir_1", "b11"},
        "swir2": {"swir2", "swir_2", "b12"},
    }
    lower_map = {column.lower(): column for column in columns}
    eo_rows: list[dict[str, Any]] = []
    for band, names in aliases.items():
        matches = sorted(lower_map[name] for name in names if name in lower_map)
        eo_rows.append(
            {
                "required_prithvi_band": band,
                "matching_columns": json.dumps(matches),
                "available": bool(matches),
                "directly_usable": False,
                "notes": "A scalar column would still not constitute a spatial raster patch." if matches else "No matching column.",
            }
        )
    write_csv(
        output_dir / "prithvi_band_availability.csv",
        ["required_prithvi_band", "matching_columns", "available", "directly_usable", "notes"],
        eo_rows,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    duckdb, parquet = require_dependencies()
    files = discover_parquet(args.paths)

    inventory, per_file_schema = inventory_files(parquet, files)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "dataset_inventory.csv",
        [
            "path",
            "file_size_bytes",
            "row_count",
            "column_count",
            "row_group_count",
            "column_names",
            "dtypes",
            "created_by",
            "format_version",
        ],
        inventory,
    )
    write_inventory_report(args.inventory_report, inventory, per_file_schema)

    ordered_columns: list[str] = []
    dtypes_by_column: dict[str, set[str]] = {}
    for row in per_file_schema:
        column = row["column"]
        if column not in dtypes_by_column:
            ordered_columns.append(column)
            dtypes_by_column[column] = set()
        dtypes_by_column[column].add(row["dtype"])
    dtype_labels = {column: " | ".join(sorted(values)) for column, values in dtypes_by_column.items()}

    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads={int(args.threads)}")
    con.execute(f"SET memory_limit={quote_literal(args.memory_limit)}")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"CREATE VIEW audit_data AS SELECT * FROM {parquet_scan_expression(files)}")
    row_count = int(con.execute("SELECT count(*) FROM audit_data").fetchone()[0])

    schema_audit = column_stats(con, ordered_columns, dtype_labels, row_count, args)
    write_csv(
        args.output_dir / "schema_audit.csv",
        [
            "column",
            "dtype",
            "category",
            "null_count",
            "null_percent",
            "n_unique",
            "example_values",
            "possible_leakage",
            "notes",
        ],
        schema_audit,
    )
    write_distribution_artifacts(con, args.output_dir, ordered_columns, args)
    write_spatial_artifacts(con, args.output_dir, ordered_columns, args)
    write_quality_and_eo_artifacts(con, args.output_dir, ordered_columns)

    print(f"Audited {len(files)} parquet file(s), {row_count:,} logical rows, {len(ordered_columns)} columns.")
    print(f"Inventory report: {args.inventory_report.resolve()}")
    print(f"CSV artifacts: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
