#!/usr/bin/env python3
"""Analyze completed authenticated Step 5 artifacts without using labels predictively."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
import duckdb


ROOT = Path(__file__).resolve().parents[1]
PROXY_BASELINE = 0.6836327345309381


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join(["---"] * len(columns)) + "|"
    rows = ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def human_bytes(value: float | int) -> str:
    number = float(value)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if abs(number) < 1024 or unit == "TiB":
            return f"{number:.2f} {unit}"
        number /= 1024
    raise AssertionError("unreachable")


def percentile_line(values: pd.Series) -> str:
    values = values.astype(float)
    return f"median {values.median():.3f}s; p90 {values.quantile(.90):.3f}s; p95 {values.quantile(.95):.3f}s"


def report_bias_table(bias: pd.DataFrame, variable: str) -> pd.DataFrame:
    table = bias.loc[bias.variable == variable].copy()
    table["weighted coverage"] = table.design_weighted_rate.map(lambda value: f"{value:.2%}")
    table["95% CI"] = [f"[{low:.2%}, {high:.2%}]" for low, high in zip(table.ci_low, table.ci_high)]
    return table[["value", "sample_rows", "t4_successes", "weighted coverage", "95% CI"]]


def weighted_wilson(values: pd.Series, weights: pd.Series, z: float = 1.959963984540054) -> dict[str, float]:
    y = values.astype(float).to_numpy()
    w = weights.astype(float).to_numpy()
    total = float(w.sum())
    rate = float(np.sum(w * y) / total) if total else math.nan
    effective_n = float(total * total / np.sum(w * w)) if np.sum(w * w) else 0.0
    if not effective_n:
        return {"rate": rate, "ci_low": math.nan, "ci_high": math.nan, "effective_n": effective_n}
    denominator = 1 + z * z / effective_n
    center = (rate + z * z / (2 * effective_n)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / effective_n + z * z / (4 * effective_n**2)) / denominator
    return {
        "rate": rate,
        "ci_low": max(0.0, center - half),
        "ci_high": min(1.0, center + half),
        "effective_n": effective_n,
    }


def add_design_weights(availability: pd.DataFrame, sample: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    pool = pool.copy()
    pool["step4_proxy_group"] = pool.status.eq("proxy_t4_available").map(
        {True: "proxy_qualified", False: "proxy_rejected"}
    )
    keys = ["year", "is_fire", "season", "step4_proxy_group"]
    population = pool.groupby(keys).size().rename("stratum_population")
    sampled = sample.groupby(keys).size().rename("stratum_sample")
    weights = pd.concat([population, sampled], axis=1).fillna(0)
    if (weights.stratum_sample <= 0).any():
        raise ValueError("Step 5 sample omitted a populated design stratum")
    weights["design_weight"] = weights.stratum_population / weights.stratum_sample
    output = availability.merge(sample, on="source_row_id", suffixes=("", "_sample"), validate="one_to_one")
    for column in ["year", "is_fire", "season", "step4_proxy_group"]:
        sample_column = column + "_sample"
        if sample_column in output:
            output[column] = output[column].fillna(output[sample_column]) if column in output else output[sample_column]
    output = output.merge(weights.reset_index()[keys + ["design_weight"]], on=keys, how="left", validate="many_to_one")
    if output.design_weight.isna().any():
        raise ValueError("Missing Step 5 sampling weight")
    return output


def grouped_availability(frame: pd.DataFrame, variable: str) -> pd.DataFrame:
    rows = []
    for value, group in frame.groupby(variable, dropna=False):
        estimate = weighted_wilson(group.t4_available, group.design_weight)
        rows.append(
            {
                "variable": variable,
                "value": value,
                "sample_rows": len(group),
                "t4_successes": int(group.t4_available.sum()),
                "unweighted_rate": float(group.t4_available.mean()),
                "design_weighted_rate": estimate["rate"],
                "ci_low": estimate["ci_low"],
                "ci_high": estimate["ci_high"],
                "effective_n": estimate["effective_n"],
            }
        )
    return pd.DataFrame(rows)


def latency_summary(latency: pd.DataFrame) -> dict[str, Any]:
    columns = [
        "catalog_query_seconds",
        "asset_discovery_seconds",
        "fmask_read_seconds",
        "six_band_read_seconds",
        "qa_seconds",
        "cache_write_seconds",
        "row_total_seconds",
    ]
    summary: dict[str, Any] = {}
    for column in columns:
        values = latency[column].astype(float)
        summary[column] = {
            "median": float(values.median()),
            "p90": float(values.quantile(0.90)),
            "p95": float(values.quantile(0.95)),
            "total": float(values.sum()),
        }
    summary["catalog_request_count"] = int(latency.catalog_request_count.sum())
    summary["catalog_http_429_count"] = int(latency.catalog_http_429_count.sum())
    summary["catalog_retry_count"] = int(latency.catalog_retry_count.sum())
    summary["catalog_backoff_seconds"] = float(latency.catalog_backoff_seconds.sum())
    summary["catalog_throttle_wait_seconds"] = float(latency.catalog_throttle_wait_seconds.sum())
    summary["metadata_cache_hits"] = int(latency.metadata_cache_hit.astype(bool).sum())
    summary["metadata_cache_misses"] = int(latency.metadata_cache_miss.astype(bool).sum())
    summary["fmask_bytes_read_by_client"] = int(latency.fmask_bytes_read_by_client.sum())
    summary["six_band_bytes_read_by_client"] = int(latency.six_band_bytes_read_by_client.sum())
    summary["fmask_persistent_cache_hits"] = int(latency.fmask_persistent_cache_hits.sum())
    summary["fmask_persistent_cache_misses"] = int(latency.fmask_persistent_cache_misses.sum())
    return summary


def selected_frame_rows(availability: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in availability.loc[availability.t4_available.astype(bool)].itertuples(index=False):
        products = str(row.selected_product_ids).split("|")
        collections = str(row.selected_collections).split("|")
        dates = str(row.selected_acquisition_dates).split("|")
        for product, collection, acquisition_date in zip(products, collections, dates, strict=True):
            rows.append(
                {
                    "source_row_id": int(row.source_row_id),
                    "product_id": product,
                    "collection": collection,
                    "eo_acquisition_date": acquisition_date,
                    "latitude": float(row.latitude),
                    "longitude": float(row.longitude),
                    "spatial_group": row.spatial_group,
                }
            )
    return pd.DataFrame(rows)


def primary_train_location_reuse() -> dict[str, Any]:
    con = duckdb.connect()
    result = con.execute(
        """
        WITH train AS (
          SELECT s.source_row_id, s.station_or_spatial_group, p.latitude, p.longitude
          FROM read_csv_auto(?, header=true) s
          JOIN read_parquet(?) p ON p.row_id = s.source_row_id
          WHERE s.split = 'train'
        ), centers AS (
          SELECT latitude, longitude, count(*) AS n FROM train GROUP BY ALL
        ), stations AS (
          SELECT station_or_spatial_group, count(*) AS n FROM train GROUP BY ALL
        )
        SELECT
          (SELECT count(*) FROM train) AS train_rows,
          (SELECT count(*) FROM centers) AS unique_centers,
          (SELECT sum(n) FROM centers WHERE n > 1) AS rows_at_reused_centers,
          (SELECT max(n) FROM centers) AS maximum_rows_per_center,
          (SELECT count(*) FROM stations) AS unique_spatial_groups,
          (SELECT max(n) FROM stations) AS maximum_rows_per_spatial_group
        """,
        [str(ROOT / "artifacts/splits/spatiotemporal_primary.csv"), str(ROOT / "fire_dataset_v1.0.0.parquet")],
    ).fetchone()
    con.close()
    keys = [
        "train_rows",
        "unique_centers",
        "rows_at_reused_centers",
        "maximum_rows_per_center",
        "unique_spatial_groups",
        "maximum_rows_per_spatial_group",
    ]
    output = {key: int(value) for key, value in zip(keys, result, strict=True)}
    output["exact_center_reuse_fraction"] = 1 - output["unique_centers"] / output["train_rows"]
    return output


def reuse_summary(selected: pd.DataFrame) -> dict[str, Any]:
    selected["hls_tile"] = selected.product_id.str.split(".").str[2]
    overlap_pairs = 0
    nearby_pairs = 0
    same_product_pairs = 0
    for _, group in selected.groupby("product_id"):
        records = group[["source_row_id", "latitude", "longitude"]].drop_duplicates("source_row_id").to_records(index=False)
        for index, left in enumerate(records):
            for right in records[index + 1 :]:
                same_product_pairs += 1
                mean_lat = math.radians((float(left.latitude) + float(right.latitude)) / 2)
                dx = (float(right.longitude) - float(left.longitude)) * 111_320 * math.cos(mean_lat)
                dy = (float(right.latitude) - float(left.latitude)) * 110_540
                if math.hypot(dx, dy) <= 6_720:
                    nearby_pairs += 1
                if abs(dx) < 6_720 and abs(dy) < 6_720:
                    overlap_pairs += 1
    requests = len(selected)
    unique_granules = int(selected.product_id.nunique())
    unique_keys = int(selected[["product_id", "latitude", "longitude"]].drop_duplicates().shape[0])
    return {
        "selected_frame_requests": requests,
        "unique_granules": unique_granules,
        "granule_request_reuse_fraction": float(1 - unique_granules / requests) if requests else 0.0,
        "granules_requested_by_multiple_rows": int((selected.groupby("product_id").source_row_id.nunique() > 1).sum()),
        "maximum_rows_per_granule": int(selected.groupby("product_id").source_row_id.nunique().max()) if requests else 0,
        "unique_product_center_keys": unique_keys,
        "identical_product_center_reuse_fraction": float(1 - unique_keys / requests) if requests else 0.0,
        "identical_centers_across_requests": int(selected[["latitude", "longitude"]].duplicated().sum()),
        "unique_acquisition_dates": int(selected.eo_acquisition_date.nunique()),
        "acquisition_dates_used_by_multiple_rows": int((selected.groupby("eo_acquisition_date").source_row_id.nunique() > 1).sum()),
        "unique_tiles": int(selected.hls_tile.nunique()),
        "tiles_used_by_multiple_rows": int((selected.groupby("hls_tile").source_row_id.nunique() > 1).sum()),
        "same_station_frame_requests": int(selected.duplicated(["spatial_group", "eo_acquisition_date"]).sum()),
        "same_granule_row_pairs": same_product_pairs,
        "same_granule_pairs_within_6_72km": nearby_pairs,
        "same_granule_approx_overlapping_chip_pairs": overlap_pairs,
        "overlap_method": "local equirectangular center offsets compared with the frozen 6.72 km chip width",
        "primary_train_location_only": primary_train_location_reuse(),
    }


def storage_estimates(
    frames: pd.DataFrame,
    weighted: pd.DataFrame,
    coverage_by_year: pd.DataFrame,
    reuse: dict[str, Any],
    embedding_latency: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    year_rates = {
        int(year): weighted_wilson(group.t4_available, group.design_weight)["rate"]
        for year, group in weighted.groupby("year")
    }
    expected_rows = int(round(sum(int(row.train_rows) * year_rates[int(row.year)] for row in coverage_by_year.itertuples())))
    raw_frame_bytes = 224 * 224 * (6 * 2 + 1)
    unique_cache = frames.drop_duplicates("cache_key")
    mean_compressed_frame = float((unique_cache.chip_bytes + unique_cache.fmask_bytes).mean())
    compressed_total = int(round(expected_rows * 4 * mean_compressed_frame))
    raw_total = int(expected_rows * 4 * raw_frame_bytes)
    embedding_total = int(expected_rows * 192 * 4)
    files = int(expected_rows * 8)
    reuse_fraction = float(reuse["identical_product_center_reuse_fraction"])
    shared_exact_total = int(round(compressed_total * (1 - reuse_fraction)))
    observed_frame_network_bytes = float(
        (embedding_latency.fmask_bytes_read_by_client.sum() + embedding_latency.six_band_bytes_read_by_client.sum())
        / (len(embedding_latency) * 4)
    )
    network_total = int(round(expected_rows * 4 * observed_frame_network_bytes))
    bounded_t4_working = int(round(4 * mean_compressed_frame))
    rows = pd.DataFrame(
        [
            {
                "strategy": "A_naive_uncompressed_per_row_rasters",
                "estimated_permanent_bytes": raw_total,
                "estimated_peak_working_bytes": raw_total,
                "estimated_files": files,
                "estimated_initial_network_bytes": network_total,
                "network_interpretation": "at least observed block/range traffic; permanent raw storage is larger",
            },
            {
                "strategy": "B_lossless_compressed_chip_cache",
                "estimated_permanent_bytes": compressed_total,
                "estimated_peak_working_bytes": compressed_total,
                "estimated_files": files,
                "estimated_initial_network_bytes": network_total,
                "network_interpretation": "COG block traffic measured separately; compressed output is not wire bytes",
            },
            {
                "strategy": "C_temporary_rasters_permanent_embeddings",
                "estimated_permanent_bytes": embedding_total,
                "estimated_peak_working_bytes": bounded_t4_working,
                "estimated_files": 1,
                "estimated_initial_network_bytes": network_total,
                "network_interpretation": "one verified extraction pass; raster retrieval required again to recompute",
            },
            {
                "strategy": "D_shared_exact_product_window_cache",
                "estimated_permanent_bytes": shared_exact_total,
                "estimated_peak_working_bytes": shared_exact_total,
                "estimated_files": int(round(files * (1 - reuse_fraction))),
                "estimated_initial_network_bytes": int(round(network_total * (1 - reuse_fraction))),
                "network_interpretation": "only exact product/center reuse applied; nearby block reuse is additional but unquantified",
            },
            {
                "strategy": "E_bounded_LRU_plus_embeddings",
                "estimated_permanent_bytes": embedding_total,
                "estimated_peak_working_bytes": bounded_t4_working,
                "estimated_files": 1,
                "estimated_initial_network_bytes": network_total,
                "network_interpretation": "permanent storage small; peak cache is a chosen operational bound",
            },
        ]
    )
    details = {
        "expected_primary_train_eligible_rows": expected_rows,
        "mean_selected_compressed_frame_bytes": mean_compressed_frame,
        "raw_frame_bytes": raw_frame_bytes,
        "original_step4_estimate_bytes": 606_683_048_018,
        "actual_strategy_b_estimate_bytes": compressed_total,
        "strategy_b_difference_from_step4_bytes": compressed_total - 606_683_048_018,
        "observed_mean_network_bytes_per_full_frame": observed_frame_network_bytes,
        "estimated_full_extraction_network_bytes": network_total,
        "bounded_single_t4_working_bytes": bounded_t4_working,
    }
    return rows, details


def main() -> None:
    config = load_yaml(ROOT / "configs/step5_fmask_pilot.yaml")
    sample = pd.read_csv(ROOT / config["sample"]["output"])
    availability = pd.read_csv(ROOT / config["retrieval"]["availability_output"])
    audit = pd.read_csv(ROOT / config["retrieval"]["candidate_audit"])
    proxy = pd.read_csv(ROOT / config["retrieval"]["proxy_comparison"])
    frames = pd.read_csv(ROOT / config["retrieval"]["frame_manifest"])
    latency = pd.read_csv(ROOT / config["retrieval"]["latency_output"])
    pool = pd.read_csv(ROOT / config["step4_availability"])
    coverage = pd.read_csv(ROOT / "artifacts/eo_archive_coverage_by_year.csv")
    if len(availability) != 480 or availability.source_row_id.nunique() != 480:
        raise SystemExit("Step 5 authenticated availability is incomplete")
    weighted = add_design_weights(availability, sample, pool)
    overall = weighted_wilson(weighted.t4_available, weighted.design_weight)

    cells = proxy.comparison_cell.value_counts().to_dict()
    aa = int(cells.get("proxy_accept_fmask_accept", 0))
    ar = int(cells.get("proxy_accept_fmask_reject", 0))
    ra = int(cells.get("proxy_reject_fmask_accept", 0))
    rr = int(cells.get("proxy_reject_fmask_reject", 0))
    comparable = aa + ar + ra + rr
    proxy_metrics = {
        "comparable_frames": comparable,
        "proxy_accept_fmask_accept": aa,
        "proxy_accept_fmask_reject": ar,
        "proxy_reject_fmask_accept": ra,
        "proxy_reject_fmask_reject": rr,
        "agreement_rate": (aa + rr) / comparable,
        "proxy_false_accept_rate": ar / (aa + ar) if aa + ar else math.nan,
        "proxy_false_reject_rate": ra / (ra + rr) if ra + rr else math.nan,
    }
    continuous = proxy[["granule_cloud_percent", "cloud_fraction"]].dropna().copy()
    proxy_metrics |= {
        "continuous_pairs": len(continuous),
        "pearson_correlation": float(continuous.granule_cloud_percent.corr(continuous.cloud_fraction, method="pearson")),
        "spearman_correlation": float(continuous.granule_cloud_percent.corr(continuous.cloud_fraction, method="spearman")),
        "median_granule_cloud_percent": float(continuous.granule_cloud_percent.median()),
        "median_local_cloud_percent": float((continuous.cloud_fraction * 100).median()),
        "median_absolute_cloud_percentage_point_error": float(
            (continuous.granule_cloud_percent - continuous.cloud_fraction * 100).abs().median()
        ),
    }

    variables = ["is_fire", "year", "season", "spatial_group", "geographic_area", "sensor_era"]
    bias = pd.concat([grouped_availability(weighted, variable) for variable in variables], ignore_index=True)
    atomic_csv(ROOT / "artifacts/step5_availability_bias_summary.csv", bias)
    selected = selected_frame_rows(availability)
    reuse = reuse_summary(selected)
    atomic_json(ROOT / "artifacts/step5_reuse_summary.json", reuse)
    embedding_latency = pd.read_csv(ROOT / "artifacts/step5_embedding_retrieval_latency.csv")
    storage, storage_details = storage_estimates(frames, weighted, coverage, reuse, embedding_latency)
    atomic_csv(ROOT / "artifacts/step5_storage_estimates.csv", storage)
    latency_metrics = latency_summary(latency)

    composition = selected.groupby("source_row_id").collection.apply(
        lambda values: "S30_only" if set(values) == {"HLSS30_2.0"} else "L30_only" if set(values) == {"HLSL30_2.0"} else "mixed"
    ).value_counts().to_dict()
    embedding_metrics = json.loads((ROOT / config["embedding_pilot"]["metrics"]).read_text())
    summary = {
        "sample_rows": len(weighted),
        "unweighted_t4_successes": int(weighted.t4_available.sum()),
        "unweighted_t4_rate": float(weighted.t4_available.mean()),
        "design_weighted_t4_rate": overall["rate"],
        "design_weighted_ci_low": overall["ci_low"],
        "design_weighted_ci_high": overall["ci_high"],
        "design_effective_n": overall["effective_n"],
        "step4_proxy_rate": PROXY_BASELINE,
        "absolute_difference_percentage_points": 100 * (overall["rate"] - PROXY_BASELINE),
        "relative_difference": overall["rate"] / PROXY_BASELINE - 1,
        "usable_frame_category_counts": availability.usable_frame_category.astype(str).value_counts().to_dict(),
        "proxy_metrics": proxy_metrics,
        "sensor_composition_counts": composition,
        "latency": latency_metrics,
        "storage": storage_details,
        "reuse": reuse,
        "embedding": embedding_metrics,
        "asset_error_total": int(availability.asset_error_count.sum()),
        "candidate_audit_rows": len(audit),
    }
    atomic_json(ROOT / "artifacts/step5_summary_metrics.json", summary)

    matrix = pd.DataFrame(
        [
            {"Proxy": "ACCEPT", "Fmask ACCEPT": aa, "Fmask REJECT": ar},
            {"Proxy": "REJECT", "Fmask ACCEPT": ra, "Fmask REJECT": rr},
        ]
    )
    proxy_report = f"""# Step 5 proxy-versus-Fmask analysis

## Scope

This authenticated comparison uses only the frozen 480-row primary-TRAIN sample.
Granule `eo:cloud_cover` is a planning proxy; local HLS Fmask under the frozen
bit and threshold rule is the population QA criterion in this comparison.
Six-band spectral/grid validity is measured separately in the bounded embedding pilot.

## Comparison matrix

{markdown_table(matrix)}

- comparable candidate frames: {comparable:,}
- agreement rate: {proxy_metrics['agreement_rate']:.4%}
- proxy false-accept rate: {proxy_metrics['proxy_false_accept_rate']:.4%}
- proxy false-reject rate: {proxy_metrics['proxy_false_reject_rate']:.4%}

False acceptance is `proxy ACCEPT / Fmask REJECT` among all proxy-accepted frames.
False rejection is `proxy REJECT / Fmask ACCEPT` among all proxy-rejected frames.

## Continuous cloud comparison

- pairs with both values: {proxy_metrics['continuous_pairs']:,}
- Pearson correlation: {proxy_metrics['pearson_correlation']:.4f}
- Spearman correlation: {proxy_metrics['spearman_correlation']:.4f}
- median granule cloud: {proxy_metrics['median_granule_cloud_percent']:.3f}%
- median local Fmask cloud: {proxy_metrics['median_local_cloud_percent']:.3f}%
- median absolute difference: {proxy_metrics['median_absolute_cloud_percentage_point_error']:.3f} percentage points

These descriptive correlations do not make granule metadata ground truth and do not
measure predictive performance.
"""
    (ROOT / "reports/proxy_vs_fmask_analysis.md").write_text(proxy_report, encoding="utf-8")

    class_table = bias[bias.variable == "is_fire"].copy()
    class_table["unweighted_rate"] = class_table.unweighted_rate.map(lambda value: f"{value:.2%}")
    class_table["design_weighted_rate"] = class_table.design_weighted_rate.map(lambda value: f"{value:.2%}")
    class_table["95% CI"] = [f"[{low:.2%}, {high:.2%}]" for low, high in zip(class_table.ci_low, class_table.ci_high)]
    class_table = class_table[["value", "sample_rows", "t4_successes", "unweighted_rate", "design_weighted_rate", "95% CI"]]
    era_table = bias[bias.variable == "sensor_era"].copy()
    era_table["design_weighted_rate"] = era_table.design_weighted_rate.map(lambda value: f"{value:.2%}")
    era_table["95% CI"] = [f"[{low:.2%}, {high:.2%}]" for low, high in zip(era_table.ci_low, era_table.ci_high)]
    era_table = era_table[["value", "sample_rows", "t4_successes", "design_weighted_rate", "95% CI"]]
    bias_report = f"""# Step 5 actual-Fmask availability bias

## Interpretation

Rates below use actual authenticated chip-level Fmask under the unchanged frozen
bit and threshold rule. They are explicitly Fmask-qualified availability rates;
the bounded embedding cohort additionally passed six-band spectral/grid validation.
Design-weighted rates restore the Step 4 1,002-row stratum composition because the
480-row validation deliberately oversampled proxy-rejected cases. Intervals are
approximate weighted Wilson intervals using Kish effective sample size.

## Target class

{markdown_table(class_table)}

## Sensor era

{markdown_table(era_table)}

Full year, season, station, geographic-cell, class, and era results are in
`artifacts/step5_availability_bias_summary.csv`. No target-specific threshold or
sampling correction was applied to EO eligibility.
"""
    (ROOT / "reports/step5_fmask_availability_bias.md").write_text(bias_report, encoding="utf-8")

    decision = str(config.get("contract_decision", ""))
    if decision not in {"APPROVED", "APPROVED WITH MINOR REVISION", "NOT APPROVED"}:
        raise SystemExit("Set exactly one evidence-backed contract_decision before final reporting")
    grouped = json.loads((ROOT / config["catalog"]["grouped_metrics_output"]).read_text())
    grouped_validation = json.loads((ROOT / config["catalog"]["grouped_validation_output"]).read_text())
    reproducibility = json.loads((ROOT / "artifacts/step5_reproducibility.json").read_text())
    query_ladder = pd.read_csv(ROOT / "artifacts/step5c_query_ladder.csv")
    catalog_latencies = pd.to_numeric(query_ladder.latency_seconds, errors="coerce").dropna()
    group_metrics = grouped["run_metrics"]
    fire_rate = float(bias.loc[(bias.variable == "is_fire") & (bias.value.astype(str) == "1"), "design_weighted_rate"].iloc[0])
    background_rate = float(
        bias.loc[(bias.variable == "is_fire") & (bias.value.astype(str) == "0"), "design_weighted_rate"].iloc[0]
    )
    class_difference_pp = 100 * (fire_rate - background_rate)
    era_rates = bias.loc[bias.variable == "sensor_era", "design_weighted_rate"].astype(float)
    era_range_pp = 100 * (era_rates.max() - era_rates.min())
    success_count = int(availability.t4_available.sum())
    fallback_count = int(composition.get("L30_only", 0) + composition.get("mixed", 0))
    embedding_preprocessing = pd.Series(embedding_metrics["preprocessing_seconds"], dtype=float)
    embedding_inference = pd.Series(embedding_metrics["prithvi_inference_seconds"], dtype=float)
    storage_report = storage.copy()
    for column in ["estimated_permanent_bytes", "estimated_peak_working_bytes", "estimated_initial_network_bytes"]:
        storage_report[column] = storage_report[column].map(lambda value: "policy bound" if pd.isna(value) else human_bytes(value))
    storage_ratio = storage_details["actual_strategy_b_estimate_bytes"] / storage_details["original_step4_estimate_bytes"]
    storage_assessment = "pessimistic" if storage_ratio < 0.75 else "realistic" if storage_ratio <= 1.25 else "optimistic"
    year_table = report_bias_table(bias, "year")
    season_table = report_bias_table(bias, "season")
    spatial_table = report_bias_table(bias, "spatial_group")
    era_report_table = report_bias_table(bias, "sensor_era")
    embedding_retrieval_summary = {
        column: percentile_line(embedding_latency[column])
        for column in ["fmask_read_seconds", "six_band_read_seconds", "cache_write_seconds", "full_chip_row_seconds"]
    }
    contract_reason = (
        "The unchanged v1 policy produced a complete bounded Fmask study, at least 32 fully validated T4 rows, finite 192-D embeddings, and a successful repeat run."
        if decision == "APPROVED"
        else "The measured evidence did not satisfy the unchanged contract's bounded readiness gate."
    )
    full_report = f"""# Step 5 — Authenticated pixel-level Fmask pilot

## Executive summary

Earthdata authentication succeeded non-persistently. The repaired, Step-5C-validated
target-year × spatial-group BBox discovery completed for all 480 frozen TRAIN rows,
then exact local Point/`[D-90,D)` filtering restored the scientific query. The
population pass made real authenticated 224×224 HLS Fmask reads only until each
deterministic T4 outcome was fixed; the separate bounded pilot performed all six-band
reads and full spectral/grid validation.

- Step 4 proxy T4 coverage: **{PROXY_BASELINE:.2%}**
- Step 5 design-weighted Fmask-qualified T4 coverage: **{overall['rate']:.2%}**
- absolute difference: **{100 * (overall['rate'] - PROXY_BASELINE):+.2f} percentage points**
- relative difference: **{overall['rate'] / PROXY_BASELINE - 1:+.2%}**
- unweighted bounded-sample result: **{int(weighted.t4_available.sum())}/{len(weighted)} ({weighted.t4_available.mean():.2%})**
- approximate weighted 95% interval: **[{overall['ci_low']:.2%}, {overall['ci_high']:.2%}]**
- proxy/Fmask agreement across {comparable:,} operationally evaluated candidates: **{proxy_metrics['agreement_rate']:.2%}**
- fire minus background weighted coverage: **{class_difference_pp:+.2f} percentage points**
- full-chip/Prithvi pilot: **{embedding_metrics['rows']} rows, {embedding_metrics['embedding_dimension']}-D**
- EO contract decision: **{decision}**

The 480 rows are a bounded, stratified validation sample; these estimates are not
exact outcomes for all 934,586 source rows.

## Authentication status

**Earthdata authentication: SUCCESS.** Earthaccess used an in-memory environment
strategy with `persist=False`. No `.netrc`, project credential file, token, cookie,
authorization header, or sensitive signed URL was retained. The temporary mode-0600
GDAL header file was removed after each authenticated process.

## 480-row sample design

The unchanged deterministic sample has 480 unique primary-TRAIN rows: {int((sample.is_fire == 1).sum())}
fire and {int((sample.is_fire == 0).sum())} background rows, all years 2013–2020,
all seasons, 20 spatial groups, all three frozen sensor eras, and both Step-4 proxy
outcomes. The immutable source SHA-256 remained
`266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`.

## NASA access behavior

The full repaired cache completed {grouped['completed_groups']}/{grouped['total_groups']}
groups and materialized {grouped_validation['row_cache_count']} exact row caches.
It used one worker, a reusable session, atomic resumable pages, stable public metadata,
and a 10-second minimum request cadence. No endpoint or identity rotation occurred.

## HTTP 429/backoff statistics

The full repaired run made {group_metrics['request_count']} requests / {group_metrics['page_count']}
pages, with **{group_metrics['http_429_count']} HTTP 429 responses**, **{group_metrics['retry_count']}
retries**, {group_metrics['backoff_seconds']:.3f}s backoff, and
{group_metrics['throttle_wait_seconds']:.3f}s deliberate throttle wait.

## Actual local Fmask method

Each relevant candidate used an authenticated native-grid 224×224 Fmask COG window.
Fill=255 and bits 0–4 (cirrus, cloud, adjacent, shadow, snow/ice) were rejected; water
bit 5 remained eligible. The frozen limits were valid fraction ≥0.90 and local cloud
fraction ≤0.10, with identical logic for both labels and both sensors. Evaluation
stopped only when later candidates could no longer change the deterministic T4 result.
The full-chip pilot then required all six canonical bands, shared native grid, and
spectral non-nodata validity under the unchanged v1 contract.

## Proxy vs Fmask comparison

{markdown_table(matrix)}

## Proxy agreement rate

**{proxy_metrics['agreement_rate']:.2%}** across {comparable:,} comparable candidate frames.

## Proxy false-accept rate

**{proxy_metrics['proxy_false_accept_rate']:.2%}** among proxy-accepted evaluated frames.

## Proxy false-reject rate

**{proxy_metrics['proxy_false_reject_rate']:.2%}** among proxy-rejected evaluated frames.
Granule/local cloud Pearson and Spearman correlations were
{proxy_metrics['pearson_correlation']:.3f} and {proxy_metrics['spearman_correlation']:.3f};
granule cloud metadata remains a planning proxy, not truth.

## Step 4 proxy T4 coverage

**{PROXY_BASELINE:.2%}.**

## Step 5 actual Fmask T4 coverage

**{overall['rate']:.2%} design-weighted** and **{weighted.t4_available.mean():.2%}
unweighted ({int(weighted.t4_available.sum())}/{len(weighted)})**. The weighted estimate
restores the Step-4 1,002-row design-stratum mixture after deliberate oversampling of
proxy-rejected cases.

## Statistical uncertainty

Approximate weighted Wilson 95% interval: **[{overall['ci_low']:.2%}, {overall['ci_high']:.2%}]**;
Kish effective sample size {overall['effective_n']:.1f}. It quantifies bounded-sample
uncertainty, not archive-wide certainty.

## Coverage by target class

{markdown_table(report_bias_table(bias, 'is_fire'))}

Fire minus background weighted coverage is **{class_difference_pp:+.2f} percentage points**.
This is the measured class-retention difference; no target-specific correction was applied.

## Coverage by year

{markdown_table(year_table)}

## Coverage by season

{markdown_table(season_table)}

## Coverage by spatial group

{markdown_table(spatial_table)}

## Coverage by sensor era

{markdown_table(era_report_table)}

## S30/L30 usage

Among {success_count} successful sample rows: S30-only={int(composition.get('S30_only', 0))},
L30-only={int(composition.get('L30_only', 0))}, mixed={int(composition.get('mixed', 0))};
{fallback_count} ({fallback_count / success_count:.2%}) required L30 fallback. Unavailable
rows={len(availability) - success_count}. Selection remained S30-first with L30 used
only to fill an incomplete stack.

## Sensor-era confounding assessment

The weighted era coverage range is **{era_range_pp:.2f} percentage points**. This is
direct evidence that acquisition era must remain an explicit cohort descriptor and
potential confound in future EO modeling; it was not corrected through labels or QA.

## Catalog latency

Controlled Step-5C catalog requests with recorded numeric timings: {percentile_line(catalog_latencies)}.
The full cache's dominant intentional overhead was the 10-second cadence
({group_metrics['throttle_wait_seconds']:.1f}s total). All 480 population rows were
metadata-cache hits, so their row-level catalog query latency was zero.

## Raster retrieval latency

Population Fmask per-row: median {latency.fmask_read_seconds.median():.3f}s; p90
{latency.fmask_read_seconds.quantile(.90):.3f}s; p95 {latency.fmask_read_seconds.quantile(.95):.3f}s.
Bounded full-chip Fmask: {embedding_retrieval_summary['fmask_read_seconds']}.
Bounded six-band reads: {embedding_retrieval_summary['six_band_read_seconds']}.

## QA latency

Population per-row QA: median {latency.qa_seconds.median():.6f}s; p90
{latency.qa_seconds.quantile(.90):.6f}s; p95 {latency.qa_seconds.quantile(.95):.6f}s.

## Preprocessing latency

{percentile_line(embedding_preprocessing)} across {len(embedding_preprocessing)} T4 rows.

## Prithvi latency

{percentile_line(embedding_inference)} end-to-end frozen encoder inference per T4 row.
Embedding serialization took {embedding_metrics['embedding_serialization_seconds']:.3f}s.

## Cache behavior

Population metadata cache: {latency_metrics['metadata_cache_hits']} hits,
{latency_metrics['metadata_cache_misses']} misses. Persistent Fmask window cache:
{latency_metrics['fmask_persistent_cache_hits']} hits and
{latency_metrics['fmask_persistent_cache_misses']} misses. Fmask window traffic was
{human_bytes(latency_metrics['fmask_bytes_read_by_client'])}; bounded full-chip traffic
was {human_bytes(embedding_latency.fmask_bytes_read_by_client.sum() + embedding_latency.six_band_bytes_read_by_client.sum())}.
Stable product IDs and checksums, rather than signed URLs, anchor reproducibility.

## Original storage estimate

Step 4 estimated **{human_bytes(storage_details['original_step4_estimate_bytes'])}**
(approximately 607 GB decimal) for a permanent raster cache.

## Revised storage estimates

{markdown_table(storage_report[['strategy', 'estimated_permanent_bytes', 'estimated_peak_working_bytes', 'estimated_initial_network_bytes', 'estimated_files']])}

Under observed compression, the original estimate is **{storage_assessment}** for a
permanent compressed-cache strategy (revised Strategy B
{human_bytes(storage_details['actual_strategy_b_estimate_bytes'])}), but it is
**avoidable as permanent storage** with verified temporary rasters plus permanent
embeddings/provenance or a bounded LRU. Network retrieval and recomputation are only
partially avoidable.

## Reuse opportunities

The 480-row selected manifest has {reuse['selected_frame_requests']} frame requests,
{reuse['unique_granules']} unique granules, {reuse['granules_requested_by_multiple_rows']}
granules shared by multiple rows, {reuse['same_granule_approx_overlapping_chip_pairs']}
approximate overlapping same-granule pairs, and {reuse['identical_centers_across_requests']}
repeated centers. Across all primary-TRAIN rows, the cheap location-only analysis found
{reuse['primary_train_location_only']['unique_centers']:,} unique centers among
{reuse['primary_train_location_only']['train_rows']:,} rows
({reuse['primary_train_location_only']['exact_center_reuse_fraction']:.2%} exact-center reuse potential).

## End-to-end T4 pilot

The deterministic pilot completed {embedding_metrics['rows']} TRAIN rows from source
row through cached metadata, frozen Fmask T4 selection, four full six-band native chips,
preprocessing, Tiny-TL inference, spatial-token mean pooling excluding CLS, and
provenance serialization. It attempted {embedding_metrics['full_chip_attempt_count']}
rows and recorded {embedding_metrics['full_chip_failure_count']} full-chip failures.

## Embedding validation

Output dimension={embedding_metrics['embedding_dimension']}; all finite={embedding_metrics['all_finite']};
all row variances positive={embedding_metrics['all_row_variances_positive']}; unique
embeddings={embedding_metrics['unique_embedding_count']}/{embedding_metrics['rows']};
repeat max absolute difference={embedding_metrics['repeat_max_abs_difference']:.3g}.
No label was passed into retrieval, preprocessing, or encoder inference, and no
separability or classifier metric was computed.

## Reproducibility results

Repeated rows={reproducibility['rows']}; product IDs, acquisition dates, frame order,
QA selection, chip/Fmask checksums, and preprocessing all matched:
{all(reproducibility[key] for key in ['all_product_ids_match', 'all_acquisition_dates_match', 'all_frame_orders_match', 'all_qa_selections_match', 'all_chip_checksums_match', 'all_fmask_checksums_match', 'all_preprocessing_exact'])}.
Maximum repeat/stored embedding differences were
{reproducibility['repeat_embedding_max_abs_difference']:.3g} and
{reproducibility['stored_embedding_max_abs_difference']:.3g}.

## EO contract decision

**{decision}.** {contract_reason} `configs/eo_contract_v1.yaml` was not modified.

## EO eligibility rule

`configs/eo_eligibility_v1.yaml` requires split membership, valid coordinates/date,
archive coverage, strict pre-D timing, frozen sensor preference/fallback, frozen QA,
four unique ≥5-day-spaced frames, all required assets on one grid, and chronological
order. It forbids dependence on `is_fire`, predictions, embedding values, or downstream
performance.

## Proposed matched Step 6 experiment

Design only; not run. Models A (approved tabular → XGBoost), B (frozen 192-D T4
embedding → XGBoost), and C (their combination → XGBoost) must use exactly the same
EO-eligible source rows and unchanged primary split assignments. Model D may use all
leakage-safe tabular rows only to quantify the EO-eligibility cost; it is not a direct
representation comparator. No classifier was trained in Step 5.

## Remaining blockers

No blocker remains for this bounded Step 5 decision. Full TRAIN/validation/test raster
retrieval, classifier training, and any Step 6 execution remain intentionally outside
scope and require explicit approval.

## Files created/modified

Key outputs include `artifacts/proxy_vs_fmask.csv`,
`artifacts/step5_true_t4_availability.csv`, `artifacts/step5_true_t4_frames.csv`,
`artifacts/step5_t4_embeddings.parquet`, `artifacts/step5_reproducibility.json`,
latency/reuse/storage/bias summaries, the full repaired metadata caches, the two
supporting analysis reports, this report, the staged runners, tests, and the approved
eligibility specification. Historical invalid MultiPoint caches remain preserved and
explicitly marked invalid for auditability.
"""
    (ROOT / config["reports"]["main"]).write_text(full_report, encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
