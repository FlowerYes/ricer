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
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
