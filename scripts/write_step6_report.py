#!/usr/bin/env python3
"""Write the evidence-backed Step 6 report after the frozen TEST evaluation."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def eligible_mask(series: pd.Series) -> pd.Series:
    return series if series.dtype == bool else series.eq("True")


def percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def markdown_table(frame: pd.DataFrame) -> str:
    if not len(frame):
        return "No rows."
    def clean(value: Any) -> str:
        if pd.isna(value):
            return "NA"
        return str(value).replace("|", "\\|").replace("\n", " ")
    columns = [clean(value) for value in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines.extend("| " + " | ".join(clean(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def coverage_table(cohort: pd.DataFrame, grouping: str) -> pd.DataFrame:
    frame = cohort.groupby(grouping, dropna=False).eo_eligible.agg(["count", "sum", "mean"]).reset_index()
    frame.columns = [grouping, "population_rows", "eligible_rows", "coverage"]
    frame["coverage"] = frame.coverage.map(percent)
    return frame


def latency_table(connection: sqlite3.Connection) -> pd.DataFrame:
    frame = pd.read_sql_query("SELECT * FROM row_metrics", connection)
    columns = {
        "fmask_seconds": "Fmask window retrieval", "six_band_seconds": "six-band window retrieval",
        "qa_seconds": "QA", "preprocessing_seconds": "preprocessing",
        "inference_seconds": "Prithvi inference", "cache_write_seconds": "local cache write",
        "total_seconds": "end-to-end row",
    }
    rows = []
    for column, stage in columns.items():
        values = frame[column].to_numpy(dtype=float)
        rows.append({"stage": stage, "median_seconds": np.quantile(values, .5),
                     "p90_seconds": np.quantile(values, .9), "p95_seconds": np.quantile(values, .95)})
    return pd.DataFrame(rows).round(3)


def retrieval_summary(connection: sqlite3.Connection) -> dict[str, Any]:
    state = pd.read_sql_query(
        "SELECT split,status,terminal_reason,sensor_composition,provenance_source FROM row_state", connection
    )
    metrics = pd.read_sql_query("SELECT * FROM row_metrics", connection)
    cache = connection.execute(
        """SELECT count(*),coalesce(sum(fmask_cache_hit),0),
                  coalesce(sum(six_band_cache_hit),0) FROM candidate_qa"""
    ).fetchone()
    return {
        "state": state, "metrics": metrics,
        "bytes": int(metrics.bytes_read.sum()), "attempts": len(metrics),
        "retryable_attempts": int((metrics.outcome == "retryable_failure").sum()),
        "candidate_qa_rows": int(cache[0]), "fmask_cache_hits": int(cache[1]),
        "six_band_cache_hits": int(cache[2]),
    }


def main() -> None:
    config = load_yaml(ROOT / "configs/step6_matched_benchmark.yaml")
    output = config["outputs"]
    marker_path = ROOT / "artifacts/step6/test_evaluation_complete.json"
    if not marker_path.exists():
        raise SystemExit("STOP: report requires completed one-time frozen TEST evaluation")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    cohort = pd.read_csv(ROOT / output["matched_cohort"])
    cohort["eo_eligible"] = eligible_mask(cohort.eo_eligible)
    eligible = cohort[cohort.eo_eligible]
    validation = pd.read_csv(ROOT / output["validation_metrics"])
    test = pd.read_csv(ROOT / output["test_metrics"])
    paired = pd.read_csv(ROOT / output["paired_differences"])
    robustness = pd.read_csv(ROOT / output["robustness"])
    importance = pd.read_csv(ROOT / output["feature_importance"])
    confusion = pd.read_csv(ROOT / output["confusion_matrices"])
    trials = pd.read_csv(ROOT / output["xgb_trials"])
    final = load_yaml(ROOT / output["final_models"])
    cmr = json.loads((ROOT / config["catalog"]["grouped_metrics_output"]).read_text(encoding="utf-8"))
    cmr_access = json.loads(
        (ROOT / config["catalog"]["grouped_access_metrics_output"]).read_text(encoding="utf-8")
    )
    connection = sqlite3.connect(ROOT / config["state"]["database"])
    retrieval = retrieval_summary(connection)
    latency = latency_table(connection)
    connection.close()

    split_coverage = coverage_table(cohort, "split")
    class_coverage = coverage_table(cohort, "is_fire")
    era_coverage = coverage_table(cohort, "sensor_era")
    year_coverage = coverage_table(cohort, "year")
    season_coverage = coverage_table(cohort, "season")
    spatial_coverage = coverage_table(cohort, "spatial_group")
    matched_splits = (eligible.groupby("split").is_fire.agg(["count", "sum", "mean"])
                      .reset_index().rename(columns={"count": "matched_rows", "sum": "positives",
                                                     "mean": "prevalence"}))
    matched_splits["negatives"] = matched_splits.matched_rows - matched_splits.positives
    matched_splits["prevalence"] = matched_splits.prevalence.map(percent)
    class_rates = cohort.groupby("is_fire").eo_eligible.mean().to_dict()
    background_rate = float(class_rates.get(0, class_rates.get(False, float("nan"))))
    fire_rate = float(class_rates.get(1, class_rates.get(True, float("nan"))))
    class_difference_pp = 100 * (fire_rate - background_rate)
    era_rates = cohort.groupby("sensor_era").eo_eligible.mean()
    era_range_pp = 100 * float(era_rates.max() - era_rates.min())
    year_rates = cohort.groupby("year").eo_eligible.mean()
    year_range_pp = 100 * float(year_rates.max() - year_rates.min())
    reason = (cohort[~cohort.eo_eligible].terminal_reason.value_counts(dropna=False)
              .rename_axis("reason").reset_index(name="rows"))
    sensor = (eligible.sensor_composition.value_counts(dropna=False)
              .rename_axis("composition").reset_index(name="rows"))
    sensor["fraction"] = sensor.rows / len(eligible)
    sensor["fraction"] = sensor.fraction.map(percent)
    validation_primary = validation[validation.threshold_rule == "validation_f1"].round(5)
    test_primary = test[test.threshold_rule == "validation_f1"].round(5)
    paired = paired.round(5)
    top = (importance.sort_values(["model", "normalized_gain"], ascending=[True, False])
           .groupby("model").head(15).round(6))
    family = (importance.groupby(["model", "feature_family"], as_index=False).normalized_gain.sum()
              .round(6))
    fusion_eo = importance[(importance.model == "C") &
                           (importance.feature_family == "prithvi_embedding")]
    fusion_eo_used = int((fusion_eo.gain > 0).sum())
    fusion_eo_gain = float(fusion_eo.normalized_gain.sum())
    robust_summary = (robustness.groupby(["grouping", "model"], as_index=False)
                      .agg(groups=("group", "count"), finite_pr_auc=("pr_auc", "count"),
                           median_pr_auc=("pr_auc", "median"), median_roc_auc=("roc_auc", "median"))
                      .round(5))
    model_configs = pd.DataFrame([
        {
            "model": name, "best_iteration": value["best_iteration"],
            "boost_round_cap": value["num_boost_round_cap"],
            "validation_pr_auc": value["validation_pr_auc"],
            "frozen_threshold": value["decision_threshold"],
            "representation": value["representation"],
        }
        for name, value in final["models"].items()
    ]).round(6)
    ca = paired[(paired.metric == "pr_auc") & (paired.comparison == "C-A")].iloc[0]
    if ca.ci_lower > 0:
        interpretation = (
            f"Fusion improved matched TEST PR-AUC over the approved tabular baseline by "
            f"{ca.observed:+.5f} with a grouped-bootstrap 95% interval "
            f"[{ca.ci_lower:+.5f}, {ca.ci_upper:+.5f}], providing evidence that the frozen "
            "Prithvi representation added complementary predictive signal."
        )
    elif ca.ci_upper < 0:
        interpretation = (
            f"Fusion reduced matched TEST PR-AUC versus the approved tabular baseline by "
            f"{ca.observed:+.5f}, 95% interval [{ca.ci_lower:+.5f}, {ca.ci_upper:+.5f}]; "
            "the frozen Prithvi representation did not add value under this contract."
        )
    else:
        interpretation = (
            f"Fusion changed matched TEST PR-AUC versus the approved tabular baseline by "
            f"{ca.observed:+.5f}, but the grouped-bootstrap 95% interval "
            f"[{ca.ci_lower:+.5f}, {ca.ci_upper:+.5f}] includes zero. Frozen Prithvi "
            "embeddings therefore did not add clearly measurable value beyond tabular features."
        )
    run_metrics = cmr_access.get("cumulative_metrics", {})
    report = f"""# Step 6 matched frozen-Prithvi benchmark

## Executive summary

Step 6 completed the authorized EO eligibility assessment for all **{len(cohort):,}** primary-split rows. **{len(eligible):,}** rows ({percent(len(eligible) / len(cohort))}) were eligible under the unchanged `eo_contract_v1` and have a finite 192-D frozen T4 Prithvi embedding. Models A, B, and C used exactly the same eligible rows and the same primary split. Hyperparameters and decision thresholds were selected using TRAIN/VALIDATION only; TEST was evaluated once after the configuration hash was frozen. No Prithvi fine-tuning and no Step 7 work were performed.

The primary frozen TEST comparison is shown below. PR-AUC is the main class-imbalance metric; paired spatial-group bootstrap intervals provide uncertainty for model differences.

{markdown_table(test_primary[["model", "pr_auc", "roc_auc", "balanced_accuracy", "precision", "recall", "f1", "threshold", "rows", "positives"]])}

## Scope, contracts, and leakage controls

- Source SHA-256: `{config['source_sha256']}`.
- EO contract: unchanged frozen `eo_contract_v1`.
- Prediction cutoff: pre-event only; selected acquisitions are in `[D-90, D)` with no D/post-D imagery.
- Tabular predictors: the 10 features approved by `feature_policy_v1` only.
- Representation: frozen four-frame Prithvi Tiny-TL embedding, spatial-token mean pooling excluding CLS, 192 dimensions.
- Retrieval and eligibility state did not contain `is_fire`; labels were joined only after all rows were terminal.
- Preprocessing was fitted on matched TRAIN rows only, then applied without refitting.
- TEST was excluded from tuning, early stopping, threshold selection, and model choice.

## Scientific question

Does a frozen, strictly pre-event Prithvi T4 representation add predictive value beyond the approved leakage-safe tabular baseline when row identity, split, tuning budget, and EO availability are held exactly constant?

## Full-population EO eligibility

{markdown_table(split_coverage)}

### Eligibility by target class

{markdown_table(class_coverage)}

Fire-row coverage was **{percent(fire_rate)}** and background-row coverage was **{percent(background_rate)}**, an absolute fire-minus-background difference of **{class_difference_pp:+.2f} percentage points**. The frozen eligibility rule was identical for both labels. This difference was not used to alter QA thresholds or sampling.

### Eligibility by sensor era

{markdown_table(era_coverage)}

The maximum-minus-minimum era coverage range was **{era_range_pp:.2f} percentage points**; the corresponding annual range was **{year_range_pp:.2f} percentage points**. These are direct measures of temporal/sensor-era selection confounding in the full primary population.

### Eligibility by year

{markdown_table(year_coverage)}

### Eligibility by season

{markdown_table(season_coverage)}

### Eligibility by spatial group

{markdown_table(spatial_coverage)}

### Terminal ineligibility reasons

{markdown_table(reason)}

### Selected T4 sensor composition

{markdown_table(sensor)}

## Authenticated retrieval and operational behavior

Earthdata authentication succeeded with transient, non-persistent credentials. No credential, token, cookie, authorization header, or signed asset URL is recorded in artifacts or this report.

CMR grouped discovery completed **{cmr.get('completed_groups', 'unknown')} / {cmr.get('total_groups', 'unknown')}** groups. The recorded catalog run made **{run_metrics.get('request_count', 'unknown')}** requests, encountered **{run_metrics.get('http_429_count', 'unknown')}** HTTP 429 responses, performed **{run_metrics.get('retry_count', 'unknown')}** retries, and spent **{run_metrics.get('backoff_seconds', 'unknown')} seconds** in recorded backoff. Discovery used one worker, persistent cache, request deduplication, at least ten seconds between requests, bounded backoff, and exact `Retry-After` handling.

Raster/embedding processing recorded **{retrieval['attempts']:,}** row attempts, including **{retrieval['retryable_attempts']:,}** transient-failure attempts, and transferred approximately **{retrieval['bytes'] / 2**30:.2f} GiB** at the client-observed layer. Selected raster chips were held only in a bounded temporary cache and evicted after atomic embedding/provenance commits.

Across **{retrieval['candidate_qa_rows']:,}** recorded candidate evaluations, the persistent bounded cache served **{retrieval['fmask_cache_hits']:,}** Fmask-window hits and **{retrieval['six_band_cache_hits']:,}** six-band-window hits. The process-local GDAL range cache additionally reused nearby protected COG blocks without persisting whole scenes.

### Measured stage latency

{markdown_table(latency)}

## Matched cohort and representation integrity

The cohort contains one eligibility outcome for every primary row. Each eligible row has exactly four unique, ordered frames and one finite, nonzero 192-D float32 embedding. The A/B/C cohort identity is fixed by source-row hashes stored before modeling. Existing validated Step 5 embeddings were reused rather than regenerated when their provenance matched.

### Matched TRAIN/VALIDATION/TEST sizes and prevalence

{markdown_table(matched_splits)}

## Model specification and tuning

All three models received the same **{len(trials[trials.model == 'A'])}** candidate hyperparameter configurations, the same random seed, TRAIN-derived class weight, and validation early-stopping rule:

- Model A: approved tabular features only.
- Model B: frozen 192-D Prithvi T4 embedding only.
- Model C: approved tabular features plus the frozen embedding.

### Approved tabular feature set

`{', '.join(final['tabular_source_features'])}`

Categorical values were imputed with TRAIN-only modes and one-hot encoded with unknown categories ignored; binary values used TRAIN-only mode imputation; remaining numeric values used TRAIN-only median imputation. No target encoding or unnecessary scaling was applied.

### Frozen Prithvi representation

Model B/C used only the frozen 192-D T4 vector generated from the four approved HLS frames. Year, spatial group, sensor era, sensor composition, product identity, and QA diagnostics were never predictors.

The frozen XGBoost version was `{final['xgboost_version']}`. The selected configurations are preserved in `configs/step6_final_models.yaml` and were hashed before TEST evaluation.

{markdown_table(model_configs)}

### Frozen threshold selection

Each model's threshold maximized F1 on its matched VALIDATION probabilities; deterministic ties selected the smallest maximizing threshold. Both threshold 0.5 and this frozen threshold were evaluated on TEST without re-selection.

### Validation results at validation-selected thresholds

{markdown_table(validation_primary[["model", "pr_auc", "roc_auc", "balanced_accuracy", "precision", "recall", "f1", "threshold", "rows", "positives"]])}

## Frozen one-time TEST results

{markdown_table(test_primary)}

### Model A — approved tabular only

{markdown_table(test_primary[test_primary.model == "A"])}

### Model B — frozen Prithvi embedding only

{markdown_table(test_primary[test_primary.model == "B"])}

### Model C — approved tabular plus frozen Prithvi

{markdown_table(test_primary[test_primary.model == "C"])}

### Spatial-group bootstrap uncertainty and paired differences

The intervals below use {config['modeling_gate']['grouped_bootstrap_replicates']:,} deterministic resamples of complete TEST spatial groups. With few held-out spatial groups, these intervals should be interpreted as conditional sensitivity estimates rather than population-wide certainty.

{markdown_table(paired)}

### B − A

{markdown_table(paired[paired.comparison == "B-A"])}

### C − A

{markdown_table(paired[paired.comparison == "C-A"])}

### C − B

{markdown_table(paired[paired.comparison == "C-B"])}

## Calibration

Calibration-bin artifacts were written for validation and TEST. Brier score and log loss are included in the metrics tables; no post-TEST recalibration was performed.

## Confusion matrices

{markdown_table(confusion)}

## Robustness slices

Performance was summarized without tuning by sensor era, year, season, sensor composition, and spatial group. Groups lacking both classes correctly have undefined PR/ROC discrimination metrics.

{markdown_table(robust_summary)}

### Sensor-era robustness

{markdown_table(robustness[robustness.grouping == "sensor_era"])}

### Sensor-composition robustness

{markdown_table(robustness[robustness.grouping == "sensor_composition"])}

### Temporal robustness by TEST year

{markdown_table(robustness[robustness.grouping == "year"])}

### Spatial robustness by held-out group

{markdown_table(robustness[robustness.grouping == "spatial_group"])}

## Feature importance

Gain importance is descriptive and is not interpreted causally. Model C's aggregate normalized gain by representation family is:

{markdown_table(family)}

Model C assigned nonzero gain to **{fusion_eo_used}/192** latent EO dimensions; their aggregate normalized gain was **{fusion_eo_gain:.4f}**. Individual Prithvi dimensions have no assumed direct physical interpretation.

The top per-feature gains are:

{markdown_table(top)}

## Interpretation

{interpretation}

## Reproducibility and audit trail

The retrieval database uses SQLite WAL mode, FULL synchronous commits, atomic row claims, restart recovery, terminal-versus-transient outcome separation, product and Fmask caches, and atomic embedding/provenance commits. The one-time TEST completion marker records the frozen model hash, TEST cohort hash, and output hashes. Its status is `{marker['status']}`.

## Limitations

- Negative controls remain plausible but unverified, so background-label uncertainty remains a scientific limitation.
- EO eligibility changes the analyzed population; class, year, sensor-era, and spatial coverage tables must accompany model results.
- Granule discovery and client-observed network-byte instrumentation do not measure all provider-side transfer or cache behavior.
- The grouped spatial bootstrap is constrained by the number of TEST spatial groups.
- XGBoost gain importance can distribute credit among correlated features and does not establish mechanism.
- This experiment evaluates frozen Tiny-TL embeddings, not fine-tuned Prithvi.

## Recommended Step 7 (not run)

Preserve this benchmark as the immutable baseline. If later authorized, Step 7 should use the observed paired effect and sensor-era diagnostics to pre-register a narrow ablation or representation-improvement experiment without changing the primary split, leakage policy, or frozen Step 6 results. No such experiment was started here.

## Step 6 decision and hard stop

Step 6 is complete only for the frozen matched comparison documented here. Model D (tabular-only on all leakage-safe rows) was not run because it is not a direct representation comparison and was optional. No Step 7 work, classifier beyond the specified A/B/C experiment, Prithvi fine-tuning, LoRA, split change, or label/contract change was performed.

## Files created or updated

- `configs/step6_matched_benchmark.yaml`
- `configs/step6_final_models.yaml`
- `artifacts/step6/` retrieval state, cohort, embeddings, provenance, tuning, predictions, metrics, uncertainty, calibration, robustness, importance, and integrity freezes
- `reports/step6_matched_model_benchmark.md`
- Step 6 source scripts/modules and tests
"""
    report_path = ROOT / output["report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_suffix(".tmp.md")
    temporary.write_text(report, encoding="utf-8")
    temporary.replace(report_path)
    print(json.dumps({"status": "complete", "report": str(report_path.relative_to(ROOT))}, sort_keys=True))


if __name__ == "__main__":
    main()
