#!/usr/bin/env python3
"""Finalize the Step 16 diagnostic report from frozen, local-only outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "step16"
REPORT = ROOT / "reports" / "step16_2021_2022_regime_shift.md"


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def table(frame: pd.DataFrame, digits: int = 5) -> str:
    def cell(value: Any) -> str:
        if pd.isna(value): return "NA"
        if isinstance(value, (float, np.floating)): return f"{float(value):.{digits}f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    headers = list(map(str, frame.columns))
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    rows.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(rows)


def main() -> None:
    required = [
        "year_distribution_comparison.csv", "susceptibility_year_comparison.csv", "embedding_shift_metrics.json",
        "eo_quality_by_year.csv", "control_sampling_by_year.csv", "residual_effect_by_tier.csv",
        "residual_effect_by_group.csv", "calibration_by_year.csv", "monthly_drift.csv",
        "reweighted_year_comparison.csv", "result_summary.json",
    ]
    if not all((OUT / name).is_file() for name in required):
        raise SystemExit("STOP: completed Step 16 artifacts required")
    predictions = pd.read_parquet(ROOT / "artifacts" / "step15" / "temporal_backtest_predictions.parquet")
    manifest = pd.read_csv(ROOT / "artifacts" / "step15" / "backtest_manifest.csv")
    manifest = manifest.loc[manifest.step15_role == "backtest"]
    frame = predictions.merge(manifest[["source_row_id", "coarse_cell", "fine_cell"]], on="source_row_id", validate="one_to_one")
    distribution = pd.read_csv(OUT / "year_distribution_comparison.csv")
    if not distribution.feature.astype(str).str.startswith("count:").any():
        count_rows = []
        for metric, column in [("row", "source_row_id"), ("component", "component_id"), ("coarse_group", "coarse_cell"), ("fine_group", "fine_cell")]:
            values = {}
            for year, part in frame.groupby("year"):
                values[year] = len(part) if metric == "row" else part[column].nunique()
            count_rows.append({"feature": f"count:{metric}", "year_2021_mean": values[2021], "year_2022_mean": values[2022]})
        distribution = pd.concat([distribution, pd.DataFrame(count_rows)], ignore_index=True)
        write_frame(OUT / "year_distribution_comparison.csv", distribution)

    residual_rows = []
    for year, part in frame.groupby("year"):
        residual_g = part.is_fire.to_numpy() - part.p_G.to_numpy()
        residual_rows.append({
            "year": year, "rows": len(part), "eo_residual_mean": part.eo_residual.mean(),
            "eo_residual_pearson_with_G_error": pearsonr(part.eo_residual, residual_g).statistic,
            "eo_residual_spearman_with_G_error": spearmanr(part.eo_residual, residual_g).statistic,
        })
    residual_summary = pd.DataFrame(residual_rows)
    write_frame(OUT / "residual_error_by_year.csv", residual_summary)

    susceptibility = pd.read_csv(OUT / "susceptibility_year_comparison.csv")
    shift = json.loads((OUT / "embedding_shift_metrics.json").read_text())
    quality = pd.read_csv(OUT / "eo_quality_by_year.csv")
    controls = pd.read_csv(OUT / "control_sampling_by_year.csv")
    tier = pd.read_csv(OUT / "residual_effect_by_tier.csv")
    group = pd.read_csv(OUT / "residual_effect_by_group.csv")
    calibration = pd.read_csv(OUT / "calibration_by_year.csv")
    drift = pd.read_csv(OUT / "monthly_drift.csv")
    reweighted = pd.read_csv(OUT / "reweighted_year_comparison.csv")
    classifier = pd.read_csv(OUT / "year_classifier_metrics.csv")
    conditional = pd.read_csv(OUT / "conditional_embedding_shift.csv")
    summary = json.loads((OUT / "result_summary.json").read_text())

    tier_share = susceptibility.pivot(index="tier", columns="year", values="share").reindex(["Very Low", "Low", "Moderate", "High", "Very High"]).reset_index()
    tier_share.columns = ["tier", "share_2021", "share_2022"]
    tier_effect = tier[["year", "tier", "rows", "prevalence", "delta_log_loss", "delta_brier_score", "delta_pr_auc", "delta_roc_auc", "eo_residual_pearson_with_G_error"]]
    stable_group = group.loc[group.stable == True, ["year", "coarse_cell", "rows", "prevalence", "delta_log_loss", "delta_pr_auc", "delta_roc_auc", "eo_residual_pearson_with_G_error"]]
    calibration_view = calibration[["year", "model", "log_loss", "brier_score", "pr_auc", "roc_auc", "ece", "calibration_intercept", "calibration_slope"]]
    quarter = drift.loc[drift.frequency == "quarter", ["period", "rows", "prevalence", "mean_susceptibility", "mean_eo_residual", "delta_log_loss", "delta_pr_auc", "delta_roc_auc"]]
    month = drift.loc[drift.frequency == "month", ["period", "rows", "prevalence", "delta_log_loss", "delta_pr_auc", "delta_roc_auc"]]
    reweight_view = reweighted[["source_year", "target_composition_year", "scheme", "delta_log_loss", "delta_brier_score", "delta_pr_auc", "delta_roc_auc", "effective_sample_size", "target_common_support_fraction"]]

    root = {
        "classification": "G. MIXED",
        "dominant": ["A. STATIC-COMPOSITION SHIFT", "B. CONTROL-SAMPLING SHIFT"],
        "material_secondary": ["D. EO REPRESENTATION DRIFT", "E. CALIBRATION DRIFT"],
        "limited_evidence": ["F. TRUE CONCEPT DRIFT"],
        "not_supported": ["C. EO INPUT/QUALITY SHIFT"],
        "evidence": {
            "A": "susceptibility-tier JS distance 0.615; p_G SMD 0.848; 42.66% of 2022 was Very High versus 0% in 2021; tier reweighting changed 2022 GE-G log loss from +0.0366 to -0.0379",
            "B": "fine-cell JS distance 0.953; G ROC rose 0.828 to 0.939; nearest-neighbor label agreement rose 0.9893 to 0.9925; calendar-without-year domain AUC 0.848",
            "C": "near-identical S30 composition/timing and lower 2022 nodata; cloud QA unavailable under v2 spectral-nodata provenance",
            "D": "embedding year AUC 0.767; mean absolute per-dimension SMD 0.440; MMD^2 0.155; shifts remain within shared tiers/groups/classes",
            "E": "GE calibration changed from intercept/slope 0.240/0.986 to -1.365/1.634; 2021 calibration worsened 2022, while 2022 oracle calibration indicates a large probability-scale component",
            "F": "EO-error Pearson correlation fell 0.530 to 0.143 and became -0.211 in 2022 Very High, but non-overlap of that tier prevents separating temporal concept drift from extrapolation/control construction",
        },
    }
    recommendations = [
        {
            "rank": 1, "option": "Rolling, past-only calibration stratified by broad susceptibility",
            "defensibility": "high", "expected_benefit": "high for probability loss/calibration", "simplicity": "high", "overfitting_risk": "low-to-moderate",
            "reason": "GE calibration was nearly ideal in 2021 but shifted sharply in 2022; use only labels available before each forecast period.",
        },
        {
            "rank": 2, "option": "Temporally validated susceptibility-conditioned EO shrinkage",
            "defensibility": "high", "expected_benefit": "moderate-to-high", "simplicity": "moderate", "overfitting_risk": "moderate",
            "reason": "EO helped shared low/moderate strata but harmed the 2022 Very High stratum; enforce a very small monotone or tier-pooled gate and validate forward.",
        },
        {
            "rank": 3, "option": "Recency-weighted rolling E residual retraining with a temporal ensemble",
            "defensibility": "moderate-to-high", "expected_benefit": "moderate", "simplicity": "moderate", "overfitting_risk": "moderate",
            "reason": "embedding/domain shift remained within shared strata and residual alignment weakened; try this only after calibration and shrinkage.",
        },
    ]
    summary["root_cause"] = root
    summary["recommendations_not_run"] = recommendations
    summary["residual_error_by_year"] = residual_rows
    summary["report_complete"] = True
    (OUT / "result_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")

    report = f"""# Step 16 — Explaining the 2021 versus 2022 Prithvi regime shift

## Executive conclusion

The regime difference is **mixed, dominated by static/control composition**, with
material EO representation and calibration drift. It is not explained by degraded
HLS input quality. The 2022 cohort is much easier for static geography: G ROC-AUC
rose from 0.8283 to 0.9391, the frozen G-score standardized difference was 0.848,
and 42.66% of 2022 rows occupied the Very High susceptibility tier versus none in
2021. This creates a ceiling/extrapolation regime in which GE particularly harms
the 2022 Very High stratum.

The cleanest compositional diagnostic is tier standardization: GE−G log loss for
native 2022 was +0.0366 (harm), but became −0.0379 after reweighting 2022 to the
2021 tier mix. This has full target-tier support. The richer tier+geography+label
standardization retained +0.0238 harm but covered only 43.62% of the 2021 target
composition, so it cannot identify a full-population counterfactual and is reported
only as a low-overlap sensitivity.

## Basic distributions and static difficulty

{table(distribution)}

Susceptibility composition:

{table(tier_share)}

Frozen G class overlap fell from 0.303 in 2021 to 0.178 in 2022. Positive/background
mean G scores were 0.510/0.408 in 2021 and 0.833/0.415 in 2022. This answers the
static-ease question affirmatively: **2022 was dominated by locations where static
geography nearly determined the sampled label**, especially the large Very High
positive stratum and Very Low all-background stratum.

Control construction diagnostics:

{table(controls)}

Nearest-coordinate label agreement was already extreme and increased from 98.93%
to 99.25%. Fine-cell composition had Jensen–Shannon distance 0.953. The calendar
domain classifier deliberately excluded literal year but still achieved ROC-AUC
0.848, demonstrating markedly different seasonal sampling support.

## Prithvi representation shift

- Mean absolute per-dimension 2022−2021 SMD: {shift['per_dimension_2022_minus_2021']['mean_absolute_smd']:.3f}; RMS: {shift['per_dimension_2022_minus_2021']['rms_smd']:.3f}; maximum: {shift['per_dimension_2022_minus_2021']['max_absolute_smd']:.3f}.
- Dimensions with |SMD| > 0.2: {shift['per_dimension_2022_minus_2021']['dimensions_abs_smd_over_0_2']}/192; with |SMD| > 0.5: {shift['per_dimension_2022_minus_2021']['dimensions_abs_smd_over_0_5']}/192.
- PCA-whitened 2021−2022 centroid distance: {shift['pca_whitened_centroid_distance']['2021_vs_2022']:.3f}; 32 PCs explain {100*shift['pca_whitened_centroid_distance']['explained_variance_32']:.2f}% variance.
- RBF MMD²: {shift['mmd_2021_vs_2022']['mmd2_unbiased']:.3f} on {shift['mmd_2021_vs_2022']['sample_per_domain']} rows/domain.
- Held-out grouped Prithvi year-classifier ROC-AUC: {shift['year_classifier']['Prithvi_embedding']['roc_auc']:.3f}.

All held-out year classifiers:

{table(classifier)}

Conditional shifts persist after controlling individually for susceptibility tier,
broad geography, and class:

{table(conditional)}

This supports EO representation/domain drift beyond a pure change in locations,
although it does not by itself prove changed fire mechanisms.

## EO provenance and quality

{table(quality)}

Both years were essentially S30-only, candidate/selected counts were exactly four,
mean acquisition recency differed by only 0.41 day, and 2022 valid fraction was
higher (98.75% versus 97.45%). Cloud/shadow/snow statistics are not recoverable from
the existing v2 spectral-nodata-only provenance: their sentinel availability is 0%,
so no cloud-quality comparison is claimed. The database candidate count reflects
the materialized four-frame selection, not a wider archive candidate pool.

## Conditional EO effects

{table(tier_effect)}

The year effect does not disappear entirely after conditioning. GE improves log
loss in both years' Moderate tier (−0.109 in 2021; −0.086 in 2022), but the shared
Low tier changes from −0.174 benefit to +0.059 harm. The dominant 2022 Very High
tier is harmed by +0.092 and has negative Pearson EO/error alignment (−0.211); no
2021 rows occupy that tier, so this is extrapolation/non-overlap evidence rather
than a clean same-tier temporal comparison.

Stable broad-geography groups:

{table(stable_group)}

The shared c11_-2 group is most consequential: GE improves 2021 log loss by −0.112
but worsens 2022 by +0.087, while its prevalence rises from 80.6% to 92.1%. c10_-3
also changes from −0.191 to +0.011. This shows within-group drift in addition to
different group weights.

Overall EO residual alignment with static error:

{table(residual_summary)}

## Calibration drift

{table(calibration_view)}

GE is close to calibrated in 2021 (intercept 0.240, slope 0.986) but not in 2022
(−1.365, 1.634). Applying the 2021 calibration mapping to 2022 worsens log loss from
0.447 to 0.480. An in-sample 2022 oracle mapping reaches 0.377, showing a substantial
probability-scale component, but calibration cannot explain the GE ranking decline
(PR-AUC 0.848 versus G 0.933; ROC-AUC 0.915 versus 0.939). The oracle is diagnostic,
not a performance claim or deployed recalibration.

## Temporal transition

{table(quarter)}

The clearest regime change begins in **2022 Q3**, where GE−G log loss becomes +0.0769
after remaining favorable through Q2. July is the first clearly harmful month
(+0.0626); September is worst (+0.1956). This coincides with a sharp rise in mean G
susceptibility to 0.761 and prevalence to 77.4% in Q3.

Monthly details:

{table(month)}

## Composition standardization

{table(reweight_view)}

Tier-only reweighting has the strongest interpretable support: every 2021 target
tier is represented in 2022, and it reverses the 2022 log-loss conclusion. Richer
standardizations are unstable because year-specific geography/label strata have
poor overlap. Therefore composition explains most of the aggregate sign reversal,
but shared-tier and shared-group changes leave representation/calibration and
possibly concept drift as material residual explanations.

## Root-cause classification

- **A. STATIC-COMPOSITION SHIFT — strong.** {root['evidence']['A']}.
- **B. CONTROL-SAMPLING SHIFT — strong.** {root['evidence']['B']}.
- **C. EO INPUT/QUALITY SHIFT — not supported.** {root['evidence']['C']}.
- **D. EO REPRESENTATION DRIFT — material.** {root['evidence']['D']}.
- **E. CALIBRATION DRIFT — material.** {root['evidence']['E']}.
- **F. TRUE CONCEPT DRIFT — possible but not isolated.** {root['evidence']['F']}.

Dominant classification: **G. MIXED**, primarily composition/control sampling, then
representation and calibration drift. “True concept drift” remains a residual
hypothesis because the largest harmful 2022 tier has no 2021 support.

## Ranked next-model options — proposed only, not run

1. **Rolling, past-only calibration stratified by broad susceptibility.** Highest simplicity and direct support; update only from labels available before each forecast period.
2. **Temporally validated susceptibility-conditioned EO shrinkage.** Use a tiny monotone or pooled-tier gate to protect high-susceptibility extrapolation; validate strictly forward.
3. **Recency-weighted rolling E residual retraining with a temporal ensemble.** Address residual representation/concept drift only after simpler calibration and shrinkage are exhausted.

No model, split, embedding, EO contract, or frozen Step 15 prediction was changed.
No EO retrieval or Prithvi fine-tuning occurred.
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report)
    print(json.dumps({"status": "report_complete", "root_cause": root["classification"], "report": str(REPORT)}, sort_keys=True))


if __name__ == "__main__":
    main()
