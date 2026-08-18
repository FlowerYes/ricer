#!/usr/bin/env python3
"""Render the frozen Step 17 report and poster figures without refitting models."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "step17"
FIG = OUT / "figures"
REPORT = ROOT / "reports" / "step17_temporal_adaptive_hazard.md"

COLORS = {
    "G": "#243B53",
    "GE0": "#E07A5F",
    "GE_ADAPT": "#2A9D8F",
    "improve": "#2A9D8F",
    "harm": "#D1495B",
}


def f(value: float, digits: int = 4) -> str:
    return "NA" if pd.isna(value) else f"{value:.{digits}f}"


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    rows = ["| " + " | ".join(map(str, columns)) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join("NA" if pd.isna(x) else str(x) for x in row) + " |")
    return "\n".join(rows)


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def architecture_figure() -> None:
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.axis("off")
    labels = [
        "Frozen static\nsusceptibility G",
        "Past-only monthly\nPrithvi residual E",
        "Development-selected\nEO gate: g = 1",
        "Development-selected\ncalibration: none",
        "Future-block\nrisk p(GE)",
    ]
    xs = np.linspace(0.09, 0.91, len(labels))
    for i, (x, label) in enumerate(zip(xs, labels)):
        color = "#E8F1F8" if i == 0 else "#E8F5F1"
        ax.text(x, 0.5, label, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.6", fc=color, ec="#52796F", lw=1.4))
        if i < len(labels) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.085, 0.5), xytext=(x + 0.085, 0.5),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="#52796F"))
    ax.set_title("Step 17 past-only temporal adaptation architecture", fontsize=14, weight="bold")
    ax.text(0.5, 0.11, "Each 2022 month is predicted before its labels enter any subsequent EO refit.",
            ha="center", fontsize=10, color="#4B5563")
    save(fig, "architecture.png")


def timeline_figure(manifest: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.set_xlim(pd.Timestamp("2020-01-01").value, pd.Timestamp("2023-01-01").value)
    ax.set_ylim(0, 1)
    ax.axis("off")
    periods = [
        ("2020 initialization", "2020-01-01", "2020-12-31", "#A8DADC"),
        ("2021 development\n10 available monthly blocks", "2021-01-01", "2021-12-31", "#F4A261"),
        ("Freeze", "2021-12-20", "2022-01-10", "#6D597A"),
        ("2022 final walk-forward\n12 monthly blocks", "2022-01-01", "2022-12-31", "#2A9D8F"),
    ]
    for label, start, end, color in periods:
        left, right = pd.Timestamp(start).value, pd.Timestamp(end).value
        ax.barh(0.55, right - left, left=left, height=0.25, color=color, edgecolor="white")
        ax.text((left + right) / 2, 0.55, label, ha="center", va="center", fontsize=9,
                color="white" if label == "Freeze" else "#172B4D", weight="bold")
    for year in [2020, 2021, 2022, 2023]:
        x = pd.Timestamp(f"{year}-01-01").value
        ax.text(x, 0.29, str(year), ha="center", va="top", fontsize=10)
    ax.annotate("train/update on dates < T", xy=(pd.Timestamp("2022-08-01").value, 0.92),
                xytext=(pd.Timestamp("2022-03-01").value, 0.92),
                arrowprops=dict(arrowstyle="->", color="#243B53"), ha="center", fontsize=10)
    ax.set_title("Walk-forward chronology: past labels only", fontsize=14, weight="bold")
    ax.text(0.5, 0.04, f"Manifest: {len(manifest[manifest.phase == 'development'])} development + "
            f"{len(manifest[manifest.phase == 'final_backtest'])} final blocks",
            transform=ax.transAxes, ha="center", fontsize=9, color="#4B5563")
    save(fig, "walk_forward_timeline.png")


def incremental_figure(blocks: pd.DataFrame) -> None:
    monthly = blocks[blocks.period.str.match(r"2022-\d{2}")].copy()
    pivot = monthly.pivot(index="period", columns="model", values="log_loss")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(pivot))
    ax.axhline(0, color="#243B53", lw=1)
    for model, marker in [("GE0", "o"), ("GE_ADAPT", "s")]:
        delta = pivot[model] - pivot["G"]
        ax.plot(x, delta, marker=marker, lw=2, label=f"{model} − G", color=COLORS[model])
    ax.fill_between(x, -1, 0, color="#2A9D8F", alpha=0.08, label="Improvement")
    ax.set_ylim(min(-0.08, np.nanmin((pivot.GE_ADAPT - pivot.G).values) - .02),
                max(0.22, np.nanmax((pivot.GE_ADAPT - pivot.G).values) + .02))
    ax.set_xticks(x, [p[-2:] for p in pivot.index])
    ax.set_xlabel("2022 month")
    ax.set_ylabel("Δ log loss (EO variant − G)")
    ax.set_title("Incremental EO value varied sharply through 2022")
    ax.legend(ncol=3, frameon=False)
    ax.grid(axis="y", alpha=.25)
    save(fig, "incremental_log_loss.png")


def gate_figure() -> None:
    tiers = ["Very Low", "Low", "Moderate", "High", "Very High"]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.bar(tiers, np.ones(5), color="#2A9D8F", alpha=.85)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Frozen EO multiplier γ")
    ax.set_title("Development selected no susceptibility shrinkage (γ = 1)")
    ax.text(2, 1.08, "Candidate decreasing/pooled gates worsened 2021 log loss",
            ha="center", fontsize=9, color="#4B5563")
    ax.grid(axis="y", alpha=.25)
    save(fig, "gate_by_tier.png")


def metrics_figure(blocks: pd.DataFrame) -> None:
    monthly = blocks[blocks.period.str.match(r"2022-\d{2}")]
    metrics = [("log_loss", "Log loss"), ("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC")]
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    periods = sorted(monthly.period.unique())
    x = np.arange(len(periods))
    for ax, (metric, title) in zip(axes, metrics):
        for model in ["G", "GE0", "GE_ADAPT"]:
            part = monthly[monthly.model == model].set_index("period").reindex(periods)
            ax.plot(x, part[metric], marker="o", lw=1.8, ms=4, label=model, color=COLORS[model])
        ax.set_ylabel(title)
        ax.grid(axis="y", alpha=.25)
    axes[0].legend(ncol=3, frameon=False)
    axes[-1].set_xticks(x, [p[-2:] for p in periods])
    axes[-1].set_xlabel("2022 month")
    fig.suptitle("Static G versus global and walk-forward EO models", fontsize=14, weight="bold")
    fig.tight_layout()
    save(fig, "metrics_through_time.png")


def risk_figure(risk: pd.DataFrame) -> None:
    tiers = ["Very Low", "Low", "Moderate", "High", "Very High"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x, width = np.arange(5), .36
    for offset, model in [(-width / 2, "G"), (width / 2, "GE_ADAPT")]:
        part = risk[risk.model == model].set_index("risk_band").reindex(tiers)
        ax.bar(x + offset, part.observed_fire_fraction, width, label=model, color=COLORS[model])
    ax.set_xticks(x, tiers)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Observed fire fraction")
    ax.set_title("Frozen 2022 risk-band reliability")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.25)
    ax.text(2.0, .94, "G High band is empty because two frozen cutoffs coincide",
            ha="center", fontsize=9, color="#4B5563")
    save(fig, "risk_bands.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / "configs" / "step17_temporal_adaptive_hazard_frozen.yaml").read_text())
    summary = json.loads((OUT / "result_summary.json").read_text())
    blocks = pd.read_csv(OUT / "block_metrics.csv")
    tiers = pd.read_csv(OUT / "tier_metrics.csv")
    calibration = pd.read_csv(OUT / "calibration_drift.csv")
    drift = pd.read_csv(OUT / "embedding_drift.csv")
    null = pd.read_csv(OUT / "adaptive_nulls.csv")
    components = pd.read_csv(OUT / "component_metrics.csv")
    risk = pd.read_csv(OUT / "risk_bands.csv")
    manifest = pd.read_csv(OUT / "walk_forward_manifest.csv")
    bootstrap = pd.read_csv(OUT / "incremental_bootstrap.csv")
    gate_trials = pd.read_csv(OUT / "gate_trials.csv")
    cal_trials = pd.read_csv(OUT / "calibration_trials.csv")
    recency_trials = pd.read_csv(OUT / "recency_trials.csv")

    architecture_figure()
    timeline_figure(manifest)
    incremental_figure(blocks)
    gate_figure()
    metrics_figure(blocks)
    risk_figure(risk)

    cumulative = blocks[blocks.period == "cumulative_2022"].copy()
    cumulative_display = cumulative[["model", "rows", "positives", "log_loss", "brier_score", "pr_auc", "roc_auc", "ece", "calibration_intercept", "calibration_slope"]].copy()
    for col in cumulative_display.columns[3:]:
        cumulative_display[col] = cumulative_display[col].map(lambda x: f(x))

    monthly = blocks[(blocks.model.isin(["G", "GE0", "GE_ADAPT"])) & blocks.period.str.match(r"2022-\d{2}")]
    monthly_wide = monthly.pivot(index="period", columns="model", values=["log_loss", "brier_score", "pr_auc", "roc_auc"])
    monthly_display = []
    for period, row in monthly_wide.iterrows():
        monthly_display.append({
            "block": period,
            "N": int(blocks[(blocks.period == period) & (blocks.model == "G")].rows.iloc[0]),
            "prevalence": f(blocks[(blocks.period == period) & (blocks.model == "G")].prevalence.iloc[0], 3),
            "GE0−G ΔLL": f(row[("log_loss", "GE0")]-row[("log_loss", "G")]),
            "ADAPT−G ΔLL": f(row[("log_loss", "GE_ADAPT")]-row[("log_loss", "G")]),
            "ADAPT−G ΔBrier": f(row[("brier_score", "GE_ADAPT")]-row[("brier_score", "G")]),
            "G PR": f(row[("pr_auc", "G")]),
            "ADAPT PR": f(row[("pr_auc", "GE_ADAPT")]),
        })
    monthly_display = pd.DataFrame(monthly_display)

    tier_cum = tiers[(tiers.period == "cumulative_2022") & (tiers.model == "GE_ADAPT")].copy()
    tier_cum = tier_cum[["tier", "rows", "positives", "prevalence", "delta_log_loss", "delta_brier_score", "delta_pr_auc", "delta_roc_auc"]]
    tier_cum["tier"] = pd.Categorical(tier_cum.tier, ["Very Low", "Low", "Moderate", "High", "Very High"], ordered=True)
    tier_cum = tier_cum.sort_values("tier")
    for col in tier_cum.columns[3:]:
        tier_cum[col] = tier_cum[col].map(lambda x: f(x))

    boot_adapt = bootstrap[bootstrap.comparison == "GE_ADAPT-G"].copy()
    for col in ["observed", "ci_lower", "ci_upper"]:
        boot_adapt[col] = boot_adapt[col].map(lambda x: f(x))

    components_display = components.copy()
    for col in ["log_loss", "brier_score", "pr_auc", "roc_auc"]:
        components_display[col] = components_display[col].map(lambda x: f(x))

    risk_display = risk.copy()
    risk_display["observed_fire_fraction"] = risk_display.observed_fire_fraction.map(lambda x: f(x))

    recency_display = recency_trials.sort_values("log_loss").copy()
    cal_display = cal_trials.sort_values("log_loss").copy()
    gate_display = gate_trials.sort_values("log_loss").copy()
    for frame in [recency_display, cal_display, gate_display]:
        for col in ["log_loss", "brier_score", "pr_auc", "roc_auc"]:
            frame[col] = frame[col].map(lambda x: f(x))

    drift_display = drift[["period", "rows", "pca_centroid_distance", "very_high_fraction", "GE_ADAPT_delta_log_loss"]].copy()
    for col in drift_display.columns[2:]:
        drift_display[col] = drift_display[col].map(lambda x: f(x))

    cal_cum = calibration[calibration.period == "cumulative_2022"].copy()
    cal_cum = cal_cum[["model", "brier_score", "ece", "calibration_intercept", "calibration_slope"]]
    for col in cal_cum.columns[1:]:
        cal_cum[col] = cal_cum[col].map(lambda x: f(x))

    selected = config["selected"]
    null_summary = summary["null"]
    report = f"""# Step 17 — temporal-adaptive Prithvi hazard

## Executive summary

The past-only walk-forward experiment is complete. Development used ten available monthly 2021 blocks to choose among 160 predeclared combinations; the architecture was frozen before opening 2022. Final evaluation predicted 10,122 rows in twelve monthly 2022 blocks, updating the EO residual model only with outcomes dated before each block.

Development selected **no susceptibility gate**, **no rolling calibrator**, and **no exponential time decay**. “No decay” still means a fresh monthly EO residual fit on all available past rows; it does not mean a frozen global model. All tested gates, calibration methods, and half-lives worsened development log loss. The prospective hypothesis that EO should be smoothly attenuated as susceptibility rises was therefore not supported strongly enough to deploy.

On cumulative 2022 data, static G remained best: log loss {f(cumulative[cumulative.model == 'G'].log_loss.iloc[0])} versus {f(cumulative[cumulative.model == 'GE_ADAPT'].log_loss.iloc[0])} for GE_ADAPT. The adaptive delta was +{f(summary['incremental_bootstrap'][0]['observed'])} (95% grouped-bootstrap CI {f(summary['incremental_bootstrap'][0]['ci_lower'])} to {f(summary['incremental_bootstrap'][0]['ci_upper'])}); positive is worse. GE_ADAPT improved log loss in April, May, and October only. It nevertheless helped identifiable susceptibility tiers and retained component-level ranking signal, so the predeclared verdict is **{summary['verdict']}**, not a globally successful temporally adaptive hazard model.

No EO was retrieved, no new embeddings were generated, no pre-2020 data were used, and nothing was retuned after final 2022 was opened.

## Scientific design and chronology

The static susceptibility score G was held fixed. For a prediction month beginning at T, the EO residual model and any candidate gate/calibrator could use only rows with outcomes dated before T. Initial fitting used 77,916 observations from 2020. Development covered 12,771 observations in the ten available monthly 2021 blocks (February–June and August–December). After selection and a file-hash freeze, final evaluation covered all twelve 2022 months. The manifest records row hashes, training cutoffs, and per-block model-version hashes.

![Architecture](../artifacts/step17/figures/architecture.png)

![Walk-forward timeline](../artifacts/step17/figures/walk_forward_timeline.png)

## Frozen selection

- EO half-life: **{selected['half_life']}** (all past rows, no exponential decay).
- Gate: **{selected['gate_family']}**, coefficient 1 for every susceptibility tier.
- Rolling calibration: **{selected['calibration_method']}**.
- Primary development criterion: future-block log loss, with Brier score then PR-AUC as tie-breakers.
- Development winner: log loss {f(selected['development_metrics']['log_loss'])}, Brier {f(selected['development_metrics']['brier_score'])}, PR-AUC {f(selected['development_metrics']['pr_auc'])}, ROC-AUC {f(selected['development_metrics']['roc_auc'])}.
- Drift-aware shrinkage was not promoted: the predeclared low-capacity development grid did not support even susceptibility gating, and final-2022 drift outcomes were reserved for diagnosis rather than post-hoc selection.
- The optional temporal ensemble was not run because the no-decay, all-history refit was the most stable and best development candidate.

### Recency trials

{markdown_table(recency_display)}

### Calibration trials

{markdown_table(cal_display)}

### Gate trials

{markdown_table(gate_display)}

![Frozen EO gate](../artifacts/step17/figures/gate_by_tier.png)

## Final 2022 cumulative results

{markdown_table(cumulative_display)}

GE_GATE and GE_CAL reproduce GE0 to numerical precision because development froze both interventions as “none.” GE_RECENT and GE_ADAPT are likewise identical because GE_ADAPT is the monthly all-history refit without an added gate or calibrator.

### Paired grouped-bootstrap differences versus G

{markdown_table(boot_adapt)}

Bootstrap intervals used 2,000 replicates over 59 spatiotemporal components. None of the four GE_ADAPT−G intervals excludes zero.

## Monthly walk-forward performance

Negative log-loss/Brier deltas indicate improvement over G.

{markdown_table(monthly_display)}

The only GE_ADAPT log-loss improvements were April ({monthly_display.loc[monthly_display.block == '2022-04', 'ADAPT−G ΔLL'].iloc[0]}), May ({monthly_display.loc[monthly_display.block == '2022-05', 'ADAPT−G ΔLL'].iloc[0]}), and October ({monthly_display.loc[monthly_display.block == '2022-10', 'ADAPT−G ΔLL'].iloc[0]}). April–May is the longest consecutive run (two blocks), and May is the strongest improvement. September was the largest degradation (+0.2002).

![Incremental log loss](../artifacts/step17/figures/incremental_log_loss.png)

![Metrics through time](../artifacts/step17/figures/metrics_through_time.png)

## Composition-aware susceptibility tiers

The following table is cumulative GE_ADAPT−G within the frozen G susceptibility tiers.

{markdown_table(tier_cum)}

GE_ADAPT lowered log loss in Very Low, Moderate, and High tiers, but worsened it in Low and Very High. The Low tier illustrates why ranking alone is insufficient: PR-AUC and ROC-AUC improved while log loss and Brier worsened. The 4,318-row Very High tier (91.50% fire prevalence) dominated the cumulative harm and suffered a +0.1333 log-loss delta. This is conditional EO value, not a prospectively learned decreasing gate.

## Calibration drift

{markdown_table(cal_cum)}

GE_ADAPT reduced cumulative ECE from {f(cumulative[cumulative.model == 'G'].ece.iloc[0])} to {f(cumulative[cumulative.model == 'GE_ADAPT'].ece.iloc[0])}, but worsened Brier score and log loss. That lower ECE came from the rolling EO residual predictions, not from an active calibrator: development selected no rolling calibration. Calibration intercept/slope remained materially non-ideal, and monthly calibration was unstable in single-class blocks.

## EO representation drift

{markdown_table(drift_display)}

PCA-centroid drift and GE_ADAPT incremental log loss had Pearson r = {f(summary['drift_correlation'], 3)}, a weak relationship. July had the largest PCA drift ({f(drift.pca_centroid_distance.max())}) and a 79.54% Very High composition, yet September had the worst EO delta despite moderate PCA drift. The evidence continues to favor changing susceptibility composition over drift magnitude alone as the proximate explanation.

## Adaptive EO permutation null

The bounded null used 20 permutations of EO residual alignment within temporal/component structure while holding G fixed. The null mean GE_ADAPT−G delta log loss was {f(null_summary['mean_delta_log_loss'])}; the observed delta was {f(null_summary['observed_delta_log_loss'])}, empirical p = {f(null_summary['empirical_p_log_loss'], 3)}. The null mean delta Brier was {f(null_summary['mean_delta_brier'])}; observed {f(null_summary['observed_delta_brier'])}, empirical p = {f(null_summary['empirical_p_brier'], 3)}. Real alignment was less harmful than the permuted null, but it did not improve G and did not cross the conventional 0.05 threshold.

## Component-level backtest

Predictions were aggregated to 59 spatiotemporal components using the predeclared maximum-risk rule so dense episodes could not dominate.

{markdown_table(components_display)}

GE0 improved component-level Brier, PR-AUC, and ROC-AUC relative to G and slightly improved log loss. GE_ADAPT retained substantial component ranking signal but had worse component log loss than G, reinforcing the conclusion that signal exists without reliable row-level probability improvement.

## Frozen risk bands

{markdown_table(risk_display)}

![Risk bands](../artifacts/step17/figures/risk_bands.png)

GE_ADAPT risk bands were monotonically ordered in 2022. G was marked non-monotonic because the frozen Moderate and High cutoffs coincide, leaving the High band empty; among non-empty G bands, observed fire fractions increased. The adaptive bands therefore improve the operational band layout, but this does not override their worse global proper-scoring-rule performance.

## Optional early-warning analysis

No early-warning trajectories were produced. Existing artifacts do not define repeated, fixed-lead observations within confirmed events cleanly enough to support defensible lead-time claims, and creating such trajectories would have required new EO processing outside this task.

## Interpretation and verdict

The central strong result is negative: past-only monthly updating, with the architecture chosen before 2022, did **not** beat static susceptibility globally in 2022. Static G had lower log loss and Brier and higher PR/ROC ranking. Neither recency decay, low-capacity susceptibility gates, nor rolling calibration improved 2021 future-block log loss enough to be frozen.

EO nevertheless improved probability loss in three susceptibility strata, improved three isolated/short runs of months, and materially improved component-level ranking for the frozen global GE0 reference. The appropriate predeclared verdict is **CONDITIONAL EO SIGNAL**. The criteria for **TEMPORALLY ADAPTIVE PRITHVI HAZARD** were not met: cumulative proper scores worsened, improvement lasted only two consecutive blocks, and the grouped confidence intervals included zero.

## Reproducibility and safeguards

- Final 2022 predictions contain exactly 10,122 unique source rows and finite probabilities.
- The final-open marker binds the frozen config and prediction file hashes and records one evaluation only.
- Each manifest cutoff precedes its prediction block; each monthly EO fit is based on rows no later than the cutoff.
- Source Step 15 configuration, prediction, and embedding hashes are frozen in the Step 17 config.
- No Earthdata or Planetary Computer client appears in the runner; no credentials or signed URLs are persisted.
- Weather/calendar fusion, new EO retrieval, new embeddings, Prithvi fine-tuning, and pre-2020 processing were not performed.
- The focused Step 17 tests and full regression suite are reported in the final handoff after execution.

## Files created

- `configs/step17_temporal_adaptive_hazard_frozen.yaml`
- `reports/step17_temporal_adaptive_hazard.md`
- `artifacts/step17/walk_forward_manifest.csv`
- `artifacts/step17/gate_trials.csv`
- `artifacts/step17/calibration_trials.csv`
- `artifacts/step17/recency_trials.csv`
- `artifacts/step17/walk_forward_predictions.parquet`
- `artifacts/step17/block_metrics.csv`
- `artifacts/step17/tier_metrics.csv`
- `artifacts/step17/calibration_drift.csv`
- `artifacts/step17/embedding_drift.csv`
- `artifacts/step17/adaptive_nulls.csv`
- `artifacts/step17/component_metrics.csv`
- `artifacts/step17/risk_bands.csv`
- six poster figures under `artifacts/step17/figures/`
"""
    REPORT.write_text(report)
    print(f"wrote {REPORT}")
    print(f"wrote 6 figures to {FIG}")


if __name__ == "__main__":
    main()
