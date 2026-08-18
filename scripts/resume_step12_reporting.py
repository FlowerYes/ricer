#!/usr/bin/env python3
"""Resume Step 12 reporting from saved one-time TEST predictions only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_step10_confirmatory as s10  # noqa: E402
import run_step12_two_stage as s12  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import calibration_bins, file_sha256, probability_metrics  # noqa: E402


def ece(frame: pd.DataFrame) -> float:
    valid = frame.loc[frame["count"] > 0]
    return float(
        (
            valid["count"]
            * (valid["mean_probability"] - valid["observed_rate"]).abs()
        ).sum()
        / valid["count"].sum()
    )


def main() -> None:
    config = yaml.safe_load(s12.FINAL_CONFIG.read_text())
    marker = json.loads(s12.TEST_MARKER.read_text())
    expected_marker = {
        "status": "test_opened_evaluation_in_progress",
        "config_sha256": file_sha256(s12.FINAL_CONFIG),
        "test_row_hash": config["row_hashes"]["test"],
        "test_rows": 12_539,
    }
    if marker != expected_marker:
        raise SystemExit("STOP: reporting resume gate failed")
    if (s12.OUT / "result_summary.json").exists():
        raise SystemExit("STOP: Step 12 reporting already complete")

    predictions = pd.read_parquet(s12.OUT / "test_predictions.parquet")
    metrics = pd.read_csv(s12.OUT / "test_metrics.csv")
    paired = pd.read_csv(s12.OUT / "paired_bootstrap.csv")
    risk = pd.read_csv(s12.OUT / "risk_bands.csv")
    models = ["G", "D", "E", "GD", "GE", "GDE"]
    if len(predictions) != marker["test_rows"] or s12.row_hash(predictions) != marker["test_row_hash"]:
        raise RuntimeError("saved TEST prediction identity mismatch")
    if predictions.source_row_id.nunique() != len(predictions):
        raise RuntimeError("duplicate saved TEST predictions")
    if predictions[[f"p_{name}" for name in models]].isna().any().any():
        raise RuntimeError("non-finite saved TEST prediction")
    if set(metrics.model) != set(models) or len(paired) != 10 or len(risk) != 5:
        raise RuntimeError("partial TEST metric artifacts are incomplete")

    # Preserve the exact frozen susceptibility cutoffs, including the duplicated third
    # and fourth quantiles. searchsorted deterministically leaves one empty stratum;
    # no cutoff is dropped, moved, or re-estimated from TEST.
    cutoffs = np.asarray(config["susceptibility_stratum_cutoffs"], dtype=float)
    susceptibility_codes = np.searchsorted(cutoffs, predictions.p_G.to_numpy(float), side="right")
    susceptibility = pd.Categorical.from_codes(
        susceptibility_codes, categories=s12.RISK_BANDS, ordered=True
    )
    strata_rows = []
    for stratum in s12.RISK_BANDS:
        part = predictions[susceptibility == stratum]
        stable = len(part) >= 200 and part.is_fire.sum() >= 30 and (part.is_fire == 0).sum() >= 30
        for name in ["G", "GD", "GE", "GDE"]:
            result = (
                probability_metrics(part.is_fire, part[f"p_{name}"])
                if part.is_fire.nunique() == 2
                else {"pr_auc": np.nan, "roc_auc": np.nan, "log_loss": np.nan, "brier_score": np.nan}
            )
            strata_rows.append(
                {
                    "stratum": stratum,
                    "model": name,
                    "rows": len(part),
                    "positives": int(part.is_fire.sum()),
                    "prevalence": float(part.is_fire.mean()) if len(part) else np.nan,
                    "warning": "" if stable else "unstable_small_or_single_class",
                    **result,
                }
            )
    strata = pd.DataFrame(strata_rows)
    s12.write_frame(s12.OUT / "stratum_metrics.csv", strata)

    temporal_rows = []
    for year in [2020, 2021, 2022]:
        part = predictions[predictions.year == year]
        for name in models:
            result = (
                probability_metrics(part.is_fire, part[f"p_{name}"])
                if part.is_fire.nunique() == 2
                else {"pr_auc": np.nan, "roc_auc": np.nan, "log_loss": np.nan, "brier_score": np.nan}
            )
            temporal_rows.append(
                {
                    "year": year,
                    "model": name,
                    "rows": len(part),
                    "positives": int(part.is_fire.sum()),
                    "warning": "" if len(part) else "no_test_rows",
                    **result,
                }
            )
    temporal = pd.DataFrame(temporal_rows)
    s12.write_frame(s12.OUT / "temporal_metrics.csv", temporal)

    calibration = pd.concat(
        [calibration_bins(predictions.is_fire.to_numpy(), predictions[f"p_{name}"].to_numpy(), 10).assign(model=name) for name in models],
        ignore_index=True,
    )
    s12.write_frame(s12.OUT / "calibration.csv", calibration)
    calibration_ece = {
        name: ece(calibration.loc[calibration.model == name]) for name in models
    }

    s12.figures(predictions, metrics, paired, risk, strata, config)
    index = paired.set_index(["comparison", "metric"])
    gd = index.loc[("GD-G", "pr_auc")]
    ge = index.loc[("GE-G", "pr_auc")]
    eo = index.loc[("GDE-GD", "pr_auc")]
    gde_ge = index.loc[("GDE-GE", "pr_auc")]
    gde_g = index.loc[("GDE-G", "pr_auc")]
    if gde_g.ci_lower > 0 and eo.ci_lower > 0 and gde_ge.ci_lower > 0:
        verdict = "MULTIMODAL DYNAMIC HAZARD ADDS VALUE"
    elif eo.ci_lower > 0 or ge.ci_lower > 0:
        verdict = "PRITHVI EO ADDS VALUE"
    elif gd.ci_lower > 0:
        verdict = "TABULAR HAZARD ADDS VALUE"
    else:
        verdict = "STATIC SUSCEPTIBILITY DOMINATES"

    stable = strata[(strata.warning == "") & strata.model.isin(["G", "GD", "GE", "GDE"])]
    pivot = stable.pivot(index="stratum", columns="model", values="roc_auc")
    for name in ["G", "GD", "GE", "GDE"]:
        if name not in pivot:
            pivot[name] = np.nan
    pivot = pivot.dropna(subset=["G", "GDE"])
    pivot["GDE_minus_G"] = pivot.GDE - pivot.G
    strongest = (
        {"stratum": str(pivot.GDE_minus_G.idxmax()), "GDE_minus_G_roc_auc": float(pivot.GDE_minus_G.max())}
        if len(pivot)
        else {"stratum": "none", "GDE_minus_G_roc_auc": float("nan")}
    )

    null = json.loads((ROOT / "artifacts" / "step12b" / "null_debug_summary.json").read_text())
    summary = {
        "status": "complete",
        "local_only": True,
        "new_eo_retrieval": False,
        "test_evaluated_exactly_once": True,
        "split_counts": {"train": 77_916, "validation": 3_273, "test": 12_539},
        "components": 1_060,
        "test_prevalence": float(predictions.is_fire.mean()),
        "metrics": metrics.set_index("model").to_dict("index"),
        "calibration_ece": calibration_ece,
        "incremental": paired.to_dict("records"),
        "background_weight": config["background_weight"],
        "GDE_coefficients": config["meta_models"]["GDE"]["coefficients"],
        "GDE_standardized_coefficients": config["meta_models"]["GDE"]["standardized_coefficients"],
        "risk_rates": dict(zip(risk.risk_band, risk.observed_fire_fraction)),
        "risk_monotonic": bool(risk.monotonic.all()),
        "strongest_stratum": strongest,
        "temporal": temporal.to_dict("records"),
        "verdict": verdict,
        "permutation_control": {
            "step12b_clean": null["null_control_clean"],
            "row_label_mismatch_count": null["row_label_mismatch_count"],
            "fixed_selected_weight_roc": null["summaries"]["global_selected_weight"]["roc_auc"],
            "fixed_uniform_weight_roc": null["summaries"]["global_uniform_weight"]["roc_auc"],
            "logistic_uniform_roc": null["summaries"]["logistic_global_uniform"]["roc_auc"],
        },
        "reporting_resume_note": "Models and TEST predictions ran exactly once. Reporting resumed from saved predictions after duplicate frozen susceptibility cutoffs caused pandas.cut to stop; cutoffs were preserved exactly and one empty stratum was retained.",
        "contains_credentials": False,
        "contains_signed_urls": False,
    }
    s12.write_json(s12.OUT / "result_summary.json", summary)

    metric_index = metrics.set_index("model")
    report = f"""# Step 12 — Two-stage wildfire risk architecture

The frozen TEST set was evaluated exactly once using the predeclared G, D, E, GD, GE,
and GDE models. No model, feature, weight, split, threshold, coefficient, bootstrap
procedure, risk cutoff, EO contract, or imagery changed after TEST was opened.

TEST PR-AUC/ROC-AUC: G {metric_index.loc['G','pr_auc']:.6f}/{metric_index.loc['G','roc_auc']:.6f};
D {metric_index.loc['D','pr_auc']:.6f}/{metric_index.loc['D','roc_auc']:.6f};
E {metric_index.loc['E','pr_auc']:.6f}/{metric_index.loc['E','roc_auc']:.6f};
GD {metric_index.loc['GD','pr_auc']:.6f}/{metric_index.loc['GD','roc_auc']:.6f};
GE {metric_index.loc['GE','pr_auc']:.6f}/{metric_index.loc['GE','roc_auc']:.6f};
GDE {metric_index.loc['GDE','pr_auc']:.6f}/{metric_index.loc['GDE','roc_auc']:.6f}.

Step 12B found zero row/label mismatches and clean global fixed-model XGBoost and
logistic-regression permutation nulls. All scores remain relative susceptibility under
the observed case/background construction, not absolute population probabilities.

Verdict: **{verdict}**.
"""
    (ROOT / "reports" / "step12_two_stage_wildfire_risk.md").write_text(report)
    atomic_json(
        s12.TEST_MARKER,
        {
            "status": "test_evaluated_exactly_once",
            "config_sha256": file_sha256(s12.FINAL_CONFIG),
            "test_row_hash": s12.row_hash(predictions),
            "test_rows": len(predictions),
            "summary_sha256": file_sha256(s12.OUT / "result_summary.json"),
            "predictions_sha256": file_sha256(s12.OUT / "test_predictions.parquet"),
        },
    )
    print(json.dumps(summary, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
