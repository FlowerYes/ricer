#!/usr/bin/env python3
"""Write the sealed Step 6 matched A/B/C benchmark report from frozen artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def fmt(value: float) -> str:
    return f"{float(value):.4f}"


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/step6_model_benchmark.yaml").read_text())
    output = config["outputs"]
    final = yaml.safe_load((ROOT / output["final_models"]).read_text())
    cohort = pd.read_csv(ROOT / output["matched_cohort"])
    validation = pd.read_csv(ROOT / output["validation_metrics"])
    test = pd.read_csv(ROOT / output["test_metrics"])
    paired = pd.read_csv(ROOT / output["paired_differences"])
    robust = pd.read_csv(ROOT / output["robustness"])
    aggregate = pd.read_csv(ROOT / output["aggregate_importance"])
    summary = json.loads((ROOT / output["result_summary"]).read_text())
    marker = json.loads((ROOT / output["test_marker"]).read_text())
    if marker["status"] != "one_time_frozen_test_evaluation_complete":
        raise SystemExit("STOP: sealed TEST artifacts are incomplete")

    val = validation[validation.threshold_rule == "validation_f1"].set_index("model")
    frozen = test[test.threshold_rule == "validation_f1"].set_index("model")
    fixed = test[test.threshold_rule == "0.5"].set_index("model")
    pair_rows = paired[paired.estimate_type == "paired_difference"]
    c_eo = float(
        aggregate[(aggregate.model == "C") & (aggregate.feature_family == "prithvi_embedding")]
        .normalized_gain.iloc[0]
    )
    split_lines = []
    for name in ["train", "validation", "test"]:
        part = cohort[cohort.split == name]
        positives = int(part.is_fire.sum())
        split_lines.append(
            f"| {name.upper()} | {len(part):,} | {positives:,} | {len(part)-positives:,} | {positives/len(part):.4f} | "
            f"{','.join(map(str, sorted(part.year.unique())))} | {part.spatial_group.nunique()} |"
        )

    model_lines = []
    labels = {"A": "A Tabular", "B": "B Prithvi", "C": "C Fusion"}
    for model in ["A", "B", "C"]:
        model_lines.append(
            f"| {labels[model]} | {val.loc[model,'pr_auc']:.4f} | {frozen.loc[model,'pr_auc']:.4f} | "
            f"{frozen.loc[model,'roc_auc']:.4f} | {frozen.loc[model,'log_loss']:.4f} | "
            f"{frozen.loc[model,'brier_score']:.4f} | {frozen.loc[model,'balanced_accuracy']:.4f} | {frozen.loc[model,'f1']:.4f} |"
        )
    threshold_lines = []
    for model in ["A", "B", "C"]:
        for label, frame in [("0.5", fixed), ("validation-F1", frozen)]:
            row = frame.loc[model]
            threshold_lines.append(
                f"| {model} | {label} | {row.threshold:.6f} | {row.accuracy:.4f} | {row.balanced_accuracy:.4f} | "
                f"{row.precision:.4f} | {row.recall:.4f} | {row.f1:.4f} | {row.specificity:.4f} | "
                f"{int(row.tn)}/{int(row.fp)}/{int(row.fn)}/{int(row.tp)} |"
            )
    paired_lines = []
    for comparison in ["B-A", "C-A", "C-B"]:
        pr = pair_rows[(pair_rows.metric == "pr_auc") & (pair_rows.comparison == comparison)].iloc[0]
        roc = pair_rows[(pair_rows.metric == "roc_auc") & (pair_rows.comparison == comparison)].iloc[0]
        paired_lines.append(
            f"| {comparison} | {pr.observed:+.4f} | [{pr.ci_lower:+.4f}, {pr.ci_upper:+.4f}] | "
            f"{roc.observed:+.4f} | [{roc.ci_lower:+.4f}, {roc.ci_upper:+.4f}] |"
        )

    spatial = robust[robust.grouping == "spatial_group"]
    spatial_lines = []
    for group in sorted(spatial.group.unique()):
        part = spatial[spatial.group == group].set_index("model")
        spatial_lines.append(
            f"| {group} | {int(part.iloc[0].rows)} | {part.iloc[0].prevalence:.4f} | "
            f"{part.loc['A','pr_auc']:.4f} | {part.loc['B','pr_auc']:.4f} | {part.loc['C','pr_auc']:.4f} | "
            f"{part.loc['A','roc_auc']:.4f} | {part.loc['B','roc_auc']:.4f} | {part.loc['C','roc_auc']:.4f} |"
        )

    text = f"""# Step 6 Matched A/B/C Model Benchmark

## Research question and verdict

Does the frozen 192-D Prithvi representation add predictive value beyond the approved leakage-safe tabular predictors on exactly the same 2020+ observations?

**Verdict: FUSION HURTS under the frozen setup.** Model C's TEST PR-AUC is {summary['models']['C']['pr_auc']:.4f}, versus {summary['models']['A']['pr_auc']:.4f} for Model A (C−A {summary['models']['C']['pr_auc']-summary['models']['A']['pr_auc']:+.4f}). The three-spatial-group paired-bootstrap 95% CI is wide and crosses zero, so spatial generalization uncertainty is substantial; nevertheless, the observed fusion degradation is large and no post-TEST retuning was performed.

The negative controls remain **PLAUSIBLE BUT UNVERIFIED**. Results describe fire-vs-unverified-background classification in this frozen cohort, not calibrated wildfire-occurrence probability estimation.

## Exact matched cohort

All A/B/C matrices use identical rows and immutable primary splits.

| Split | Rows | Positive | Negative | Prevalence | Years | Spatial groups |
|---|---:|---:|---:|---:|---|---:|
{chr(10).join(split_lines)}

The analysis is 2020+ only: TRAIN is 2020, VALIDATION is 2021, and untouched TEST is 2022. Historical 2013–2019 generalization is not evaluated.

## Predictors and preprocessing

Model A uses only the ten approved source predictors: `{', '.join(final['approved_tabular_source_features'])}`. TRAIN-only median imputation is used for numeric features; TRAIN-only most-frequent imputation and one-hot encoding are used for categorical features, with unknown categories ignored. This produces {final['models']['A']['feature_count']} transformed columns.

Model B uses exactly the frozen 192-D `eo_contract_v2` embedding. Model C concatenates the same {final['models']['A']['feature_count']} tabular columns and 192 EO dimensions ({final['models']['C']['feature_count']} total). No row IDs, spatial groups, sensor metadata, product identities, acquisition dates, or target-derived variables enter any predictor matrix.

`eo_contract_v2` is the validated scalable approximation to the bounded pixel-Fmask v1 reference. Tiny-TL is frozen; no Prithvi fine-tuning, LoRA, or label input to the EO pipeline was used.

## Tuning and frozen configuration

Each model received the same deterministic 12-trial XGBoost search. Models were fit on matched TRAIN only and selected on matched VALIDATION average precision, with 75-round early stopping. `scale_pos_weight`={final['scale_pos_weight']:.6f} was derived from TRAIN only. Thresholds maximize VALIDATION F1 with deterministic tie-breaking. XGBoost {final['xgboost_version']} used the `{final['training_backend']}` backend under Python {final['python_version']}.

`configs/step6_final_models.yaml` and its SHA-256 gate were written before TEST evaluation. TEST was evaluated once; models and thresholds were not changed afterward.

## Primary validation and untouched TEST results

Threshold-dependent columns below use each model's frozen VALIDATION-F1 threshold.

| Model | VAL PR-AUC | TEST PR-AUC | TEST ROC-AUC | TEST log loss | TEST Brier | TEST bal. acc. | TEST F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(model_lines)}

TEST N={summary['test_rows']:,}; positives={summary['positives']:,}; negatives={summary['negatives']:,}; prevalence={summary['prevalence']:.4f}.

## Threshold-dependent TEST results

| Model | Rule | Threshold | Accuracy | Bal. acc. | Precision | Recall | F1 | Specificity | TN/FP/FN/TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(threshold_lines)}

The low VALIDATION-selected thresholds transferred poorly for Model A in particular, whereas its fixed 0.5 threshold was strong. This is reported without threshold retuning.

## Paired model comparisons

The bootstrap resampled the three scientific TEST spatial groups with replacement for 2,000 deterministic paired replicates.

| Comparison | Δ PR-AUC | 95% CI | Δ ROC-AUC | 95% CI |
|---|---:|---|---:|---|
{chr(10).join(paired_lines)}

The central C−A comparison is not materially positive. The point differences are negative for both PR-AUC and ROC-AUC. With only three TEST groups, grouped-bootstrap intervals are necessarily coarse and should not be read as precise population uncertainty.

## Robustness diagnostics

| Spatial group | N | Prevalence | A PR-AUC | B PR-AUC | C PR-AUC | A ROC | B ROC | C ROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(spatial_lines)}

The result is strongly spatially heterogeneous. Fusion exceeds tabular PR-AUC in the two low-prevalence groups (`station_09`, `station_22`) but underperforms sharply in positive-dominant `station_24`, which supplies 940/1,859 TEST rows and 852/929 positives. Model B is the strongest overall ranking model, but B−A uncertainty also spans zero.

Sensor robustness is not estimable: 1,857/1,859 TEST rows are S30-only and the remaining two are mixed, single-class controls. There are no TEST L30-only rows. Year robustness is likewise unavailable because TEST contains only 2022.

## Feature importance

Model C assigns {100*c_eo:.2f}% of total gain to the 192 EO dimensions and {100*(1-c_eo):.2f}% to approved tabular features. This shows that the booster used EO features, but feature use is not evidence of complementary generalization: observed fusion TEST ranking is worse. Individual latent dimensions are not assigned physical meaning.

## V1-v2 sensitivity evidence

No new Fmask imagery was retrieved. Existing bounded evidence shows 80.00% v1/v2 T4 eligibility agreement, 29.15% exact sequence agreement among jointly eligible rows, mean/median shared frames of 2.73/3 out of 4, and embedding cosine similarity median 0.999704 (p10 0.995671, p90 1.000000). Step 5 remains the real pixel-Fmask validation study; v1 remains the high-rigor reference.

## Limitations and interpretation

- Negative controls are plausible but unverified, limiting target semantics.
- The matched benchmark is bounded to 19,117 EO-eligible 2020+ rows and does not estimate the cost of EO eligibility against all leakage-safe rows.
- Temporal year and spatial group change together across the primary split, so 2022 generalization is jointly temporal-spatial.
- Only three TEST spatial groups make cluster uncertainty broad.
- Nearly all TEST EO stacks are S30-only; L30/mixed robustness is unresolved.
- `eo_contract_v2` uses metadata cloud QA and spectral-nodata masking rather than population pixel-Fmask qualification.
- Tiny-TL remained frozen and was not adapted to this task.

Under this exact design, frozen Prithvi embeddings alone provide competitive ranking signal (Model B), but concatenating them with tabular features hurts the primary TEST comparison. Therefore the current Prithvi fusion representation does not provide demonstrated complementary value beyond Model A.

## Figures and artifacts

- `artifacts/step6/model_benchmark/figures/test_pr_curve.png`
- `artifacts/step6/model_benchmark/figures/test_roc_curve.png`
- `artifacts/step6/model_benchmark/figures/test_pr_auc_ci.png`
- `artifacts/step6/model_benchmark/figures/test_calibration.png`
- `artifacts/step6/model_benchmark/validation_predictions.parquet`
- `artifacts/step6/model_benchmark/test_predictions.parquet`
- `artifacts/step6/model_benchmark/xgb_trials.csv`
- `artifacts/step6/model_benchmark/paired_differences.csv`
- `artifacts/step6/model_benchmark/robustness.csv`
- `artifacts/step6/model_benchmark/feature_importance.csv`
"""
    report = ROOT / output["report"]
    temporary = report.with_suffix(report.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(report)
    print(json.dumps({"report": str(report.relative_to(ROOT)), "verdict": "FUSION HURTS"}, sort_keys=True))


if __name__ == "__main__":
    main()
