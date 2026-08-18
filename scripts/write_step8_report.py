#!/usr/bin/env python3
"""Render the completed artifact-only Step 8 report."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"artifacts/step8"


def metric_table(frame: pd.DataFrame, models: list[str]) -> list[str]:
    lines=["| Model | Split | PR-AUC | ROC-AUC | Balanced accuracy | Precision | Recall | F1 | Brier |","|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in frame[frame.model.isin(models)].itertuples():
        lines.append(f"| {row.model} | {row.split} | {row.pr_auc:.6f} | {row.roc_auc:.6f} | {row.balanced_accuracy:.6f} | {row.precision:.6f} | {row.recall:.6f} | {row.f1:.6f} | {row.brier_score:.6f} |")
    return lines


def main() -> None:
    summary=json.loads((OUT/"result_summary.json").read_text()); final=yaml.safe_load((ROOT/"configs/step8_final_design.yaml").read_text())
    candidates=pd.read_csv(OUT/"stratification_candidates.csv"); metrics=pd.read_csv(OUT/"matched_model_metrics.csv")
    weighting=pd.read_csv(OUT/"uncertain_background_weighting.csv"); risk=pd.read_csv(OUT/"risk_band_analysis.csv")
    strata=pd.read_csv(OUT/"stratum_metrics.csv"); stable=strata[strata.warning.fillna("")==""]
    largest=strata[(strata.model.isin(["G1_coordinates","R1_A","R1_B","R1_L"]))].sort_values("rows",ascending=False)
    largest_name=str(largest.iloc[0].stratum); largest_rows=int(largest.iloc[0].rows)
    largest_metrics=largest[largest.stratum==largest_name].set_index("model")
    lines=["# Step 8 — Geography-controlled wildfire risk experiment","",
           "## Scope and status","",
           "This is exploratory method development on the existing 20k-derived cohort. TEST labels were already non-pristine before Step 8. No EO data were retrieved, no remaining population rows were touched, embeddings were not regenerated, and `eo_contract_v2` was unchanged.","",
           "The scientific estimand is relative discrimination between confirmed-fire and sampled-background observations after controlling baseline geography. Because controls remain plausible but unverified and matching enforces 50% prevalence, model scores are not population wildfire probabilities.","",
           "## Static/dynamic policy","",
           "Static baseline features were latitude, longitude, and sea distance. Dynamic tabular features were the seven approved calendar fields only. All weather/environmental fields remained timing-uncertain and excluded. The frozen 192-D T4 embedding was the dynamic EO representation. Full justifications are machine-readable in `static_dynamic_feature_manifest.json`.","",
           "## Label-blind stratification selection","",
           "| Method | Development strata | TRAIN pairs | VALIDATION pairs | VALIDATION coordinate PR-AUC | VALIDATION coordinate ROC-AUC |","|---|---:|---:|---:|---:|---:|"]
    for row in candidates.itertuples():lines.append(f"| {row.method} | {row.strata_train_validation} | {row.train_pairs} | {row.validation_pairs} | {row.validation_coordinate_pr_auc:.6f} | {row.validation_coordinate_roc_auc:.6f} |")
    lines += ["",f"The frozen selection was `{summary['selected_stratification']}`. It produced {summary['number_of_strata']} active matched strata and {summary['matched_pairs']:,} one-to-one pairs ({summary['matched_rows']:,} rows): {summary['split_pairs']['train']:,} TRAIN, {summary['split_pairs']['validation']:,} VALIDATION, and {summary['split_pairs']['test']:,} exploratory TEST pairs.","",
              "Matching used same stratum/year/month first, then same stratum/year/season, then same stratum/year. No cross-stratum fallback was allowed. Matching distance used standardized static features only.","",
              "## Pseudo-replication control","",
              f"Same-label 10 km/14-day components received inverse-component-size weights normalized within split and class. Effective sample sizes were TRAIN {summary['effective_sample_size']['train']:.1f}, VALIDATION {summary['effective_sample_size']['validation']:.1f}, and TEST {summary['effective_sample_size']['test']:.1f}.","",
              "## Geography diagnostics",""]
    lines += metric_table(metrics,["G1_coordinates","G2_static","G3_stratum"])
    lines += ["",f"Coordinate-only exploratory TEST ROC-AUC fell from {summary['coordinate_roc_before']:.6f} before control to {summary['coordinate_roc_after']:.6f}; static-only ROC-AUC after control was {summary['static_roc_after']:.6f}. Stratum ID was exactly chance on TEST.","",
              "## Uncertain-background weighting","",
              f"The shared validation-selected background factor was **{summary['selected_background_weight']:.2f}**; confirmed-fire weight remained 1.0. This is weighted binary classification, not formal PU learning.","",
              "| Background weight | Model | VALIDATION PR-AUC | VALIDATION ROC-AUC |","|---:|---|---:|---:|"]
    for row in weighting.itertuples():lines.append(f"| {row.background_weight:.2f} | {row.model} | {row.validation_pr_auc:.6f} | {row.validation_roc_auc:.6f} |")
    lines += ["","## Matched risk models","",
              "R1-A used only approved dynamic calendar fields; R1-B used only the frozen T4 embedding; R1-L used component-grouped OOF base predictions and two-logit logistic stacking. Raw coordinates, static features, and stratum ID never entered R1-A/B/L.",""]
    lines += metric_table(metrics,["R1_A","R1_B","R1_L"])
    lines += ["","## Location-conditional robustness","",
              f"No exploratory TEST stratum met the predeclared stability floor of N≥100 with at least 20 rows per class. The largest stratum, `{largest_name}` (N={largest_rows}), had coordinate/dynamic/Prithvi/late-fusion ROC-AUC values {largest_metrics.loc['G1_coordinates','roc_auc']:.6f}/{largest_metrics.loc['R1_A','roc_auc']:.6f}/{largest_metrics.loc['R1_B','roc_auc']:.6f}/{largest_metrics.loc['R1_L','roc_auc']:.6f}. These are directional only; all stratum estimates carry the instability warning.","",
              "## Calibration and descriptive risk bands","",
              f"Validation-only quintiles of `{summary['risk_model']}` defined the five bands. Brier scores and reliability bins are reported in `matched_model_metrics.csv` and `calibration.csv`. Scores are relative ranking measures in the matched sample.","",
              "| Band | Rows | Mean score | Observed fire fraction |","|---|---:|---:|---:|"]
    for row in risk.itertuples():lines.append(f"| {row.risk_band} | {row.rows} | {row.mean_score:.6f} | {row.observed_fire_fraction:.6f} |")
    lines += ["",f"Observed fire fraction was {'monotonic' if summary['risk_band_monotonic'] else 'not monotonic'} across the five bands. The Very High band declined relative to High, so these bands are not operationally validated categories.","",
              "## Verdict","",f"**{summary['verdict']}**","",
              "The aggregate controlled comparison removes the old coordinate shortcut and retains moderate Prithvi/late-fusion discrimination. The small 324-row matched TEST and absence of any stable-size TEST stratum make this evidence exploratory, not confirmatory.",""]
    path=ROOT/"reports/step8_geography_controlled_risk.md"; temporary=path.with_suffix(".md.tmp"); temporary.write_text("\n".join(lines)); temporary.replace(path)
    print(json.dumps({"report":str(path.relative_to(ROOT)),"stable_test_strata":int(stable.stratum.nunique()),"largest_test_stratum":largest_name,"largest_test_rows":largest_rows},sort_keys=True))


if __name__=="__main__":main()
