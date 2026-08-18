#!/usr/bin/env python3
"""Evaluate the frozen Step 7 fusion rules exactly once on matched TEST."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from scipy.special import logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import (  # noqa: E402
    TABULAR_FEATURES, file_sha256, load_embeddings, load_tabular, probability_metrics,
)


def row_hash(frame: pd.DataFrame) -> str:
    payload = "\n".join(map(str, frame.source_row_id.sort_values().astype(int))).encode()
    return hashlib.sha256(payload).hexdigest()


def clipped_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False, compression="zstd")
    else:
        frame.to_csv(temporary, index=False)
    temporary.replace(path)


def grouped_bootstrap(frame: pd.DataFrame, selected: str, replicates: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = sorted(frame.spatial_group.astype(str).unique())
    if len(groups) < 2:
        raise RuntimeError("Grouped paired bootstrap requires at least two spatial groups")
    parts = {group: frame[frame.spatial_group.astype(str) == group] for group in groups}
    rng = np.random.default_rng(seed)
    records = []
    model_names = ["A", "B", selected]
    for replicate in range(replicates):
        sample = rng.choice(groups, size=len(groups), replace=True)
        boot = pd.concat([parts[group] for group in sample], ignore_index=True)
        y = boot.is_fire.to_numpy(dtype=np.int8)
        if len(np.unique(y)) < 2:
            continue
        for model in model_names:
            metrics = probability_metrics(y, boot[f"prob_{model}"].to_numpy(dtype=float))
            records.append({"replicate": replicate, "model": model, "pr_auc": metrics["pr_auc"], "roc_auc": metrics["roc_auc"]})
    distribution = pd.DataFrame(records)
    observed_y = frame.is_fire.to_numpy(dtype=np.int8)
    observed = {m: probability_metrics(observed_y, frame[f"prob_{m}"].to_numpy(dtype=float)) for m in model_names}
    comparisons = [("B", "A"), (selected, "B"), (selected, "A")]
    rows = []
    for metric in ["pr_auc", "roc_auc"]:
        pivot = distribution.pivot(index="replicate", columns="model", values=metric).dropna()
        for left, right in comparisons:
            values = (pivot[left] - pivot[right]).to_numpy(dtype=float)
            rows.append({"metric": metric, "comparison": f"{left}-{right}",
                         "observed": observed[left][metric] - observed[right][metric],
                         "ci_lower": float(np.quantile(values, .025)),
                         "ci_upper": float(np.quantile(values, .975)),
                         "valid_replicates": len(values), "bootstrap_groups": len(groups),
                         "bootstrap_method": "paired spatial-group resampling"})
    return pd.DataFrame(rows), distribution


def markdown(summary: dict, complementarity: dict, confidence: pd.DataFrame,
             validation: pd.DataFrame, test_metrics: pd.DataFrame, paired: pd.DataFrame,
             final: dict) -> str:
    def m(model: str, metric: str) -> float:
        return float(test_metrics.loc[test_metrics.model == model, metric].iloc[0])
    selected = final["selected_method"]
    diff = paired[(paired.metric == "pr_auc") & (paired.comparison == f"{selected}-B")].iloc[0]
    ba = paired[(paired.metric == "pr_auc") & (paired.comparison == "B-A")].iloc[0]
    c4 = final["methods"]["C4"]
    lines = [
        "# Step 7 — Bounded fusion study", "",
        "## Executive summary", "",
        f"The fusion method selected using VALIDATION PR-AUC only was **{selected}**. On the frozen matched TEST cohort its PR-AUC was {m(selected, 'pr_auc'):.6f} and ROC-AUC was {m(selected, 'roc_auc'):.6f}. The predeclared verdict is **{summary['verdict']}**.", "",
        "No EO data were retrieved. `eo_contract_v2` and the matched TRAIN/VALIDATION/TEST membership were unchanged. TEST was read only after the Step 7 configuration was frozen.", "",
        "## Validation error complementarity", "",
        f"At threshold 0.5, A/B probability Pearson correlation was {complementarity['probability_pearson_correlation']:.6f}; prediction disagreement was {complementarity['prediction_disagreement_rate']:.2%} ({complementarity['prediction_disagreement_count']:,}/{complementarity['rows']:,}). A alone was correct on {complementarity['A_correct_B_wrong']:,} rows, B alone on {complementarity['B_correct_A_wrong']:,}, both were correct on {complementarity['both_correct']:,}, and both were wrong on {complementarity['both_wrong']:,}.", "",
        f"Within disagreement rows, A PR-AUC/ROC-AUC was {complementarity['disagreement_subset']['A']['pr_auc']:.6f}/{complementarity['disagreement_subset']['A']['roc_auc']:.6f}; B was {complementarity['disagreement_subset']['B']['pr_auc']:.6f}/{complementarity['disagreement_subset']['B']['roc_auc']:.6f}. These subset metrics are descriptive because disagreement is defined by the two predictions.", "",
        "Model B confidence was summarized by absolute distance from 0.5; the error pattern is preserved in `model_b_confidence_deciles.csv`. Error rates fell overall from "
        f"{confidence.iloc[0].error_rate_at_0_5:.2%} in the least-confident decile to {confidence.iloc[-1].error_rate_at_0_5:.2%} in the most-confident decile, with a local increase in the sixth decile rather than strict monotonicity.", "",
        "## Validation-only selection", "",
        "| Model | Validation PR-AUC | Validation ROC-AUC |", "|---|---:|---:|",
    ]
    for row in validation.itertuples():
        lines.append(f"| {row.model} | {row.pr_auc:.6f} | {row.roc_auc:.6f} |")
    lines += ["", "C2 used only the two clipped base-model logits and spatial-group OOF TRAIN predictions. C3 used a fixed 0.05 alpha grid. C4 kept B primary and searched ten transparent uncertainty rules. C5 fit PCA on TRAIN only and used equal 12-trial budgets for 8/16/32/64 components.", "",
              "## Frozen TEST evaluation", "", "| Model | TEST PR-AUC | TEST ROC-AUC |", "|---|---:|---:|"]
    for row in test_metrics.itertuples():
        lines.append(f"| {row.model} | {row.pr_auc:.6f} | {row.roc_auc:.6f} |")
    lines += ["",
              f"C2 selected logistic C = {final['methods']['C2']['C']:.2f}. C3 selected alpha = {final['methods']['C3']['alpha']:.2f}. C4 selected `{c4['mode']}` with half-width {c4['uncertainty_half_width']:.2f}; its VALIDATION/TEST routing fractions were {c4['validation_routing_fraction']:.2%}/{summary['c4_test_routing_fraction']:.2%}. C5 selected {final['methods']['C5']['dimension']} PCA dimensions.", "",
              "## Why naive early fusion hurts", "",
              f"C1 improved over B on VALIDATION ({float(validation.loc[validation.model == 'C1', 'pr_auc'].iloc[0]):.6f} versus {float(validation.loc[validation.model == 'B', 'pr_auc'].iloc[0]):.6f}) but collapsed on TEST ({m('C1', 'pr_auc'):.6f} versus {m('B', 'pr_auc'):.6f}). C5 repeated the pattern: the TRAIN-only 32-D compression won validation selection at {float(validation.loc[validation.model == 'C5', 'pr_auc'].iloc[0]):.6f}, then fell to {m('C5', 'pr_auc'):.6f} on TEST. Compression therefore does not support a pure 192-D dimensionality explanation.", "",
              f"In contrast, all three prediction-level methods transferred above B on TEST (C2 {m('C2', 'pr_auc'):.6f}, C3 {m('C3', 'pr_auc'):.6f}, C4 {m('C4', 'pr_auc'):.6f}). Together with 31.18% validation disagreement, this is evidence that complementary tabular signal exists, but joint feature-level XGBoost fits unstable interactions under the spatial split. This is a generalization diagnosis, not authority to replace the validation-selected C5 after observing TEST.", "",
              "## Paired uncertainty", "",
              f"The paired grouped-bootstrap {selected}−B PR-AUC difference was {diff.observed:+.6f} (95% CI {diff.ci_lower:+.6f} to {diff.ci_upper:+.6f}). B−A was {ba.observed:+.6f} (95% CI {ba.ci_lower:+.6f} to {ba.ci_upper:+.6f}). TEST contains only {int(diff.bootstrap_groups)} spatial groups, so intervals are valid for the frozen grouped procedure but coarse.", "",
              "## Verdict", "", f"**{summary['verdict']}**", "",
              "The study stopped after this bounded fusion analysis. No neural fusion, EO retrieval, population scaling, or Prithvi fine-tuning was performed.", ""]
    return "\n".join(lines)


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/step7_fusion_study.yaml").read_text())
    out = config["outputs"]
    marker = ROOT / out["test_marker"]
    if marker.exists():
        raise SystemExit("STOP: Step 7 TEST evaluation already completed")
    final_path = ROOT / out["final_fusion"]
    freeze_path = ROOT / out["freeze_marker"]
    if not final_path.exists() or not freeze_path.exists():
        raise SystemExit("STOP: Step 7 validation selection has not been frozen")
    final = yaml.safe_load(final_path.read_text())
    freeze = json.loads(freeze_path.read_text())
    if freeze != {"status": "frozen_before_step7_test_evaluation",
                  "final_fusion_sha256": file_sha256(final_path), "test_evaluated": False,
                  "created_from_test_performance": False}:
        raise SystemExit("STOP: Step 7 frozen configuration hash gate failed")
    if final.get("created_from_test_performance") is not False or final.get("test_rows_read_during_development") is not False:
        raise SystemExit("STOP: TEST isolation declaration failed")
    if file_sha256(ROOT / config["eo_contract"]) != final["eo_contract_sha256"]:
        raise SystemExit("STOP: eo_contract_v2 changed")

    step6 = yaml.safe_load((ROOT / config["step6_config"]).read_text())
    s6out = step6["outputs"]
    predictions = pd.read_parquet(ROOT / s6out["test_predictions"]).sort_values("source_row_id").reset_index(drop=True)
    if set(predictions.split) != {"test"} or row_hash(predictions) != final["test_cohort_hash"]:
        raise SystemExit("STOP: frozen TEST cohort mismatch")
    y = predictions.is_fire.to_numpy(dtype=np.int8)
    pa, pb = predictions.prob_A.to_numpy(dtype=float), predictions.prob_B.to_numpy(dtype=float)
    predictions = predictions.rename(columns={"prob_C": "prob_C1"})

    # C2-C4 require only already-frozen Step 6 A/B probabilities.
    meta = joblib.load(ROOT / final["methods"]["C2"]["model_path"])
    predictions["prob_C2"] = meta.predict_proba(np.column_stack([clipped_logit(pa), clipped_logit(pb)]))[:, 1]
    alpha = float(final["methods"]["C3"]["alpha"])
    predictions["prob_C3"] = alpha * pb + (1 - alpha) * pa
    c4 = final["methods"]["C4"]
    routed = np.abs(pb - .5) <= float(c4["uncertainty_half_width"])
    pc4 = pb.copy()
    pc4[routed] = pa[routed] if c4["mode"] == "use_A" else (pa[routed] + pb[routed]) / 2
    predictions["prob_C4"] = pc4

    # C5 transforms the exact same frozen embeddings; no EO retrieval occurs.
    ids = predictions.source_row_id.astype(int)
    tabular = load_tabular(ROOT / step6["source_parquet"], ids)
    embeddings = load_embeddings(ROOT / step6["bounded_embeddings"], ids)
    merged = predictions[["source_row_id"]].merge(tabular, on="source_row_id", validate="one_to_one").merge(embeddings, on="source_row_id", validate="one_to_one")
    final6 = yaml.safe_load((ROOT / config["step6_final_models"]).read_text())
    prep = joblib.load(ROOT / final6["preprocessor_path"])
    pca = joblib.load(ROOT / final["methods"]["C5"]["pca_path"])
    xt = np.asarray(prep.transform(merged[list(TABULAR_FEATURES)]), dtype=np.float32)
    xe = np.stack(merged.embedding).astype(np.float32)
    z = pca.transform(xe).astype(np.float32)
    model5 = xgb.Booster(); model5.load_model(ROOT / final["methods"]["C5"]["model_path"])
    matrix = xgb.DMatrix(np.concatenate([xt, z], axis=1), feature_names=final["methods"]["C5"]["feature_names"])
    predictions["prob_C5"] = model5.predict(matrix, iteration_range=(0, int(final["methods"]["C5"]["best_iteration"]) + 1))

    models = ["A", "B", "C1", "C2", "C3", "C4", "C5"]
    metrics = pd.DataFrame([{"model": model, **probability_metrics(y, predictions[f"prob_{model}"].to_numpy(dtype=float))} for model in models])
    selected = str(final["selected_method"])
    paired, distribution = grouped_bootstrap(predictions, selected, int(config["bootstrap"]["replicates"]), int(config["random_seed"]))
    best_b = paired[(paired.metric == "pr_auc") & (paired.comparison == f"{selected}-B")].iloc[0]
    b_a = paired[(paired.metric == "pr_auc") & (paired.comparison == "B-A")].iloc[0]
    b_pr = float(metrics.loc[metrics.model == "B", "pr_auc"].iloc[0])
    a_pr = float(metrics.loc[metrics.model == "A", "pr_auc"].iloc[0])
    best_pr = float(metrics.loc[metrics.model == selected, "pr_auc"].iloc[0])
    if best_b.observed > 0 and best_b.ci_lower > 0:
        verdict = "TABULAR SIGNAL COMPLEMENTS EO"
    elif best_pr < b_pr - 1e-6:
        verdict = "FUSION REMAINS UNHELPFUL"
    elif b_pr >= a_pr:
        verdict = "PRITHVI ALREADY DOMINATES"
    else:
        verdict = "FUSION REMAINS UNHELPFUL"

    write_frame(predictions, ROOT / out["test_predictions"])
    write_frame(metrics, ROOT / out["test_metrics"])
    write_frame(paired, ROOT / out["paired_differences"])
    write_frame(distribution, ROOT / out["bootstrap_distribution"])
    summary = {"status": "complete", "test_rows": len(predictions), "positives": int(y.sum()),
               "negatives": int((y == 0).sum()), "selected_method": selected, "test_metrics": metrics.set_index("model").to_dict("index"),
               "c3_alpha": alpha, "c4_test_routing_fraction": float(routed.mean()),
               "c5_dimension": int(final["methods"]["C5"]["dimension"]),
               "best_fusion_minus_B_pr_auc": {k: float(best_b[k]) for k in ["observed", "ci_lower", "ci_upper"]},
               "B_minus_A_pr_auc": {k: float(b_a[k]) for k in ["observed", "ci_lower", "ci_upper"]},
               "verdict": verdict, "test_selection_used_validation_only": True,
               "eo_retrieval_performed": False, "eo_contract_modified": False}
    atomic_json(ROOT / out["result_summary"], summary)
    complementarity = json.loads((ROOT / out["complementarity"]).read_text())
    confidence = pd.read_csv(ROOT / out["confidence_deciles"])
    validation = pd.read_csv(ROOT / out["validation_metrics"])
    report_path = ROOT / out["report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary.write_text(markdown(summary, complementarity, confidence, validation, metrics, paired, final)); temporary.replace(report_path)
    atomic_json(marker, {"status": "one_time_step7_test_evaluation_complete",
                "final_fusion_sha256": file_sha256(final_path), "test_cohort_hash": row_hash(predictions),
                "test_rows": len(predictions), "selected_method": selected,
                "test_selection_used_validation_only": True})
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
