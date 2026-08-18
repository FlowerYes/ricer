#!/usr/bin/env python3
"""Develop and freeze Step 7 fusion methods using TRAIN/VALIDATION only."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import (  # noqa: E402
    TABULAR_FEATURES, build_preprocessor, file_sha256, load_embeddings,
    load_tabular, probability_metrics,
)


def row_hash(frame: pd.DataFrame) -> str:
    payload = "\n".join(map(str, frame.source_row_id.sort_values().astype(int))).encode()
    return hashlib.sha256(payload).hexdigest()


def xgb_trials() -> list[dict[str, Any]]:
    values = [
        (3, .03, 1, 1., 1., 0., 1.), (3, .06, 5, .8, .8, 0., 1.),
        (3, .10, 10, .8, .7, .1, 5.), (5, .03, 1, .8, 1., 0., 5.),
        (5, .06, 5, 1., .8, .1, 1.), (5, .10, 10, .8, .7, 0., 5.),
        (7, .03, 1, .8, .8, .1, 5.), (7, .06, 5, 1., .7, 0., 1.),
        (7, .10, 10, .8, 1., .1, 5.), (4, .04, 3, .9, .9, 0., 2.),
        (6, .05, 8, .9, .75, .05, 3.), (8, .03, 12, .8, .8, .1, 8.),
    ]
    return [{"n_estimators": 1500, "max_depth": d, "learning_rate": lr,
             "min_child_weight": mcw, "subsample": ss, "colsample_bytree": cs,
             "reg_alpha": a, "reg_lambda": l}
            for d, lr, mcw, ss, cs, a, l in values]


def safe_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    if len(y) < 2 or len(np.unique(y)) < 2:
        return {"pr_auc": float("nan"), "roc_auc": float("nan")}
    return {"pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p))}


def clipped_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))


def better(candidate: dict[str, Any], current: dict[str, Any] | None) -> bool:
    if current is None:
        return True
    return (candidate["validation_pr_auc"], candidate["validation_roc_auc"],
            -candidate.get("complexity", 0)) > (
            current["validation_pr_auc"], current["validation_roc_auc"],
            -current.get("complexity", 0))


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False, compression="zstd")
    else:
        frame.to_csv(temporary, index=False)
    temporary.replace(path)


def main() -> None:
    config_path = ROOT / "configs/step7_fusion_study.yaml"
    config = yaml.safe_load(config_path.read_text())
    out = config["outputs"]
    if (ROOT / out["freeze_marker"]).exists() or (ROOT / out["test_marker"]).exists():
        raise SystemExit("STOP: Step 7 is already frozen or evaluated")

    step6_config = yaml.safe_load((ROOT / config["step6_config"]).read_text())
    s6out = step6_config["outputs"]
    final6_path = ROOT / config["step6_final_models"]
    final6 = yaml.safe_load(final6_path.read_text())
    freeze6 = json.loads((ROOT / s6out["final_models_freeze"]).read_text())
    test6 = json.loads((ROOT / s6out["test_marker"]).read_text())
    if freeze6["final_models_sha256"] != file_sha256(final6_path):
        raise SystemExit("STOP: frozen Step 6 model configuration hash changed")
    if test6.get("status") != "one_time_frozen_test_evaluation_complete":
        raise SystemExit("STOP: Step 6 A/B/C results are not complete")
    if file_sha256(ROOT / config["eo_contract"]) != final6["eo_contract_sha256"]:
        raise SystemExit("STOP: eo_contract_v2 changed")

    development = pd.read_parquet(ROOT / s6out["development_cohort"])
    validation_predictions = pd.read_parquet(ROOT / s6out["validation_predictions"])
    if set(development.split) != {"train", "validation"} or set(validation_predictions.split) != {"validation"}:
        raise RuntimeError("TEST isolation failure in development inputs")
    if row_hash(development[development.split == "train"]) != final6["train_cohort_hash"]:
        raise RuntimeError("Frozen TRAIN cohort identity changed")
    if row_hash(development[development.split == "validation"]) != final6["validation_cohort_hash"]:
        raise RuntimeError("Frozen VALIDATION cohort identity changed")

    # Complementarity uses only frozen validation A/B predictions.
    valp = validation_predictions.sort_values("source_row_id").reset_index(drop=True)
    yv = valp.is_fire.to_numpy(dtype=np.int8)
    pa = valp.prob_A.to_numpy(dtype=float)
    pb = valp.prob_B.to_numpy(dtype=float)
    pred_a, pred_b = pa >= .5, pb >= .5
    disagree = pred_a != pred_b
    a_correct, b_correct = pred_a == yv, pred_b == yv
    disagreement_metrics = {
        "A": safe_metrics(yv[disagree], pa[disagree]),
        "B": safe_metrics(yv[disagree], pb[disagree]),
    }
    complementarity = {
        "rows": len(valp), "probability_pearson_correlation": float(np.corrcoef(pa, pb)[0, 1]),
        "probability_spearman_correlation": float(pd.Series(pa).corr(pd.Series(pb), method="spearman")),
        "prediction_threshold": 0.5, "prediction_disagreement_count": int(disagree.sum()),
        "prediction_disagreement_rate": float(disagree.mean()),
        "A_correct_B_wrong": int((a_correct & ~b_correct).sum()),
        "B_correct_A_wrong": int((b_correct & ~a_correct).sum()),
        "both_correct": int((a_correct & b_correct).sum()),
        "both_wrong": int((~a_correct & ~b_correct).sum()),
        "disagreement_subset": disagreement_metrics,
        "better_on_disagreements_by_pr_auc": "A" if disagreement_metrics["A"]["pr_auc"] > disagreement_metrics["B"]["pr_auc"] else "B",
        "test_rows_read": False,
    }
    atomic_json(ROOT / out["complementarity"], complementarity)
    write_frame(valp.loc[disagree].copy(), ROOT / out["disagreement_rows"])

    confidence = np.abs(pb - .5)
    confidence_bin = pd.qcut(confidence, 10, labels=False, duplicates="drop")
    deciles = []
    for decile in sorted(pd.unique(confidence_bin)):
        chosen = np.asarray(confidence_bin == decile)
        metrics = safe_metrics(yv[chosen], pb[chosen])
        deciles.append({"confidence_decile": int(decile) + 1, "rows": int(chosen.sum()),
                        "mean_abs_distance_from_0_5": float(confidence[chosen].mean()),
                        "mean_probability": float(pb[chosen].mean()),
                        "error_rate_at_0_5": float((pred_b[chosen] != yv[chosen]).mean()), **metrics})
    write_frame(pd.DataFrame(deciles), ROOT / out["confidence_deciles"])

    tabular = load_tabular(ROOT / step6_config["source_parquet"], development.source_row_id)
    embeddings = load_embeddings(ROOT / step6_config["bounded_embeddings"], development.source_row_id)
    development = development.drop(columns=[c for c in TABULAR_FEATURES if c in development.columns])
    development = development.merge(tabular, on="source_row_id", validate="one_to_one")
    development = development.merge(embeddings, on="source_row_id", validate="one_to_one")
    train = development[development.split == "train"].sort_values("source_row_id").reset_index(drop=True)
    valid = development[development.split == "validation"].sort_values("source_row_id").reset_index(drop=True)
    if valid.source_row_id.tolist() != valp.source_row_id.tolist():
        raise RuntimeError("Validation prediction row mapping changed")
    yt = train.is_fire.to_numpy(dtype=np.int8)
    xv_eo = np.stack(valid.embedding).astype(np.float32)
    xt_eo = np.stack(train.embedding).astype(np.float32)
    seed = int(config["random_seed"])
    backend = {"tree_method": "hist", "device": final6["models"]["A"]["hyperparameters"].get("device", "cpu")}

    # C2 OOF base predictions: 5 stratified spatial-group folds, TRAIN only.
    splitter = StratifiedGroupKFold(n_splits=int(config["development"]["oof_folds"]), shuffle=True, random_state=seed)
    oof_a = np.full(len(train), np.nan, dtype=float)
    oof_b = np.full(len(train), np.nan, dtype=float)
    fold_index = np.full(len(train), -1, dtype=np.int8)
    eo_names = [f"prithvi_{i:03d}" for i in range(192)]
    for fold, (fit_idx, hold_idx) in enumerate(splitter.split(train, yt, groups=train.spatial_group.astype(str))):
        fold_index[hold_idx] = fold
        prep = build_preprocessor()
        xfit_a = np.asarray(prep.fit_transform(train.loc[fit_idx, list(TABULAR_FEATURES)]), dtype=np.float32)
        xhold_a = np.asarray(prep.transform(train.loc[hold_idx, list(TABULAR_FEATURES)]), dtype=np.float32)
        for model, xfit, xhold, names, target in [
            ("A", xfit_a, xhold_a, list(prep.get_feature_names_out()), oof_a),
            ("B", xt_eo[fit_idx], xt_eo[hold_idx], eo_names, oof_b),
        ]:
            params = dict(final6["models"][model]["hyperparameters"])
            params["scale_pos_weight"] = float((yt[fit_idx] == 0).sum() / (yt[fit_idx] == 1).sum())
            params["seed"] = seed + fold
            booster = xgb.train(params, xgb.DMatrix(xfit, label=yt[fit_idx], feature_names=names),
                                num_boost_round=int(final6["models"][model]["best_iteration"]) + 1,
                                verbose_eval=False)
            target[hold_idx] = booster.predict(xgb.DMatrix(xhold, feature_names=names))
    if not np.isfinite(oof_a).all() or not np.isfinite(oof_b).all() or (fold_index < 0).any():
        raise RuntimeError("OOF generation did not cover TRAIN exactly once")
    oof = train[["source_row_id", "is_fire", "spatial_group"]].copy()
    oof["fold"] = fold_index; oof["p_tab"] = oof_a; oof["p_eo"] = oof_b
    write_frame(oof, ROOT / out["oof_predictions"])

    # C2 logit stacking.
    xmeta_t = np.column_stack([clipped_logit(oof_a), clipped_logit(oof_b)])
    xmeta_v = np.column_stack([clipped_logit(pa), clipped_logit(pb)])
    c2_rows, c2_best = [], None
    for c in config["development"]["stacking_c_grid"]:
        meta = LogisticRegression(C=float(c), solver="lbfgs", max_iter=5000, random_state=seed)
        meta.fit(xmeta_t, yt)
        probability = meta.predict_proba(xmeta_v)[:, 1]
        metrics = probability_metrics(yv, probability)
        row = {"C": float(c), "validation_pr_auc": metrics["pr_auc"],
               "validation_roc_auc": metrics["roc_auc"], "complexity": float(c), "probability": probability, "model": meta}
        c2_rows.append({k: v for k, v in row.items() if k not in {"probability", "model"}})
        if better(row, c2_best): c2_best = row
    assert c2_best is not None

    # C3 fixed-grid weighted blend.
    c3_rows, c3_best = [], None
    for alpha in config["development"]["blend_alpha_grid"]:
        probability = float(alpha) * pb + (1 - float(alpha)) * pa
        metrics = probability_metrics(yv, probability)
        row = {"alpha": float(alpha), "validation_pr_auc": metrics["pr_auc"],
               "validation_roc_auc": metrics["roc_auc"], "complexity": abs(float(alpha) - .5), "probability": probability}
        c3_rows.append({k: v for k, v in row.items() if k != "probability"})
        if better(row, c3_best): c3_best = row
    assert c3_best is not None

    # C4 transparent B-primary cascade.
    c4_rows, c4_best = [], None
    for mode in config["development"]["cascade_modes"]:
        for width in config["development"]["cascade_width_grid"]:
            routed = np.abs(pb - .5) <= float(width)
            probability = pb.copy()
            probability[routed] = pa[routed] if mode == "use_A" else (pa[routed] + pb[routed]) / 2
            metrics = probability_metrics(yv, probability)
            row = {"mode": mode, "width": float(width), "routing_fraction": float(routed.mean()),
                   "validation_pr_auc": metrics["pr_auc"], "validation_roc_auc": metrics["roc_auc"],
                   "complexity": float(routed.mean()), "probability": probability}
            c4_rows.append({k: v for k, v in row.items() if k != "probability"})
            if better(row, c4_best): c4_best = row
    assert c4_best is not None

    # C5 TRAIN-only PCA + same 12-trial XGBoost budget per dimension.
    prep6 = joblib.load(ROOT / final6["preprocessor_path"])
    xt_tab = np.asarray(prep6.transform(train[list(TABULAR_FEATURES)]), dtype=np.float32)
    xv_tab = np.asarray(prep6.transform(valid[list(TABULAR_FEATURES)]), dtype=np.float32)
    tab_names = list(final6["tabular_transformed_features"])
    c5_rows, c5_best = [], None
    models_dir = ROOT / out["c5_model"].rsplit("/", 1)[0]
    models_dir.mkdir(parents=True, exist_ok=True)
    scale = float((yt == 0).sum() / (yt == 1).sum())
    for dimension in config["development"]["pca_dimensions"]:
        pca = PCA(n_components=int(dimension), svd_solver="randomized", random_state=seed)
        zt = pca.fit_transform(xt_eo).astype(np.float32)
        zv = pca.transform(xv_eo).astype(np.float32)
        names = tab_names + [f"pca_{i:02d}" for i in range(int(dimension))]
        dtrain = xgb.DMatrix(np.concatenate([xt_tab, zt], axis=1), label=yt, feature_names=names)
        dvalid = xgb.DMatrix(np.concatenate([xv_tab, zv], axis=1), label=yv, feature_names=names)
        for trial_index, search in enumerate(xgb_trials()):
            params = {"objective": "binary:logistic", "eval_metric": ["logloss", "aucpr"],
                      "seed": seed, "scale_pos_weight": scale, **backend,
                      **{k: v for k, v in search.items() if k != "n_estimators"}}
            booster = xgb.train(params, dtrain, num_boost_round=int(search["n_estimators"]),
                                evals=[(dtrain, "train"), (dvalid, "validation")],
                                early_stopping_rounds=int(config["development"]["early_stopping_rounds"]), verbose_eval=False)
            probability = booster.predict(dvalid, iteration_range=(0, int(booster.best_iteration) + 1))
            metrics = probability_metrics(yv, probability)
            row = {"dimension": int(dimension), "trial": trial_index, **search,
                   "best_iteration": int(booster.best_iteration), "validation_pr_auc": metrics["pr_auc"],
                   "validation_roc_auc": metrics["roc_auc"], "complexity": int(dimension),
                   "probability": probability, "model": booster, "pca": pca, "feature_names": names,
                   "hyperparameters": params}
            c5_rows.append({k: v for k, v in row.items() if k not in {"probability", "model", "pca", "feature_names", "hyperparameters"}})
            if better(row, c5_best): c5_best = row
    assert c5_best is not None

    joblib.dump(c2_best["model"], ROOT / out["c2_model"])
    joblib.dump(c5_best["pca"], ROOT / out["c5_pca"])
    c5_best["model"].save_model(ROOT / out["c5_model"])
    for rows, key in [(c2_rows, "c2_trials"), (c3_rows, "c3_trials"), (c4_rows, "c4_trials"), (c5_rows, "c5_trials")]:
        write_frame(pd.DataFrame(rows), ROOT / out[key])

    probabilities = {"C2": c2_best["probability"], "C3": c3_best["probability"],
                     "C4": c4_best["probability"], "C5": c5_best["probability"]}
    prediction = valp[["source_row_id", "is_fire", "split", "year", "spatial_group", "sensor_composition", "prob_A", "prob_B", "prob_C"]].copy()
    metric_rows = []
    for name in ["A", "B", "C1"]:
        p = prediction["prob_C" if name == "C1" else f"prob_{name}"].to_numpy()
        metric_rows.append({"model": name, **probability_metrics(yv, p)})
    for name, p in probabilities.items():
        prediction[f"prob_{name}"] = p
        metric_rows.append({"model": name, **probability_metrics(yv, p)})
    write_frame(prediction, ROOT / out["validation_predictions"])
    write_frame(pd.DataFrame(metric_rows), ROOT / out["validation_metrics"])

    candidates = {name: next(row for row in metric_rows if row["model"] == name) for name in ["C2", "C3", "C4", "C5"]}
    selected = max(candidates, key=lambda name: (candidates[name]["pr_auc"], candidates[name]["roc_auc"], -int(name[1:])))
    final = {
        "status": "frozen_before_step7_test_evaluation", "created_from_test_performance": False,
        "test_rows_read_during_development": False, "selection_metric": "validation average precision",
        "random_seed": seed, "python_version": platform.python_version(), "xgboost_version": xgb.__version__,
        "step7_config_sha256": file_sha256(config_path), "step6_final_models_sha256": file_sha256(final6_path),
        "eo_contract_version": 2, "eo_contract_sha256": final6["eo_contract_sha256"],
        "train_cohort_hash": final6["train_cohort_hash"], "validation_cohort_hash": final6["validation_cohort_hash"],
        "test_cohort_hash": final6["test_cohort_hash"], "selected_method": selected,
        "validation_metrics": candidates,
        "methods": {
            "C1": {"status": "unchanged_negative_baseline", "source": "Step 6 Model C"},
            "C2": {"inputs": ["logit(p_tab)", "logit(p_eo)"], "C": c2_best["C"],
                   "coefficients": c2_best["model"].coef_.ravel().tolist(), "intercept": c2_best["model"].intercept_.tolist(),
                   "model_path": out["c2_model"], "model_sha256": file_sha256(ROOT / out["c2_model"])},
            "C3": {"formula": "alpha*p_eo + (1-alpha)*p_tab", "alpha": c3_best["alpha"]},
            "C4": {"primary": "B", "mode": c4_best["mode"], "uncertainty_half_width": c4_best["width"],
                   "validation_routing_fraction": c4_best["routing_fraction"]},
            "C5": {"pca_fit_scope": "matched TRAIN only", "dimension": c5_best["dimension"],
                   "trial": c5_best["trial"], "feature_names": c5_best["feature_names"],
                   "hyperparameters": c5_best["hyperparameters"], "best_iteration": c5_best["best_iteration"],
                   "pca_path": out["c5_pca"], "pca_sha256": file_sha256(ROOT / out["c5_pca"]),
                   "model_path": out["c5_model"], "model_sha256": file_sha256(ROOT / out["c5_model"])},
        },
    }
    final_path = ROOT / out["final_fusion"]
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = final_path.with_suffix(final_path.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(final, sort_keys=False)); temporary.replace(final_path)
    atomic_json(ROOT / out["freeze_marker"], {"status": "frozen_before_step7_test_evaluation",
                "final_fusion_sha256": file_sha256(final_path), "test_evaluated": False,
                "created_from_test_performance": False})
    print(json.dumps({"status": "frozen", "selected_method": selected,
                      "validation_pr_auc": {r["model"]: r["pr_auc"] for r in metric_rows},
                      "test_rows_read": False}, sort_keys=True))


if __name__ == "__main__":
    main()
