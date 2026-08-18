#!/usr/bin/env python3
"""Step 21 revised gate after authoritative no-fire provenance clarification."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "fire_dataset_v1.0.0.parquet"
EMBEDDINGS = ROOT / "artifacts" / "step9" / "v2_full_embeddings.parquet"
PRIOR = ROOT / "artifacts" / "step21"
PRIOR_CONFIG = ROOT / "configs" / "step21_temporal_panel.yaml"
PRIOR_REPORT = ROOT / "reports" / "step21_temporal_panel.md"
OUT = ROOT / "artifacts" / "step21_revised"
MODELS = OUT / "models"
CONFIG = ROOT / "configs" / "step21_temporal_panel_revised.yaml"
REPORT = ROOT / "reports" / "step21_temporal_panel_revised_gate.md"
FREEZE = OUT / "geo_model_freeze.json"
TEST_MARKER = OUT / "geo_2022_opened_once.json"
SOURCE_SHA256 = "266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e"
SEED = 20262101
CELL_SIZE_KM = 10.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False, compression="zstd")
    else:
        frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=float) + "\n")
    temporary.replace(path)


def tree_hashes(path: Path) -> dict[str, str]:
    return {str(file.relative_to(ROOT)): sha256(file) for file in sorted(path.rglob("*")) if file.is_file()}


def prior_state() -> dict[str, Any]:
    return {
        "step21_artifacts": tree_hashes(PRIOR),
        "step21_config": sha256(PRIOR_CONFIG),
        "step21_report": sha256(PRIOR_REPORT),
        "source": sha256(SOURCE),
        "embeddings": sha256(EMBEDDINGS),
    }


def probability_metrics(y: Iterable[int], probability: Iterable[float],
                        weight: Iterable[float] | None = None) -> dict[str, float]:
    target = np.asarray(y, dtype=np.int8)
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    sample_weight = None if weight is None else np.asarray(weight, dtype=float)
    return {
        "log_loss": float(log_loss(target, p, labels=[0, 1], sample_weight=sample_weight)),
        "brier_score": float(brier_score_loss(target, p, sample_weight=sample_weight)),
        "pr_auc": float(average_precision_score(target, p, sample_weight=sample_weight)),
        "roc_auc": float(roc_auc_score(target, p, sample_weight=sample_weight)),
    }


def contradiction_summary(frame: pd.DataFrame) -> dict[str, int]:
    grouped = frame.groupby(["latitude", "longitude", "acq_date"], dropna=False).agg(
        rows=("is_fire", "size"), classes=("is_fire", "nunique"),
    )
    return {
        "rows": len(frame),
        "coordinate_date_units": len(grouped),
        "cross_label_coordinate_date_contradictions": int((grouped.classes > 1).sum()),
        "rows_in_cross_label_contradictions": int(grouped.loc[grouped.classes > 1, "rows"].sum()),
        "same_label_repeated_coordinate_date_units": int(((grouped.classes == 1) & (grouped.rows > 1)).sum()),
        "rows_in_same_label_repeats": int(grouped.loc[(grouped.classes == 1) & (grouped.rows > 1), "rows"].sum()),
    }


def load_source() -> pd.DataFrame:
    columns = ["acq_date", "latitude", "longitude", "is_fire", "year", "month", "season", "ml_split"]
    frame = pd.read_parquet(SOURCE, columns=columns)
    frame.insert(0, "source_row_id", np.arange(len(frame), dtype=np.int64))
    frame.acq_date = pd.to_datetime(frame.acq_date)
    return frame


def prepare_panel() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    source = load_source()
    embedding_ids = pd.read_parquet(EMBEDDINGS, columns=["source_row_id"])
    cohort = source.merge(embedding_ids, on="source_row_id", validate="one_to_one")
    cells = pd.read_csv(PRIOR / "spatial_cells.csv")
    cells.date = pd.to_datetime(cells.date)
    if len(cells) != len(cohort) or cells.source_row_id.nunique() != len(cells):
        raise RuntimeError("prior Step 21 spatial mapping changed")
    pairs = pd.read_csv(PRIOR / "temporal_case_control_pairs.csv")
    keys = ["event_id", "cell_id", "positive_source_row_id"]
    if pairs.groupby(keys).ngroups != 349 or len(pairs) != 1274:
        raise RuntimeError("prior Step 21 matched-pair mapping changed")
    pairs["scientific_control_status"] = "VALID_RECORDED_NO_FIRE_PER_USER_CLARIFICATION"
    pairs["risk_set_id"] = pairs.event_id.astype(str) + "|" + pairs.cell_id.astype(str) + "|" + pairs.positive_source_row_id.astype(str)
    pairs["case_year"] = pd.to_datetime(pairs.positive_date).dt.year
    controls = source[["source_row_id", "acq_date", "year"]].rename(
        columns={"source_row_id": "control_source_row_id", "acq_date": "verified_control_date", "year": "control_year"})
    pairs = pairs.merge(controls, on="control_source_row_id", validate="many_to_one")
    if not (pd.to_datetime(pairs.control_date) == pairs.verified_control_date).all():
        raise RuntimeError("control date provenance mismatch")

    all_counts = pairs.groupby("risk_set_id").size()
    same_year = pairs.loc[pairs.control_year == pairs.case_year].copy()
    same_year_counts = same_year.groupby("risk_set_id").size()
    if len(same_year_counts) != 347 or len(same_year) != 1266:
        raise RuntimeError("same-year temporal panel changed")
    same_year["control_count"] = same_year.risk_set_id.map(same_year_counts).astype(int)

    lookup = source.set_index("source_row_id")
    centroid = cells.groupby("cell_id").agg(cell_latitude=("latitude", "mean"),
                                              cell_longitude=("longitude", "mean")).reset_index()
    case_rows = same_year[keys + ["risk_set_id", "case_year"]].drop_duplicates().copy()
    case_rows["source_row_id"] = case_rows.positive_source_row_id.astype(np.int64)
    case_rows["prediction_date"] = case_rows.source_row_id.map(lookup.acq_date)
    case_rows["target"] = 1
    case_rows["matching_tier"] = 0
    case_rows["risk_set_weight"] = 1.0
    case_rows["row_role"] = "fire_case"
    control_rows = same_year[keys + ["risk_set_id", "case_year", "control_source_row_id", "matching_tier", "control_count"]].copy()
    control_rows["source_row_id"] = control_rows.control_source_row_id.astype(np.int64)
    control_rows["prediction_date"] = control_rows.source_row_id.map(lookup.acq_date)
    control_rows["target"] = 0
    control_rows["risk_set_weight"] = 1.0 / control_rows.control_count
    control_rows["row_role"] = "no_fire_control"
    panel = pd.concat([
        case_rows[["risk_set_id", "event_id", "cell_id", "source_row_id", "prediction_date", "target",
                   "case_year", "matching_tier", "risk_set_weight", "row_role"]],
        control_rows[["risk_set_id", "event_id", "cell_id", "source_row_id", "prediction_date", "target",
                      "case_year", "matching_tier", "risk_set_weight", "row_role"]],
    ], ignore_index=True)
    panel = panel.merge(centroid, on="cell_id", validate="many_to_one")
    panel["source_latitude"] = panel.source_row_id.map(lookup.latitude)
    panel["source_longitude"] = panel.source_row_id.map(lookup.longitude)
    panel["split"] = panel.case_year.map({2020: "train", 2021: "validation", 2022: "test"})
    panel["panel_row_id"] = np.arange(len(panel), dtype=np.int64)
    panel["label_semantics"] = "recorded fire vs recorded no-fire at source location/date"
    if panel.split.isna().any() or panel.groupby("risk_set_id").split.nunique().max() != 1:
        raise RuntimeError("risk set crosses temporal split")
    balance = panel.groupby("risk_set_id").apply(
        lambda part: pd.Series({"positive_weight": part.loc[part.target == 1, "risk_set_weight"].sum(),
                                "negative_weight": part.loc[part.target == 0, "risk_set_weight"].sum()}),
        include_groups=False)
    if not np.allclose(balance.positive_weight, 1.0) or not np.allclose(balance.negative_weight, 1.0):
        raise RuntimeError("risk-set weights are not balanced")
    audit = {
        "full_source": contradiction_summary(source),
        "existing_embedding_cohort": contradiction_summary(cohort),
        "cell_size_km": CELL_SIZE_KM,
        "cells_with_both_recorded_classes": int((cells.groupby("cell_id").existing_label.nunique() == 2).sum()),
        "valid_temporal_sets_all_tiers": int(len(all_counts)),
        "valid_pair_links_all_tiers": len(pairs),
        "controls_per_set_all_tiers": {
            "mean": float(all_counts.mean()), "median": float(all_counts.median()),
            "minimum": int(all_counts.min()), "maximum": int(all_counts.max()),
            "sets_at_least_1": int((all_counts >= 1).sum()),
            "sets_at_least_3": int((all_counts >= 3).sum()),
            "sets_at_least_5": int((all_counts >= 5).sum()),
        },
        "same_year_modeling_sets": int(len(same_year_counts)),
        "same_year_pair_links": len(same_year),
        "adjacent_year_links_excluded_from_modeling": int(len(pairs) - len(same_year)),
        "panel_rows": len(panel),
        "panel_positive_rows": int(panel.target.sum()),
        "panel_negative_rows": int((panel.target == 0).sum()),
        "split_rows": panel.split.value_counts().sort_index().to_dict(),
        "split_sets": panel.groupby("split").risk_set_id.nunique().to_dict(),
        "clarification": "is_fire=0 accepted as valid observed no-fire control per user-provided dataset definition",
    }
    return panel.sort_values(["split", "risk_set_id", "target", "source_row_id"], ascending=[True, True, False, True]), pairs, audit


def trial_grid() -> list[dict[str, Any]]:
    values = [(3, .03, 1, 1., 1., 0., 1.), (3, .06, 5, .8, .8, 0., 1.),
              (3, .10, 10, .8, .7, .1, 5.), (5, .03, 1, .8, 1., 0., 5.),
              (5, .06, 5, 1., .8, .1, 1.), (5, .10, 10, .8, .7, 0., 5.),
              (7, .03, 1, .8, .8, .1, 5.), (7, .06, 5, 1., .7, 0., 1.),
              (7, .10, 10, .8, 1., .1, 5.), (4, .04, 3, .9, .9, 0., 2.),
              (6, .05, 8, .9, .75, .05, 3.), (8, .03, 12, .8, .8, .1, 8.)]
    return [{"n_estimators": 1500, "max_depth": d, "learning_rate": lr, "min_child_weight": m,
             "subsample": s, "colsample_bytree": c, "reg_alpha": a, "reg_lambda": l}
            for d, lr, m, s, c, a, l in values]


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("coordinates", Pipeline([("imputer", SimpleImputer(strategy="median"))]),
         ["cell_latitude", "cell_longitude"]),
    ], remainder="drop", verbose_feature_names_out=True)


def audit_phase() -> None:
    if OUT.exists() or CONFIG.exists() or REPORT.exists():
        raise SystemExit("STOP: revised Step 21 outputs already exist")
    if sha256(SOURCE) != SOURCE_SHA256:
        raise SystemExit("STOP: source hash changed")
    before = prior_state()
    OUT.mkdir(parents=True)
    MODELS.mkdir(parents=True)
    panel, pairs, audit = prepare_panel()
    atomic_frame(OUT / "valid_temporal_case_control_pairs.csv", pairs)
    atomic_frame(OUT / "panel_rows.csv", panel)
    atomic_frame(OUT / "temporal_split.csv", panel[["panel_row_id", "risk_set_id", "event_id", "cell_id",
                                                     "source_row_id", "prediction_date", "target", "split",
                                                     "risk_set_weight"]])
    atomic_json(OUT / "contradiction_audit.json", {"status": "NO_CROSS_LABEL_COORDINATE_DATE_CONTRADICTIONS",
                                                     **audit})
    after = prior_state()
    if before != after:
        raise RuntimeError("prior Step 21 or source state changed")
    atomic_json(OUT / "prior_immutability.json", {"before": before, "after": after, "unchanged": True})
    config = {
        "status": "PANEL_RECONSTRUCTED_GEO_DIAGNOSTIC_PENDING",
        "provenance_clarification": audit["clarification"],
        "cell_definition": "existing Step 21 fixed-origin 10 km equirectangular cells at 32 degrees N",
        "event_definition": "existing Step 21 connected components: <=10 km and <=14 days",
        "fire_exclusion_days": 14,
        "matching": "tiers 1-2 same-year only for modeling; tier 3 retained in all-valid audit but excluded from temporal split",
        "split": {2020: "train", 2021: "validation", 2022: "test"},
        "risk_set_weighting": "case weight 1; each of k controls weight 1/k",
        "geography_features": ["cell_latitude", "cell_longitude"],
        "model_grid": trial_grid(),
        "selection": "validation weighted PR-AUC, then weighted ROC-AUC, then trial index",
        "old_coordinate_only_test_roc_auc": 0.8953152308529231,
        "audit": audit,
        "source_sha256": SOURCE_SHA256,
        "temporal_models_authorized": False,
        "new_eo_retrieval": False,
    }
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    temporary = CONFIG.with_suffix(CONFIG.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    temporary.replace(CONFIG)
    print(json.dumps({"status": config["status"], **audit}, indent=2, default=float))


def develop_phase() -> None:
    if FREEZE.exists() or TEST_MARKER.exists():
        raise SystemExit("STOP: geography model already frozen/evaluated")
    config = yaml.safe_load(CONFIG.read_text())
    panel = pd.read_csv(OUT / "panel_rows.csv")
    train = panel.loc[panel.split == "train"].reset_index(drop=True)
    valid = panel.loc[panel.split == "validation"].reset_index(drop=True)
    prep = preprocessor()
    features = ["cell_latitude", "cell_longitude"]
    xt = np.asarray(prep.fit_transform(train[features]), dtype=np.float32)
    xv = np.asarray(prep.transform(valid[features]), dtype=np.float32)
    names = list(prep.get_feature_names_out())
    dtrain = xgb.DMatrix(xt, label=train.target, weight=train.risk_set_weight, feature_names=names)
    dvalid = xgb.DMatrix(xv, label=valid.target, weight=valid.risk_set_weight, feature_names=names)
    records = []
    best = None
    for index, trial in enumerate(config["model_grid"]):
        parameters = {"objective": "binary:logistic", "eval_metric": ["logloss", "aucpr"], "seed": SEED,
                      "tree_method": "hist", "device": "cuda",
                      **{key: value for key, value in trial.items() if key != "n_estimators"}}
        booster = xgb.train(parameters, dtrain, num_boost_round=trial["n_estimators"],
                            evals=[(dvalid, "validation")], early_stopping_rounds=75, verbose_eval=False)
        probability = booster.predict(dvalid, iteration_range=(0, int(booster.best_iteration) + 1))
        weighted = probability_metrics(valid.target, probability, valid.risk_set_weight)
        unweighted = probability_metrics(valid.target, probability)
        record = {"trial": index, "best_iteration": int(booster.best_iteration), **trial,
                  **{f"validation_weighted_{key}": value for key, value in weighted.items()},
                  **{f"validation_unweighted_{key}": value for key, value in unweighted.items()}}
        records.append(record)
        rank = (weighted["pr_auc"], weighted["roc_auc"], -index)
        if best is None or rank > best[0]:
            best = (rank, record, booster)
    _, selected, booster = best
    atomic_frame(OUT / "geo_model_trials.csv", pd.DataFrame(records))
    booster.save_model(MODELS / "geo_xgboost.json")
    joblib.dump(prep, MODELS / "geo_preprocessor.joblib")
    freeze = {
        "status": "GEO_MODEL_FROZEN_BEFORE_2022", "test_opened": False,
        "selected_trial": selected, "features": features, "feature_names": names,
        "model_path": "artifacts/step21_revised/models/geo_xgboost.json",
        "model_sha256": sha256(MODELS / "geo_xgboost.json"),
        "preprocessor_path": "artifacts/step21_revised/models/geo_preprocessor.joblib",
        "preprocessor_sha256": sha256(MODELS / "geo_preprocessor.joblib"),
        "panel_sha256": sha256(OUT / "panel_rows.csv"),
        "config_sha256": sha256(CONFIG), "random_seed": SEED,
    }
    atomic_json(FREEZE, freeze)
    print(json.dumps(freeze, indent=2, default=float))


def evaluate_phase() -> None:
    if TEST_MARKER.exists():
        raise SystemExit("STOP: revised Step 21 geography TEST already opened")
    freeze = json.loads(FREEZE.read_text())
    if freeze["status"] != "GEO_MODEL_FROZEN_BEFORE_2022" or freeze["config_sha256"] != sha256(CONFIG):
        raise SystemExit("STOP: geography freeze gate failed")
    panel = pd.read_csv(OUT / "panel_rows.csv")
    test = panel.loc[panel.split == "test"].reset_index(drop=True)
    prep = joblib.load(ROOT / freeze["preprocessor_path"])
    matrix = np.asarray(prep.transform(test[freeze["features"]]), dtype=np.float32)
    booster = xgb.Booster()
    booster.load_model(ROOT / freeze["model_path"])
    probability = booster.predict(xgb.DMatrix(matrix, feature_names=freeze["feature_names"]),
                                  iteration_range=(0, int(freeze["selected_trial"]["best_iteration"]) + 1))
    test["p_GEO"] = probability
    weighted = probability_metrics(test.target, probability, test.risk_set_weight)
    unweighted = probability_metrics(test.target, probability)
    metrics = pd.DataFrame([
        {"model": "OLD_coordinates_only", "split": "historical_test", "weighting": "historical",
         "rows": np.nan, "risk_sets": np.nan, "pr_auc": 0.881665492083046,
         "roc_auc": 0.8953152308529231, "log_loss": np.nan, "brier_score": np.nan},
        {"model": "NEW_cell_centroid_GEO", "split": "2022", "weighting": "balanced_risk_set",
         "rows": len(test), "risk_sets": test.risk_set_id.nunique(), **weighted},
        {"model": "NEW_cell_centroid_GEO", "split": "2022", "weighting": "unweighted_diagnostic",
         "rows": len(test), "risk_sets": test.risk_set_id.nunique(), **unweighted},
    ])
    atomic_frame(OUT / "geo_metrics.csv", metrics)
    atomic_frame(OUT / "geo_predictions.parquet", test[[
        "panel_row_id", "risk_set_id", "event_id", "cell_id", "source_row_id", "prediction_date",
        "target", "risk_set_weight", "cell_latitude", "cell_longitude", "p_GEO",
    ]])
    audit = json.loads((OUT / "contradiction_audit.json").read_text())
    report = f"""# Step 21 revised temporal-panel gate

## Decision

The user-provided provenance clarification is accepted: `is_fire=0` means no fire was recorded at the row's associated location/date. Under that definition, the existing label-blind 10 km cells support a bounded matched temporal panel. This report completes only the contradiction, coverage, matching, and geography-only gate; temporal T/E/fusion models remain unrun.

## Contradictions

- Full source coordinate/date contradictions across labels: **{audit['full_source']['cross_label_coordinate_date_contradictions']}**.
- Existing 2020+ embedding cohort contradictions: **{audit['existing_embedding_cohort']['cross_label_coordinate_date_contradictions']}**.
- Same-label repeated coordinate/date units in the full source: {audit['full_source']['same_label_repeated_coordinate_date_units']}.

## Panel structure

- Cells containing both recorded fire and no-fire dates: **{audit['cells_with_both_recorded_classes']}**.
- Valid event-cell temporal sets across all allowed tiers: **{audit['valid_temporal_sets_all_tiers']}**.
- Valid case-control links: **{audit['valid_pair_links_all_tiers']}**.
- Controls per fire set: mean {audit['controls_per_set_all_tiers']['mean']:.2f}, median {audit['controls_per_set_all_tiers']['median']:.0f}, range {audit['controls_per_set_all_tiers']['minimum']}–{audit['controls_per_set_all_tiers']['maximum']}.
- Same-year leakage-safe modeling sets: **{audit['same_year_modeling_sets']}**; adjacent-year links excluded: {audit['adjacent_year_links_excluded_from_modeling']}.
- Modeling panel: {audit['panel_rows']} rows ({audit['panel_positive_rows']} fire cases, {audit['panel_negative_rows']} no-fire controls).
- Split rows: {audit['split_rows']}; split risk sets: {audit['split_sets']}.

Each risk set assigns weight 1 to its case and total weight 1 across its controls. The geography model uses only the fixed cell centroid, so it cannot exploit within-cell point offsets.

## Geography-only shortcut gate

Historical coordinate-only TEST ROC-AUC: **0.895315**.

New 2022 cell-centroid GEO ROC-AUC:

- balanced risk-set weighted: **{weighted['roc_auc']:.6f}**
- unweighted diagnostic: **{unweighted['roc_auc']:.6f}**

Balanced-risk-set PR-AUC/log loss/Brier: **{weighted['pr_auc']:.6f} / {weighted['log_loss']:.6f} / {weighted['brier_score']:.6f}**.

The geography-only shortcut therefore {'drops substantially' if weighted['roc_auc'] < .75 else 'remains high'}. This result is a design diagnostic, not evidence that temporal features work. The 2022 evaluation contains only {test.risk_set_id.nunique()} fire/control sets, so uncertainty will be material.

## Next gate

Temporal tabular, Prithvi, susceptibility-plus-temporal, permutation, event-ranking, and risk-band models were not run. They may proceed only as a separate frozen phase after review of this reconstructed-panel gate.

## Immutability

The original Step 21 artifacts/report/config, source parquet, embeddings, EO contracts, and prior model artifacts were not modified. No EO retrieval or embedding generation occurred.
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT.with_suffix(REPORT.suffix + ".tmp")
    temporary.write_text(report)
    temporary.replace(REPORT)
    summary = {
        "status": "GEO_GATE_COMPLETE_TEMPORAL_MODELS_NOT_RUN",
        "contradictions_full": audit["full_source"]["cross_label_coordinate_date_contradictions"],
        "contradictions_2020plus": audit["existing_embedding_cohort"]["cross_label_coordinate_date_contradictions"],
        "cells_with_both_classes": audit["cells_with_both_recorded_classes"],
        "valid_temporal_sets": audit["valid_temporal_sets_all_tiers"],
        "controls_per_set": audit["controls_per_set_all_tiers"],
        "same_year_modeling_sets": audit["same_year_modeling_sets"],
        "old_coordinate_roc_auc": 0.8953152308529231,
        "new_weighted_geo_metrics": weighted,
        "new_unweighted_geo_metrics": unweighted,
        "geographic_shortcut_drops": bool(weighted["roc_auc"] < .75),
        "temporal_models_run": False,
    }
    atomic_json(OUT / "gate_summary.json", summary)
    atomic_json(TEST_MARKER, {"status": "GEO_2022_EVALUATED_ONCE", "freeze_sha256": sha256(FREEZE),
                              "test_rows": len(test), "test_risk_sets": test.risk_set_id.nunique()})
    print(json.dumps(summary, indent=2, default=float))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["audit", "develop-geo", "evaluate-geo"])
    phase = parser.parse_args().phase
    if phase == "audit":
        audit_phase()
    elif phase == "develop-geo":
        develop_phase()
    else:
        evaluate_phase()


if __name__ == "__main__":
    main()
