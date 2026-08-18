#!/usr/bin/env python3
"""Step 12B: TEST-sealed diagnostics for the Prithvi permutation null only."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.step6_modeling import file_sha256, load_embeddings  # noqa: E402


OUT = ROOT / "artifacts" / "step12"
DEBUG_OUT = ROOT / "artifacts" / "step12b"
CONFIG = ROOT / "configs" / "step12_two_stage_final_models.yaml"
FREEZE = OUT / "model_freeze.json"
EMBEDDINGS = ROOT / "artifacts" / "step9" / "v2_full_embeddings.parquet"
SEED = 20260821
REPEATS = 50


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def frame_hash(frame: pd.DataFrame, columns: list[str]) -> str:
    ordered = frame[columns].sort_values("source_row_id").reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(ordered, index=False).values.tobytes()).hexdigest()


def distribution(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)),
        "median": float(np.median(array)),
        "p05": float(np.quantile(array, 0.05)),
        "p95": float(np.quantile(array, 0.95)),
    }


def global_label_map(labels: pd.DataFrame, repeat: int) -> pd.DataFrame:
    source = labels.sort_values("source_row_id").reset_index(drop=True)
    shuffled = np.random.default_rng(SEED + repeat).permutation(source["original_label"].to_numpy(np.int8))
    return pd.DataFrame({"source_row_id": source.source_row_id.to_numpy(np.int64), "shuffled_label": shuffled})


def grouped_label_map(labels: pd.DataFrame, repeat: int) -> pd.DataFrame:
    """Permute within label-independent 3-degree geographic supergroups."""
    rng = np.random.default_rng(SEED + 10_000 + repeat)
    records: list[pd.DataFrame] = []
    for _, part in labels.sort_values(["geographic_supergroup", "source_row_id"]).groupby(
        "geographic_supergroup", sort=True
    ):
        records.append(
            pd.DataFrame(
                {
                    "source_row_id": part.source_row_id.to_numpy(np.int64),
                    "shuffled_label": rng.permutation(part.original_label.to_numpy(np.int8)),
                }
            )
        )
    return pd.concat(records, ignore_index=True)


def attach_permutation(
    features: pd.DataFrame,
    label_map: pd.DataFrame,
    component_weights: pd.DataFrame,
    background_weight: float | None,
) -> pd.DataFrame:
    work = features.merge(label_map, on="source_row_id", how="left", validate="one_to_one")
    work = work.merge(component_weights, on="source_row_id", how="left", validate="one_to_one")
    if work[["shuffled_label", "component_weight"]].isna().any().any():
        raise RuntimeError("missing label or weight after source_row_id join")
    if background_weight is None:
        work["sample_weight"] = 1.0
    else:
        work["sample_weight"] = work.component_weight.to_numpy(float) * np.where(
            work.shuffled_label.to_numpy(np.int8) == 1, 1.0, background_weight
        )
    return work


def evaluate_by_id(probability: np.ndarray, validation_features: pd.DataFrame, validation_labels: pd.DataFrame) -> dict[str, float]:
    prediction = pd.DataFrame(
        {
            "source_row_id": validation_features.source_row_id.to_numpy(np.int64),
            "probability": np.asarray(probability, dtype=float),
        }
    )
    evaluation = prediction.merge(validation_labels, on="source_row_id", how="left", validate="one_to_one")
    if evaluation.original_label.isna().any() or len(evaluation) != len(validation_labels):
        raise RuntimeError("validation prediction/label source_row_id mismatch")
    y = evaluation.original_label.to_numpy(np.int8)
    p = evaluation.probability.to_numpy(float)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "roc_auc_complement": float(roc_auc_score(y, 1.0 - p)),
        "pr_auc": float(average_precision_score(y, p)),
    }


def main() -> None:
    forbidden = [OUT / "test_predictions.parquet", OUT / "test_opened_once.json", OUT / "result_summary.json"]
    if any(path.exists() for path in forbidden):
        raise SystemExit("STOP: Step 12 TEST is not sealed")

    immutable_paths = [CONFIG, FREEZE, OUT / "models" / "model_E.json"]
    immutable_before = {str(path.relative_to(ROOT)): file_sha256(path) for path in immutable_paths}
    config = yaml.safe_load(CONFIG.read_text())
    freeze = json.loads(FREEZE.read_text())
    if config["test_opened"] or freeze["test_opened"]:
        raise SystemExit("STOP: TEST-open flag is true")
    if freeze["config_sha256"] != file_sha256(CONFIG):
        raise SystemExit("STOP: frozen config hash mismatch")

    manifest = pd.read_csv(OUT / "split_manifest.csv")
    dev = manifest.loc[manifest.split.isin(["train", "validation"])].copy()
    train_meta = dev.loc[dev.split == "train"].copy()
    validation_meta = dev.loc[dev.split == "validation"].copy()

    # Keep labels in separate ID-keyed tables. Feature tables never contain labels.
    train_labels = train_meta[["source_row_id", "is_fire", "coarse_cell"]].rename(
        columns={"is_fire": "original_label", "coarse_cell": "geographic_supergroup"}
    )
    validation_labels = validation_meta[["source_row_id", "is_fire"]].rename(columns={"is_fire": "original_label"})
    component_weights = train_meta[["source_row_id", "component_weight"]]

    embeddings = load_embeddings(EMBEDDINGS, dev.source_row_id)
    if embeddings.source_row_id.duplicated().any():
        raise RuntimeError("duplicate source_row_id in embedding table")
    train_features = train_meta[["source_row_id"]].merge(
        embeddings, on="source_row_id", how="left", validate="one_to_one"
    ).sort_values("source_row_id").reset_index(drop=True)
    validation_features = validation_meta[["source_row_id"]].merge(
        embeddings, on="source_row_id", how="left", validate="one_to_one"
    ).sort_values("source_row_id").reset_index(drop=True)
    if train_features.embedding.isna().any() or validation_features.embedding.isna().any():
        raise RuntimeError("missing embeddings after source_row_id join")

    # Audit the pre-existing OOF assignment by ID; it is not used to fit this diagnostic.
    oof = pd.read_parquet(OUT / "oof_predictions.parquet")
    oof_audit = train_meta[["source_row_id", "is_fire", "component_id"]].merge(
        oof[["source_row_id", "is_fire", "component_id", "fold"]],
        on="source_row_id",
        how="outer",
        validate="one_to_one",
        suffixes=("_manifest", "_oof"),
        indicator=True,
    )
    mismatch = {
        "missing_or_extra_embedding_ids": int(
            len(set(dev.source_row_id.astype(int)) ^ set(embeddings.source_row_id.astype(int)))
        ),
        "oof_id_mismatch": int((oof_audit._merge != "both").sum()),
        "oof_label_mismatch": int(
            (oof_audit.is_fire_manifest.fillna(-1) != oof_audit.is_fire_oof.fillna(-1)).sum()
        ),
        "oof_component_mismatch": int(
            (oof_audit.component_id_manifest.fillna("") != oof_audit.component_id_oof.fillna("")).sum()
        ),
        "oof_invalid_fold": int((~oof_audit.fold.fillna(-1).isin(range(5))).sum()),
        "validation_label_mismatch": 0,
        "permutation_join_mismatch": 0,
        "prediction_join_mismatch": 0,
        "feature_mutation_mismatch": 0,
    }
    feature_hash_before = frame_hash(train_features.assign(embedding_digest=train_features.embedding.map(lambda x: hashlib.sha256(np.asarray(x, dtype=np.float32).tobytes()).hexdigest())), ["source_row_id", "embedding_digest"])

    definition = config["base_models"]["E"]
    feature_names = definition["feature_names"]
    parameters = dict(definition["hyperparameters"])
    parameters.update({"tree_method": "hist", "device": "cuda", "seed": int(definition["hyperparameters"]["seed"])})
    rounds = int(definition["best_iteration"]) + 1
    x_validation = np.stack(validation_features.embedding).astype(np.float32)
    validation_matrix = xgb.DMatrix(x_validation, feature_names=feature_names)

    records: list[dict[str, Any]] = []
    scenarios = [
        ("global_selected_weight", global_label_map, float(config["background_weight"])),
        ("global_uniform_weight", global_label_map, None),
        ("within_geographic_supergroup_uniform", grouped_label_map, None),
    ]
    original_positive_count = int(train_labels.original_label.sum())
    validation_label_hash = frame_hash(validation_labels, ["source_row_id", "original_label"])

    for scenario, mapping_function, background_weight in scenarios:
        for repeat in range(REPEATS):
            label_map = mapping_function(train_labels, repeat)
            if len(label_map) != len(train_labels) or label_map.source_row_id.duplicated().any():
                mismatch["permutation_join_mismatch"] += 1
                raise RuntimeError("invalid source_row_id permutation map")
            if int(label_map.shuffled_label.sum()) != original_positive_count:
                raise RuntimeError("permutation did not preserve class counts")
            fit = attach_permutation(train_features, label_map, component_weights, background_weight)
            if not np.array_equal(fit.source_row_id.to_numpy(), train_features.source_row_id.to_numpy()):
                mismatch["permutation_join_mismatch"] += 1
                raise RuntimeError("source_row_id ordering changed after explicit join")
            x_train = np.stack(fit.embedding).astype(np.float32)
            train_matrix = xgb.DMatrix(
                x_train,
                label=fit.shuffled_label.to_numpy(np.int8),
                weight=fit.sample_weight.to_numpy(float),
                feature_names=feature_names,
            )
            booster = xgb.train(parameters, train_matrix, num_boost_round=rounds, verbose_eval=False)
            metric = evaluate_by_id(booster.predict(validation_matrix), validation_features, validation_labels)
            records.append({"scenario": scenario, "repeat": repeat, **metric})
            if frame_hash(validation_labels, ["source_row_id", "original_label"]) != validation_label_hash:
                mismatch["validation_label_mismatch"] += 1
                raise RuntimeError("validation labels changed")

    # Basic sanity model: fixed, scaled L2 logistic regression on the same global permutations.
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(np.stack(train_features.embedding).astype(np.float32))
    scaled_validation = scaler.transform(x_validation)
    for repeat in range(REPEATS):
        label_map = global_label_map(train_labels, repeat)
        fit = train_features[["source_row_id"]].merge(label_map, on="source_row_id", validate="one_to_one")
        if not np.array_equal(fit.source_row_id.to_numpy(), train_features.source_row_id.to_numpy()):
            mismatch["permutation_join_mismatch"] += 1
            raise RuntimeError("logistic source_row_id alignment failed")
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=300, random_state=SEED)
        model.fit(scaled_train, fit.shuffled_label.to_numpy(np.int8))
        positive_index = int(np.flatnonzero(model.classes_ == 1)[0])
        metric = evaluate_by_id(
            model.predict_proba(scaled_validation)[:, positive_index], validation_features, validation_labels
        )
        records.append({"scenario": "logistic_global_uniform", "repeat": repeat, **metric})

    feature_hash_after = frame_hash(train_features.assign(embedding_digest=train_features.embedding.map(lambda x: hashlib.sha256(np.asarray(x, dtype=np.float32).tobytes()).hexdigest())), ["source_row_id", "embedding_digest"])
    if feature_hash_after != feature_hash_before:
        mismatch["feature_mutation_mismatch"] += 1

    result_frame = pd.DataFrame(records)
    DEBUG_OUT.mkdir(parents=True, exist_ok=True)
    temporary = DEBUG_OUT / "permutation_results.csv.tmp"
    result_frame.to_csv(temporary, index=False)
    temporary.replace(DEBUG_OUT / "permutation_results.csv")
    summaries: dict[str, Any] = {}
    for scenario, part in result_frame.groupby("scenario", sort=True):
        summaries[scenario] = {
            "roc_auc": distribution(part.roc_auc.tolist()),
            "roc_auc_complement": distribution(part.roc_auc_complement.tolist()),
            "pr_auc": distribution(part.pr_auc.tolist()),
            "repeats": int(len(part)),
        }

    # Existing 10 km/14 day components are same-label by construction. Permuting within
    # them is the identity, so it is explicitly recorded as scientifically infeasible.
    component_label_counts = train_meta.groupby("component_id").is_fire.nunique()
    component_permutation = {
        "feasible": bool((component_label_counts > 1).any()),
        "components": int(len(component_label_counts)),
        "mixed_label_components": int((component_label_counts > 1).sum()),
        "reason": "Existing components were constructed separately by original label; within-component permutation is the identity.",
    }

    immutable_after = {str(path.relative_to(ROOT)): file_sha256(path) for path in immutable_paths}
    if immutable_after != immutable_before:
        raise RuntimeError("frozen Step 12 config/model changed")
    if any(path.exists() for path in forbidden):
        raise RuntimeError("TEST artifact appeared during null diagnostic")

    total_mismatch = int(sum(mismatch.values()))
    global_uniform = summaries["global_uniform_weight"]["roc_auc"]
    logistic_uniform = summaries["logistic_global_uniform"]["roc_auc"]
    within_group = summaries["within_geographic_supergroup_uniform"]["roc_auc"]
    # A null is clean when independent global permutations center near chance and the
    # simple sanity model agrees. Group-conditioned permutations need not be at chance
    # because they intentionally preserve geographic label prevalence.
    clean = (
        total_mismatch == 0
        and 0.47 <= global_uniform["mean"] <= 0.53
        and global_uniform["p05"] <= 0.5 <= global_uniform["p95"]
        and 0.47 <= logistic_uniform["mean"] <= 0.53
        and logistic_uniform["p05"] <= 0.5 <= logistic_uniform["p95"]
    )
    payload = {
        "status": "PASS" if clean else "FAIL",
        "null_control_clean": clean,
        "test_opened": False,
        "row_label_mismatch_count": total_mismatch,
        "mismatch_detail": mismatch,
        "positive_class_mapping": {
            "fire": 1,
            "background": 0,
            "xgboost_objective": parameters["objective"],
            "xgboost_prediction": "native Booster.predict probability for label 1",
            "logistic_classes": [0, 1],
            "logistic_probability_column": 1,
            "roc_auc_positive_label": 1,
        },
        "permutation_integrity": {
            "only_train_labels_permuted": True,
            "validation_labels_untouched": True,
            "features_untouched": feature_hash_before == feature_hash_after,
            "class_counts_preserved": True,
            "fit_label_source": "source_row_id-keyed shuffled_label only",
            "global_grouping_used_for_fit": False,
            "geographic_grouping_label_independent": True,
            "existing_component_assignments_label_derived": True,
        },
        "within_component_permutation": component_permutation,
        "summaries": summaries,
        "immutable_hashes_before": immutable_before,
        "immutable_hashes_after": immutable_after,
        "test_artifacts_absent": True,
        "fixed_model": {
            "hyperparameters": definition["hyperparameters"],
            "num_boost_round": rounds,
            "early_stopping": False,
            "model_selection": False,
        },
        "interpretation": {
            "global_uniform_mean_distance_from_half": float(global_uniform["mean"] - 0.5),
            "within_group_mean_distance_from_half": float(within_group["mean"] - 0.5),
            "old_30_repeat_anomaly_reassessed": True,
        },
    }
    atomic_json(DEBUG_OUT / "null_debug_summary.json", payload)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
