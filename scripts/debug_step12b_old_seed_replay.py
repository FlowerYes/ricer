#!/usr/bin/env python3
"""Replay the exact anomalous Step 12 permutation seeds without touching TEST."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import debug_step12b_prithvi_null as debug  # noqa: E402
from prithvi.step6_modeling import file_sha256, load_embeddings  # noqa: E402


OLD_SEED = 20260820


def old_label_map(labels: pd.DataFrame, repeat: int) -> pd.DataFrame:
    source = labels.sort_values("source_row_id").reset_index(drop=True)
    shuffled = np.random.default_rng(OLD_SEED + 1000 + repeat).permutation(
        source.original_label.to_numpy(np.int8)
    )
    return pd.DataFrame(
        {"source_row_id": source.source_row_id.to_numpy(np.int64), "shuffled_label": shuffled}
    )


def main() -> None:
    forbidden = [
        debug.OUT / "test_predictions.parquet",
        debug.OUT / "test_opened_once.json",
        debug.OUT / "result_summary.json",
    ]
    if any(path.exists() for path in forbidden):
        raise SystemExit("STOP: TEST is not sealed")
    immutable = [debug.CONFIG, debug.FREEZE, debug.OUT / "models" / "model_E.json"]
    before = {str(path.relative_to(ROOT)): file_sha256(path) for path in immutable}

    config = yaml.safe_load(debug.CONFIG.read_text())
    manifest = pd.read_csv(debug.OUT / "split_manifest.csv")
    train_meta = manifest.loc[manifest.split == "train"].copy()
    validation_meta = manifest.loc[manifest.split == "validation"].copy()
    train_labels = train_meta[["source_row_id", "is_fire"]].rename(columns={"is_fire": "original_label"})
    validation_labels = validation_meta[["source_row_id", "is_fire"]].rename(
        columns={"is_fire": "original_label"}
    )
    weights = train_meta[["source_row_id", "component_weight"]]
    embeddings = load_embeddings(
        debug.EMBEDDINGS,
        pd.concat([train_meta.source_row_id, validation_meta.source_row_id], ignore_index=True),
    )
    train_features = train_meta[["source_row_id"]].merge(
        embeddings, on="source_row_id", validate="one_to_one"
    ).sort_values("source_row_id").reset_index(drop=True)
    validation_features = validation_meta[["source_row_id"]].merge(
        embeddings, on="source_row_id", validate="one_to_one"
    ).sort_values("source_row_id").reset_index(drop=True)

    definition = config["base_models"]["E"]
    names = definition["feature_names"]
    base_parameters = dict(definition["hyperparameters"])
    base_parameters.update({"tree_method": "hist", "device": "cuda"})
    rounds = int(definition["best_iteration"]) + 1
    validation_matrix = xgb.DMatrix(
        np.stack(validation_features.embedding).astype(np.float32), feature_names=names
    )
    records = []
    for repeat in range(30):
        mapping = old_label_map(train_labels, repeat)
        fit = debug.attach_permutation(train_features, mapping, weights, None)
        train_matrix = xgb.DMatrix(
            np.stack(fit.embedding).astype(np.float32),
            label=fit.shuffled_label.to_numpy(np.int8),
            weight=fit.sample_weight.to_numpy(float),
            feature_names=names,
        )
        for seed_policy, seed in [
            ("fixed_model_seed", int(definition["hyperparameters"]["seed"])),
            ("coupled_model_seed", OLD_SEED + 1000 + repeat),
        ]:
            parameters = dict(base_parameters)
            parameters["seed"] = seed
            booster = xgb.train(parameters, train_matrix, num_boost_round=rounds, verbose_eval=False)
            metric = debug.evaluate_by_id(
                booster.predict(validation_matrix), validation_features, validation_labels
            )
            records.append({"repeat": repeat, "seed_policy": seed_policy, **metric})

    frame = pd.DataFrame(records)
    debug.DEBUG_OUT.mkdir(parents=True, exist_ok=True)
    temporary = debug.DEBUG_OUT / "old_seed_replay.csv.tmp"
    frame.to_csv(temporary, index=False)
    temporary.replace(debug.DEBUG_OUT / "old_seed_replay.csv")
    summary = {
        policy: {
            "roc_auc": debug.distribution(part.roc_auc.tolist()),
            "roc_auc_complement": debug.distribution(part.roc_auc_complement.tolist()),
            "pr_auc": debug.distribution(part.pr_auc.tolist()),
        }
        for policy, part in frame.groupby("seed_policy", sort=True)
    }
    after = {str(path.relative_to(ROOT)): file_sha256(path) for path in immutable}
    if before != after or any(path.exists() for path in forbidden):
        raise RuntimeError("frozen model/config or sealed TEST state changed")
    payload = {"test_opened": False, "immutable": before == after, "summaries": summary}
    debug.atomic_json(debug.DEBUG_OUT / "old_seed_replay_summary.json", payload)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
