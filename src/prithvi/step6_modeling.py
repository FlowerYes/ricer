"""Leakage-controlled modeling utilities for the frozen Step 6 benchmark."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TABULAR_FEATURES = (
    "latitude", "longitude", "sea_distance", "is_holiday", "day_of_week",
    "day_of_year", "is_weekend", "year", "month", "season",
)
CATEGORICAL_FEATURES = ("season", "day_of_week", "month")
BINARY_FEATURES = ("is_holiday", "is_weekend")
NUMERIC_FEATURES = tuple(
    value for value in TABULAR_FEATURES
    if value not in CATEGORICAL_FEATURES and value not in BINARY_FEATURES
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_tabular(source: Path, source_row_ids: Iterable[int]) -> pd.DataFrame:
    identifiers = pd.DataFrame({"source_row_id": np.asarray(list(source_row_ids), dtype=np.int64)})
    connection = duckdb.connect()
    connection.register("wanted", identifiers)
    quoted = ",".join(f'p."{name}"' for name in TABULAR_FEATURES)
    frame = connection.execute(
        f"""SELECT CAST(p.file_row_number AS BIGINT) AS source_row_id,{quoted}
            FROM read_parquet(?,file_row_number=true) p
            JOIN wanted w ON w.source_row_id=p.file_row_number
            ORDER BY p.file_row_number""",
        [str(source)],
    ).df()
    connection.close()
    if len(frame) != len(identifiers) or frame.source_row_id.nunique() != len(frame):
        raise ValueError("Tabular feature join failed exact source-row mapping")
    return frame


def build_preprocessor() -> ColumnTransformer:
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
    ])
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    binary = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    return ColumnTransformer(
        [("categorical", categorical, list(CATEGORICAL_FEATURES)),
         ("binary", binary, list(BINARY_FEATURES)),
         ("numeric", numeric, list(NUMERIC_FEATURES))],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def load_embeddings(path: Path, source_row_ids: Iterable[int]) -> pd.DataFrame:
    wanted = set(int(value) for value in source_row_ids)
    table = pq.read_table(path).to_pandas()
    table = table[table.source_row_id.isin(wanted)].sort_values("source_row_id").reset_index(drop=True)
    if len(table) != len(wanted) or table.source_row_id.nunique() != len(table):
        raise ValueError("Embedding artifact does not exactly cover requested rows")
    matrix = np.stack(table.t4_embedding).astype(np.float32, copy=False)
    if matrix.shape != (len(table), 192) or not np.isfinite(matrix).all():
        raise ValueError("Embedding artifact failed shape/finite validation")
    return pd.DataFrame({"source_row_id": table.source_row_id.astype(np.int64), "embedding": list(matrix)})


def select_f1_threshold(y_true: np.ndarray, probability: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    if not len(thresholds):
        return 0.5
    scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    maximum = np.nanmax(scores)
    return float(np.min(thresholds[np.isclose(scores, maximum, rtol=0, atol=1e-12)]))


def probability_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, probability)),
    }


def threshold_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, Any]:
    prediction = (probability >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def calibration_bins(y_true: np.ndarray, probability: np.ndarray, bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.minimum(np.digitize(probability, edges[1:-1]), bins - 1)
    records = []
    for index in range(bins):
        selected = assignments == index
        records.append({
            "bin": index,
            "lower": float(edges[index]),
            "upper": float(edges[index + 1]),
            "count": int(selected.sum()),
            "mean_probability": float(probability[selected].mean()) if selected.any() else np.nan,
            "observed_rate": float(y_true[selected].mean()) if selected.any() else np.nan,
        })
    return pd.DataFrame(records)
