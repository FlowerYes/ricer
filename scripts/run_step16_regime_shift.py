#!/usr/bin/env python3
"""Step 16: diagnose the frozen 2021/2022 Prithvi regime shift, local-only."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, pearsonr, spearmanr, wasserstein_distance
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, pairwise_distances, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import BallTree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_step14_residual_hazard as s14  # noqa: E402
from prithvi.step6_modeling import calibration_bins, probability_metrics  # noqa: E402


OUT = ROOT / "artifacts" / "step16"
FIGURES = OUT / "figures"
REPORT = ROOT / "reports" / "step16_2021_2022_regime_shift.md"
MANIFEST = ROOT / "artifacts" / "step15" / "backtest_manifest.csv"
PREDICTIONS = ROOT / "artifacts" / "step15" / "temporal_backtest_predictions.parquet"
EMBEDDINGS = ROOT / "artifacts" / "step9" / "v2_full_embeddings.parquet"
PROVENANCE = ROOT / "artifacts" / "step9" / "v2_full_provenance.parquet"
STATE = ROOT / "artifacts" / "step9" / "v2_full_state.sqlite"
SOURCE = ROOT / "fire_dataset_v1.0.0.parquet"
STEP15_MARKER = ROOT / "artifacts" / "step15" / "backtest_opened_once.json"
SEED = 20260824
TIERS = ["Very Low", "Low", "Moderate", "High", "Very High"]
DYNAMIC = ["is_holiday", "day_of_week", "day_of_year", "is_weekend", "month", "season"]


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False, compression="zstd")
    else:
        frame.to_csv(temporary, index=False)
    temporary.replace(path)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def metrics(y: Iterable[int], p: Iterable[float], weight: np.ndarray | None = None) -> dict[str, float]:
    y_array = np.asarray(y, dtype=np.int8)
    probability = np.clip(np.asarray(p, dtype=float), 1e-8, 1 - 1e-8)
    return {
        "pr_auc": float(average_precision_score(y_array, probability, sample_weight=weight)),
        "roc_auc": float(roc_auc_score(y_array, probability, sample_weight=weight)),
        "log_loss": float(log_loss(y_array, probability, sample_weight=weight, labels=[0, 1])),
        "brier_score": float(np.average((probability - y_array) ** 2, weights=weight)),
    }


def delta_metrics(frame: pd.DataFrame, weight: np.ndarray | None = None) -> dict[str, float]:
    g = metrics(frame.is_fire, frame.p_G, weight)
    ge = metrics(frame.is_fire, frame.p_GE, weight)
    return {f"G_{key}": value for key, value in g.items()} | {
        f"GE_{key}": value for key, value in ge.items()
    } | {f"delta_{key}": ge[key] - g[key] for key in g}


def smd(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float); right = np.asarray(right, dtype=float)
    pooled = np.sqrt((np.nanvar(left, ddof=1) + np.nanvar(right, ddof=1)) / 2)
    return float((np.nanmean(right) - np.nanmean(left)) / pooled) if pooled > 0 else 0.0


def categorical_js(left: pd.Series, right: pd.Series) -> float:
    levels = sorted(set(left.astype(str)) | set(right.astype(str)))
    p = left.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy(float)
    q = right.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy(float)
    return float(jensenshannon(p, q, base=2.0))


def overlap_coefficient(positive: np.ndarray, negative: np.ndarray) -> float:
    edges = np.linspace(0, 1, 101)
    p, _ = np.histogram(positive, bins=edges, density=True)
    n, _ = np.histogram(negative, bins=edges, density=True)
    return float(np.minimum(p, n).sum() * (edges[1] - edges[0]))


def calibration_summary(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    bins = calibration_bins(y, probability, 10)
    valid = bins.loc[bins["count"] > 0]
    ece = float((valid["count"] * (valid.mean_probability - valid.observed_rate).abs()).sum() / valid["count"].sum())
    model = LogisticRegression(C=1e6, max_iter=5000).fit(s14.clipped_logit(probability).reshape(-1, 1), y)
    prevalence = float(np.mean(y))
    reliability = float(((valid["count"] / len(y)) * (valid.mean_probability - valid.observed_rate) ** 2).sum())
    resolution = float(((valid["count"] / len(y)) * (valid.observed_rate - prevalence) ** 2).sum())
    return {
        "ece": ece,
        "calibration_intercept": float(model.intercept_[0]),
        "calibration_slope": float(model.coef_[0, 0]),
        "brier_reliability": reliability,
        "brier_resolution": resolution,
        "brier_uncertainty": prevalence * (1 - prevalence),
    }


def group_cv_classifier(
    features: Any,
    year_label: np.ndarray,
    groups: np.ndarray,
    categorical: list[str] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    prediction = np.full(len(year_label), np.nan)
    for fit, hold in splitter.split(np.zeros(len(year_label)), year_label, groups):
        if categorical is None:
            estimator = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
        else:
            numeric = [column for column in features.columns if column not in categorical]
            transform = ColumnTransformer([
                ("numeric", StandardScaler(), numeric),
                ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ])
            estimator = make_pipeline(transform, LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
        estimator.fit(features.iloc[fit] if hasattr(features, "iloc") else features[fit], year_label[fit])
        prediction[hold] = estimator.predict_proba(features.iloc[hold] if hasattr(features, "iloc") else features[hold])[:, 1]
    if not np.isfinite(prediction).all():
        raise RuntimeError("year classifier OOF predictions incomplete")
    return prediction, {
        "roc_auc": float(roc_auc_score(year_label, prediction)),
        "pr_auc": float(average_precision_score(year_label, prediction)),
        "rows": len(prediction),
        "folds": 5,
        "group": "spatiotemporal_component",
    }


def mmd_rbf(left: np.ndarray, right: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    n = min(2_000, len(left), len(right))
    x = left[rng.choice(len(left), n, replace=False)]
    y = right[rng.choice(len(right), n, replace=False)]
    probe = np.vstack([x[:500], y[:500]])
    distances = pairwise_distances(probe, metric="sqeuclidean")
    median = float(np.median(distances[np.triu_indices_from(distances, k=1)]))
    gamma = 1.0 / max(median, 1e-12)
    kxx = np.exp(-gamma * pairwise_distances(x, metric="sqeuclidean"))
    kyy = np.exp(-gamma * pairwise_distances(y, metric="sqeuclidean"))
    kxy = np.exp(-gamma * pairwise_distances(x, y, metric="sqeuclidean"))
    unbiased = (kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2 * kxy.mean()
    return {"sample_per_domain": n, "rbf_gamma": gamma, "mmd2_unbiased": float(unbiased)}


def nearest_neighbor_summary(frame: pd.DataFrame) -> dict[str, float]:
    radians = np.radians(frame[["latitude", "longitude"]].to_numpy(float))
    distance, index = BallTree(radians, metric="haversine").query(radians, k=2)
    neighbor = index[:, 1]
    agreement = frame.is_fire.to_numpy() == frame.is_fire.to_numpy()[neighbor]
    return {
        "nearest_neighbor_agreement": float(agreement.mean()),
        "nearest_neighbor_distance_km_median": float(np.median(distance[:, 1] * 6371.0088)),
        "positive_neighbor_agreement": float(agreement[frame.is_fire.to_numpy() == 1].mean()),
        "background_neighbor_agreement": float(agreement[frame.is_fire.to_numpy() == 0].mean()),
    }


def exact_composition_weights(source: pd.DataFrame, target: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, dict[str, float]]:
    def key(frame: pd.DataFrame) -> pd.Series:
        return frame[columns].astype(str).agg("|".join, axis=1)
    source_key = key(source); target_key = key(target)
    levels = sorted(set(source_key) | set(target_key)); alpha = 0.5
    source_count = source_key.value_counts().reindex(levels, fill_value=0)
    target_count = target_key.value_counts().reindex(levels, fill_value=0)
    p_source = (source_count + alpha) / (len(source) + alpha * len(levels))
    p_target = (target_count + alpha) / (len(target) + alpha * len(levels))
    raw = source_key.map((p_target / p_source).to_dict()).to_numpy(float)
    clipped = np.clip(raw, np.quantile(raw, .01), min(np.quantile(raw, .99), 20.0))
    clipped /= clipped.mean()
    target_supported = float(target_key.isin(set(source_key)).mean())
    return clipped, {
        "effective_sample_size": float(clipped.sum() ** 2 / np.square(clipped).sum()),
        "target_common_support_fraction": target_supported,
        "max_weight": float(clipped.max()),
    }


def run() -> None:
    marker = json.loads(STEP15_MARKER.read_text())
    if marker["status"] != "backtest_evaluated_exactly_once":
        raise SystemExit("STOP: frozen Step 15 backtest required")
    if OUT.exists() and (OUT / "result_summary.json").exists():
        raise SystemExit("STOP: Step 16 already complete")
    OUT.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST)
    manifest.target_date = pd.to_datetime(manifest.target_date)
    backtest_manifest = manifest.loc[manifest.step15_role == "backtest"].copy()
    predictions = pd.read_parquet(PREDICTIONS)
    predictions.target_date = pd.to_datetime(predictions.target_date)
    frame = predictions.merge(
        backtest_manifest[["source_row_id", "latitude", "longitude", "sea_distance", "fine_cell", "coarse_cell", "component_size", "component_weight", "sensor_composition"]],
        on="source_row_id", validate="one_to_one",
    )
    if set(frame.year) != {2021, 2022} or len(frame) != 17_717:
        raise RuntimeError("unexpected Step 15 backtest identity")

    # Attach the existing station/spatial group and candidate count from SQLite.
    with sqlite3.connect(STATE) as connection:
        state = pd.read_sql_query(
            "SELECT source_row_id, spatial_group, candidate_count, selected_frame_count, provenance_source FROM row_state",
            connection,
        )
    frame = frame.merge(state, on="source_row_id", how="left", validate="one_to_one")

    embedding_frame = pd.read_parquet(EMBEDDINGS, columns=["source_row_id", "t4_embedding", "embedding_sha256"])
    needed = manifest.loc[manifest.step15_role.isin(["train", "backtest"]), ["source_row_id", "step15_role", "year", "component_id", "coarse_cell"]]
    embedding_frame = needed.merge(embedding_frame, on="source_row_id", validate="one_to_one")
    embedding = np.stack(embedding_frame.t4_embedding).astype(np.float32)
    embedding_frame["domain"] = np.where(embedding_frame.step15_role == "train", "TRAIN", embedding_frame.year.astype(str))
    embedding_norm = np.linalg.norm(embedding, axis=1)
    embedding_frame["embedding_norm"] = embedding_norm
    norm_map = embedding_frame.set_index("source_row_id").embedding_norm
    frame["embedding_norm"] = frame.source_row_id.map(norm_map)
    checksum_map = embedding_frame.set_index("source_row_id").embedding_sha256
    frame["embedding_sha256"] = frame.source_row_id.map(checksum_map)

    # 1/2. Basic distributions and static ease.
    left = frame.loc[frame.year == 2021]; right = frame.loc[frame.year == 2022]
    distribution_rows = []
    for column in ["is_fire", "latitude", "longitude", "sea_distance", "p_G", "component_size", "eo_residual", "embedding_norm"]:
        a = left[column].to_numpy(float); b = right[column].to_numpy(float)
        distribution_rows.append({
            "feature": column, "year_2021_mean": np.mean(a), "year_2021_std": np.std(a, ddof=1),
            "year_2021_median": np.median(a), "year_2022_mean": np.mean(b), "year_2022_std": np.std(b, ddof=1),
            "year_2022_median": np.median(b), "standardized_difference_2022_minus_2021": smd(a, b),
            "wasserstein_distance": wasserstein_distance(a, b), "ks_statistic": ks_2samp(a, b).statistic,
        })
    for column in ["susceptibility_tier", "coarse_cell", "fine_cell", "sensor_composition", "is_fire"]:
        distribution_rows.append({"feature": f"categorical:{column}", "jensen_shannon_distance": categorical_js(left[column], right[column])})
    distribution = pd.DataFrame(distribution_rows)
    write_frame(OUT / "year_distribution_comparison.csv", distribution)

    susceptibility_rows = []
    for year, part in frame.groupby("year"):
        static_metric = metrics(part.is_fire, part.p_G)
        positive = part.loc[part.is_fire == 1, "p_G"].to_numpy(); negative = part.loc[part.is_fire == 0, "p_G"].to_numpy()
        for tier in TIERS:
            selected = part.loc[part.susceptibility_tier == tier]
            susceptibility_rows.append({
                "year": year, "tier": tier, "rows": len(selected), "share": len(selected) / len(part),
                "positives": int(selected.is_fire.sum()), "prevalence": float(selected.is_fire.mean()) if len(selected) else np.nan,
                "G_pr_auc_year": static_metric["pr_auc"], "G_roc_auc_year": static_metric["roc_auc"],
                "G_log_loss_year": static_metric["log_loss"], "G_brier_year": static_metric["brier_score"],
                "G_positive_mean_year": positive.mean(), "G_background_mean_year": negative.mean(),
                "G_class_overlap_year": overlap_coefficient(positive, negative),
            })
    susceptibility = pd.DataFrame(susceptibility_rows)
    write_frame(OUT / "susceptibility_year_comparison.csv", susceptibility)

    # 3/4. Embedding shift relative to TRAIN.
    train_mask = embedding_frame.domain.to_numpy() == "TRAIN"
    y21_mask = embedding_frame.domain.to_numpy() == "2021"
    y22_mask = embedding_frame.domain.to_numpy() == "2022"
    train_embedding = embedding[train_mask]; embedding21 = embedding[y21_mask]; embedding22 = embedding[y22_mask]
    train_mean = train_embedding.mean(0); train_std = np.maximum(train_embedding.std(0, ddof=1), 1e-6)
    smd_21_22 = (embedding22.mean(0) - embedding21.mean(0)) / np.sqrt((embedding21.var(0, ddof=1) + embedding22.var(0, ddof=1)) / 2 + 1e-12)
    rng = np.random.default_rng(SEED)
    pca_sample = train_embedding[rng.choice(len(train_embedding), min(30_000, len(train_embedding)), replace=False)]
    pca = PCA(n_components=32, whiten=True, svd_solver="randomized", random_state=SEED).fit(pca_sample)
    pca21 = pca.transform(embedding21); pca22 = pca.transform(embedding22)
    pca_train = pca.transform(pca_sample)
    embedding_shift = {
        "counts": {domain: int((embedding_frame.domain == domain).sum()) for domain in ["TRAIN", "2021", "2022"]},
        "per_dimension_2022_minus_2021": {
            "mean_absolute_smd": float(np.mean(np.abs(smd_21_22))),
            "rms_smd": float(np.sqrt(np.mean(smd_21_22**2))),
            "max_absolute_smd": float(np.max(np.abs(smd_21_22))),
            "dimensions_abs_smd_over_0_2": int((np.abs(smd_21_22) > .2).sum()),
            "dimensions_abs_smd_over_0_5": int((np.abs(smd_21_22) > .5).sum()),
        },
        "train_standardized_centroid_distance": {
            "2021": float(np.linalg.norm((embedding21.mean(0) - train_mean) / train_std)),
            "2022": float(np.linalg.norm((embedding22.mean(0) - train_mean) / train_std)),
            "2021_vs_2022": float(np.linalg.norm((embedding22.mean(0) - embedding21.mean(0)) / train_std)),
        },
        "pca_whitened_centroid_distance": {
            "2021_from_train": float(np.linalg.norm(pca21.mean(0) - pca_train.mean(0))),
            "2022_from_train": float(np.linalg.norm(pca22.mean(0) - pca_train.mean(0))),
            "2021_vs_2022": float(np.linalg.norm(pca22.mean(0) - pca21.mean(0))),
            "explained_variance_32": float(pca.explained_variance_ratio_.sum()),
        },
        "embedding_norm": {
            domain: {
                "mean": float(embedding_frame.loc[embedding_frame.domain == domain, "embedding_norm"].mean()),
                "std": float(embedding_frame.loc[embedding_frame.domain == domain, "embedding_norm"].std()),
                "median": float(embedding_frame.loc[embedding_frame.domain == domain, "embedding_norm"].median()),
            } for domain in ["TRAIN", "2021", "2022"]
        },
        "mmd_2021_vs_2022": mmd_rbf((embedding21 - train_mean) / train_std, (embedding22 - train_mean) / train_std, rng),
    }

    # Held-out year classifiers. Exclude literal year from calendar inputs.
    year_label = (frame.year.to_numpy() == 2022).astype(np.int8)
    groups = frame.component_id.astype(str).to_numpy()
    source_dynamic = pd.read_parquet(SOURCE, columns=DYNAMIC).iloc[frame.source_row_id.astype(int)].reset_index(drop=True)
    year_classifiers = []
    classifier_inputs = {
        "static": (frame[["latitude", "longitude", "sea_distance"]].reset_index(drop=True), None),
        "dynamic_calendar_without_year": (source_dynamic[DYNAMIC], ["season"]),
        "Prithvi_embedding": (np.stack(embedding_frame.set_index("source_row_id").loc[frame.source_row_id, "t4_embedding"]).astype(np.float32), None),
        "G_score": (frame[["p_G"]].reset_index(drop=True), None),
        "EO_residual": (frame[["eo_residual"]].reset_index(drop=True), None),
    }
    for name, (features, categorical_columns) in classifier_inputs.items():
        prediction, result = group_cv_classifier(features, year_label, groups, categorical_columns)
        year_classifiers.append({"representation": name, **result})
    classifier_frame = pd.DataFrame(year_classifiers)
    write_frame(OUT / "year_classifier_metrics.csv", classifier_frame)
    embedding_shift["year_classifier"] = classifier_frame.set_index("representation").to_dict("index")

    # Conditional 2021/2022 centroid shifts in units of TRAIN dimension SD.
    id_to_index = {int(row_id): index for index, row_id in enumerate(embedding_frame.source_row_id)}
    conditional_rows = []
    for conditioning, column in [("tier", "susceptibility_tier"), ("geography", "coarse_cell"), ("class", "is_fire")]:
        for level in sorted(set(frame[column].astype(str))):
            a_ids = frame.loc[(frame.year == 2021) & (frame[column].astype(str) == level), "source_row_id"]
            b_ids = frame.loc[(frame.year == 2022) & (frame[column].astype(str) == level), "source_row_id"]
            if len(a_ids) < 30 or len(b_ids) < 30:
                continue
            a = embedding[[id_to_index[int(value)] for value in a_ids]]
            b = embedding[[id_to_index[int(value)] for value in b_ids]]
            shift = (b.mean(0) - a.mean(0)) / train_std
            conditional_rows.append({
                "conditioning": conditioning, "level": level, "rows_2021": len(a), "rows_2022": len(b),
                "train_standardized_centroid_distance": float(np.linalg.norm(shift)),
                "rms_dimension_shift": float(np.sqrt(np.mean(shift**2))),
                "mean_absolute_dimension_shift": float(np.mean(np.abs(shift))),
            })
    conditional = pd.DataFrame(conditional_rows)
    write_frame(OUT / "conditional_embedding_shift.csv", conditional)
    write_json(OUT / "embedding_shift_metrics.json", embedding_shift)

    # 5. EO provenance/quality.
    provenance = pd.read_parquet(PROVENANCE)
    provenance = provenance.merge(frame[["source_row_id", "year"]], on="source_row_id", validate="many_to_one")
    provenance.acquisition_date = pd.to_datetime(provenance.acquisition_date)
    provenance = provenance.sort_values(["source_row_id", "acquisition_date"])
    provenance["spacing_days"] = provenance.groupby("source_row_id").acquisition_date.diff().dt.days
    provenance["tile"] = provenance.product_id.str.extract(r"\.T([0-9A-Z]{5})\.", expand=False)
    quality_rows = []
    for year, part in provenance.groupby("year"):
        rows = frame.loc[frame.year == year]
        sensor = rows.sensor_composition.value_counts(normalize=True)
        product_counts = part.product_id.value_counts()
        qa = {
            "year": year, "rows": rows.source_row_id.nunique(), "frames": len(part),
            "S30_only_fraction": float(sensor.get("S30_only", 0)), "L30_only_fraction": float(sensor.get("L30_only", 0)),
            "mixed_fraction": float(sensor.get("mixed", 0)), "candidate_count_mean": float(rows.candidate_count.mean()),
            "candidate_count_median": float(rows.candidate_count.median()), "selected_frame_count_mean": float(rows.selected_frame_count.mean()),
            "days_before_mean": float(part.days_before_target.mean()), "days_before_median": float(part.days_before_target.median()),
            "days_before_p10": float(part.days_before_target.quantile(.1)), "days_before_p90": float(part.days_before_target.quantile(.9)),
            "spacing_days_mean": float(part.spacing_days.mean()), "spacing_days_median": float(part.spacing_days.median()),
            "valid_fraction_mean": float(part.valid_fraction.mean()), "nodata_fraction_mean": float(part.nodata_fraction.mean()),
            "cloud_fraction_available": float((part.cloud_fraction >= 0).mean()),
            "cloud_fraction_mean_when_available": float(part.loc[part.cloud_fraction >= 0, "cloud_fraction"].mean()) if (part.cloud_fraction >= 0).any() else np.nan,
            "unique_products": int(part.product_id.nunique()), "frame_requests_per_unique_product": len(part) / part.product_id.nunique(),
            "products_reused_fraction": float((product_counts > 1).mean()), "unique_tiles": int(part.tile.nunique()),
            "embedding_norm_mean": float(rows.embedding_norm.mean()), "embedding_norm_std": float(rows.embedding_norm.std()),
            "unique_embedding_checksum_fraction": float(rows.embedding_sha256.nunique() / len(rows)),
        }
        for frame_index in range(4):
            qa[f"frame_{frame_index}_days_before_mean"] = float(part.loc[part.frame_index == frame_index, "days_before_target"].mean())
        quality_rows.append(qa)
    quality = pd.DataFrame(quality_rows)
    write_frame(OUT / "eo_quality_by_year.csv", quality)

    # 6. Control sampling and nearest-neighbor label agreement.
    control_rows = []
    for year, part in frame.groupby("year"):
        nearest = nearest_neighbor_summary(part)
        station_prevalence = part.groupby("spatial_group").is_fire.mean()
        for label, subset in part.groupby("is_fire"):
            control_rows.append({
                "year": year, "class": "fire" if label else "background", "rows": len(subset),
                "latitude_mean": subset.latitude.mean(), "latitude_std": subset.latitude.std(),
                "longitude_mean": subset.longitude.mean(), "longitude_std": subset.longitude.std(),
                "p_G_mean": subset.p_G.mean(), "p_G_std": subset.p_G.std(),
                "coarse_groups": subset.coarse_cell.nunique(), "station_groups": subset.spatial_group.nunique(),
                "component_size_mean": subset.component_size.mean(),
                **nearest,
                "station_prevalence_min": station_prevalence.min(), "station_prevalence_median": station_prevalence.median(),
                "station_prevalence_max": station_prevalence.max(),
                "static_G_roc_auc": metrics(part.is_fire, part.p_G)["roc_auc"],
                "static_G_pr_auc": metrics(part.is_fire, part.p_G)["pr_auc"],
            })
    controls = pd.DataFrame(control_rows)
    write_frame(OUT / "control_sampling_by_year.csv", controls)

    # 7/8/9. Conditional residual effects and residual correlations.
    tier_rows = []
    for (year, tier), part in frame.groupby(["year", "susceptibility_tier"]):
        row = {"year": year, "tier": tier, "rows": len(part), "positives": int(part.is_fire.sum()), "prevalence": part.is_fire.mean()}
        if part.is_fire.nunique() == 2:
            row.update(delta_metrics(part))
            residual_g = part.is_fire.to_numpy() - part.p_G.to_numpy()
            row["eo_residual_pearson_with_G_error"] = pearsonr(part.eo_residual, residual_g).statistic
            row["eo_residual_spearman_with_G_error"] = spearmanr(part.eo_residual, residual_g).statistic
        tier_rows.append(row)
    tier_effect = pd.DataFrame(tier_rows)
    write_frame(OUT / "residual_effect_by_tier.csv", tier_effect)

    group_rows = []
    for (year, group), part in frame.groupby(["year", "coarse_cell"]):
        row = {"year": year, "coarse_cell": group, "rows": len(part), "positives": int(part.is_fire.sum()), "prevalence": part.is_fire.mean()}
        stable = len(part) >= 100 and part.is_fire.sum() >= 10 and (part.is_fire == 0).sum() >= 10
        row["stable"] = stable
        if part.is_fire.nunique() == 2:
            row.update(delta_metrics(part))
            residual_g = part.is_fire.to_numpy() - part.p_G.to_numpy()
            row["eo_residual_pearson_with_G_error"] = pearsonr(part.eo_residual, residual_g).statistic
            row["eo_residual_spearman_with_G_error"] = spearmanr(part.eo_residual, residual_g).statistic
        group_rows.append(row)
    group_effect = pd.DataFrame(group_rows)
    write_frame(OUT / "residual_effect_by_group.csv", group_effect)

    # 10. Calibration drift and reliability bins.
    calibration_rows = []; reliability_rows = []
    calibrators = {}
    for year, part in frame.groupby("year"):
        for model_name, column in [("G", "p_G"), ("GE", "p_GE")]:
            result = metrics(part.is_fire, part[column]) | calibration_summary(part.is_fire.to_numpy(np.int8), part[column].to_numpy())
            calibration_rows.append({"year": year, "model": model_name, "rows": len(part), **result})
            bins = calibration_bins(part.is_fire.to_numpy(), part[column].to_numpy(), 10)
            bins.insert(0, "model", model_name); bins.insert(0, "year", year); reliability_rows.append(bins)
            if model_name == "GE":
                calibrators[year] = LogisticRegression(C=1e6, max_iter=5000).fit(s14.clipped_logit(part[column]).reshape(-1, 1), part.is_fire)
    # Apply the 2021 calibration relation to 2022 without fitting any new hazard model.
    y22 = right.is_fire.to_numpy(np.int8)
    p22_from_21 = calibrators[2021].predict_proba(s14.clipped_logit(right.p_GE).reshape(-1, 1))[:, 1]
    p22_oracle = calibrators[2022].predict_proba(s14.clipped_logit(right.p_GE).reshape(-1, 1))[:, 1]
    calibration_rows.append({"year": 2022, "model": "GE_with_2021_calibration_diagnostic", "rows": len(right), **metrics(y22, p22_from_21)})
    calibration_rows.append({"year": 2022, "model": "GE_with_2022_in_sample_oracle_calibration", "rows": len(right), **metrics(y22, p22_oracle)})
    calibration_frame = pd.DataFrame(calibration_rows)
    write_frame(OUT / "calibration_by_year.csv", calibration_frame)
    write_frame(OUT / "calibration_reliability_bins.csv", pd.concat(reliability_rows, ignore_index=True))

    # 12. Monthly and quarterly frozen performance.
    drift_rows = []
    for frequency in ["M", "Q"]:
        periods = frame.target_date.dt.to_period(frequency)
        for period, indices in periods.groupby(periods).groups.items():
            part = frame.loc[indices]
            row = {
                "frequency": "month" if frequency == "M" else "quarter", "period": str(period),
                "rows": len(part), "positives": int(part.is_fire.sum()), "prevalence": part.is_fire.mean(),
                "mean_susceptibility": part.p_G.mean(), "mean_eo_residual": part.eo_residual.mean(),
            }
            if part.is_fire.nunique() == 2:
                row.update(delta_metrics(part))
            drift_rows.append(row)
    monthly = pd.DataFrame(drift_rows)
    write_frame(OUT / "monthly_drift.csv", monthly)

    # 13. Bidirectional exact composition standardization.
    reweighted_rows = []
    schemes = {
        "tier": ["susceptibility_tier"],
        "tier_geography": ["susceptibility_tier", "coarse_cell"],
        "tier_geography_prevalence": ["susceptibility_tier", "coarse_cell", "is_fire"],
    }
    for source_year, target_year in [(2021, 2022), (2022, 2021)]:
        source = frame.loc[frame.year == source_year].copy(); target = frame.loc[frame.year == target_year].copy()
        reweighted_rows.append({"source_year": source_year, "target_composition_year": source_year, "scheme": "native", **delta_metrics(source), "effective_sample_size": len(source), "target_common_support_fraction": 1.0, "max_weight": 1.0})
        for scheme, columns in schemes.items():
            weight, diagnostic = exact_composition_weights(source, target, columns)
            reweighted_rows.append({"source_year": source_year, "target_composition_year": target_year, "scheme": scheme, **delta_metrics(source, weight), **diagnostic})
    reweighted = pd.DataFrame(reweighted_rows)
    write_frame(OUT / "reweighted_year_comparison.csv", reweighted)

    # Figures are purely descriptive and use frozen predictions.
    pca_plot = PCA(n_components=2, random_state=SEED).fit_transform(np.vstack([pca21, pca22]))
    plot_domain = np.r_[np.repeat("2021", len(pca21)), np.repeat("2022", len(pca22))]
    plot_index = rng.choice(len(pca_plot), min(8_000, len(pca_plot)), replace=False)
    fig, axis = plt.subplots(figsize=(7, 5))
    for domain, color in [("2021", "#1f77b4"), ("2022", "#d62728")]:
        selected = plot_index[plot_domain[plot_index] == domain]
        axis.scatter(pca_plot[selected, 0], pca_plot[selected, 1], s=4, alpha=.2, label=domain, color=color)
    axis.set_xlabel("PCA 1"); axis.set_ylabel("PCA 2"); axis.legend(); fig.tight_layout(); fig.savefig(FIGURES / "embedding_pca_2021_2022.png", dpi=180); plt.close(fig)
    quarter = monthly.loc[monthly.frequency == "quarter"]
    fig, axis = plt.subplots(figsize=(9, 4)); axis.axhline(0, color="black", linewidth=.8); axis.plot(quarter.period, quarter.delta_log_loss, marker="o"); axis.set_ylabel("GE − G log loss"); axis.tick_params(axis="x", rotation=45); fig.tight_layout(); fig.savefig(FIGURES / "quarterly_ge_delta.png", dpi=180); plt.close(fig)

    # Evidence summary remains descriptive; no model is changed or fitted to outcomes beyond diagnostics.
    full_reweight = reweighted.loc[reweighted.scheme == "tier_geography_prevalence"].set_index(["source_year", "target_composition_year"])
    result = {
        "status": "complete",
        "step15_marker_sha256": hashlib.sha256(STEP15_MARKER.read_bytes()).hexdigest(),
        "counts": frame.groupby("year").size().to_dict(),
        "prevalence": frame.groupby("year").is_fire.mean().to_dict(),
        "static_metrics": {str(year): metrics(part.is_fire, part.p_G) for year, part in frame.groupby("year")},
        "ge_metrics": {str(year): metrics(part.is_fire, part.p_GE) for year, part in frame.groupby("year")},
        "embedding_shift": embedding_shift,
        "quality": quality.to_dict("records"),
        "year_classifiers": classifier_frame.to_dict("records"),
        "reweighted_full": {
            "2021_to_2022": full_reweight.loc[(2021, 2022)].to_dict(),
            "2022_to_2021": full_reweight.loc[(2022, 2021)].to_dict(),
        },
        "new_eo_retrieval": False,
        "models_changed": False,
        "eo_contract_changed": False,
    }
    write_json(OUT / "result_summary.json", result)
    print(json.dumps({"status": "complete", "counts": result["counts"], "year_classifiers": result["year_classifiers"], "reweighted_full": result["reweighted_full"]}, sort_keys=True, default=str))


if __name__ == "__main__":
    run()
