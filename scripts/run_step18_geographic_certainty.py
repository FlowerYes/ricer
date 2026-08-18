#!/usr/bin/env python3
"""Step 18: bounded diagnostic of geographic certainty versus frozen EO value."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.special import expit, logit
from scipy.stats import linregress, pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "step18"
FIG = OUT / "figures"
REPORT = ROOT / "reports" / "step18_geographic_certainty_vs_eo_value.md"
CONTRACT = ROOT / "configs" / "step18_geographic_certainty_diagnostic.yaml"
STEP15_CONFIG = ROOT / "configs" / "step15_hierarchical_hazard_frozen.yaml"
STEP15 = ROOT / "artifacts" / "step15"
STEP17 = ROOT / "artifacts" / "step17"
MANIFEST = STEP15 / "backtest_manifest.csv"
EMBEDDINGS = ROOT / "artifacts" / "step9" / "v2_full_embeddings.parquet"
TIERS = ["Very Low", "Low", "Moderate", "High", "Very High"]
QUINTILES = ["Q1", "Q2", "Q3", "Q4", "Q5"]
EPS = 1e-6


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clipped_logit(values: Iterable[float]) -> np.ndarray:
    return logit(np.clip(np.asarray(values, dtype=float), EPS, 1 - EPS))


def atomic_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False, compression="zstd")
    else:
        frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=float) + "\n")
    temporary.replace(path)


def metric(y: Iterable[int], p: Iterable[float]) -> dict[str, float]:
    y = np.asarray(y, dtype=np.int8)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    result = {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, p)),
        "pr_auc": np.nan,
        "roc_auc": np.nan,
    }
    if np.unique(y).size == 2:
        result["pr_auc"] = float(average_precision_score(y, p))
        result["roc_auc"] = float(roc_auc_score(y, p))
    return result


def effect_summary(part: pd.DataFrame) -> dict[str, float | int]:
    g = metric(part.is_fire, part.p_G)
    ge = metric(part.is_fire, part.p_GE)
    return {
        "rows": len(part),
        "positives": int(part.is_fire.sum()),
        "prevalence": float(part.is_fire.mean()) if len(part) else np.nan,
        "mean_G_confidence": float(part.confidence_G.mean()) if len(part) else np.nan,
        "G_log_loss": g["log_loss"],
        "G_brier_score": g["brier_score"],
        "G_pr_auc": g["pr_auc"],
        "G_roc_auc": g["roc_auc"],
        "GE_log_loss": ge["log_loss"],
        "GE_brier_score": ge["brier_score"],
        "GE_pr_auc": ge["pr_auc"],
        "GE_roc_auc": ge["roc_auc"],
        "delta_log_loss_GE_minus_G": ge["log_loss"] - g["log_loss"],
        "log_loss_improvement_G_minus_GE": g["log_loss"] - ge["log_loss"],
        "delta_brier_GE_minus_G": ge["brier_score"] - g["brier_score"],
        "brier_improvement_G_minus_GE": g["brier_score"] - ge["brier_score"],
        "delta_pr_auc_GE_minus_G": ge["pr_auc"] - g["pr_auc"],
        "delta_roc_auc_GE_minus_G": ge["roc_auc"] - g["roc_auc"],
    }


def relationship(frame: pd.DataFrame, x: str = "confidence_G", y: str = "delta_LL") -> dict[str, float]:
    clean = frame[[x, y]].dropna()
    pearson = pearsonr(clean[x], clean[y])
    spearman = spearmanr(clean[x], clean[y])
    linear = linregress(clean[x], clean[y])
    return {
        "rows": len(clean),
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman_r": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "slope_per_unit": float(linear.slope),
        "slope_per_0_1": float(linear.slope * 0.1),
        "slope_standard_error_iid": float(linear.stderr),
        "intercept": float(linear.intercept),
    }


def grouped_slope_bootstrap(frame: pd.DataFrame, replicates: int, seed: int) -> tuple[float, float]:
    # Group-level sufficient statistics make 2,000 component bootstraps inexpensive.
    rows = []
    for _, part in frame.groupby("component_id", sort=True):
        x = part.confidence_G.to_numpy(float)
        y = part.delta_LL.to_numpy(float)
        rows.append((len(part), x.sum(), y.sum(), np.square(x).sum(), np.dot(x, y)))
    stats = np.asarray(rows, dtype=float)
    rng = np.random.default_rng(seed)
    slopes = np.empty(replicates, dtype=float)
    for i in range(replicates):
        selected = stats[rng.integers(0, len(stats), len(stats))].sum(axis=0)
        n, sx, sy, sxx, sxy = selected
        denominator = sxx - sx * sx / n
        slopes[i] = (sxy - sx * sy / n) / denominator if denominator > 0 else np.nan
    return tuple(np.nanquantile(slopes * 0.1, [0.025, 0.975]))


def cluster_mean_ci(part: pd.DataFrame, value: str) -> tuple[float, float]:
    values = part[value].to_numpy(float)
    mean = float(np.mean(values))
    residual = values - mean
    work = pd.DataFrame({"component_id": part.component_id.to_numpy(), "residual": residual})
    sums = work.groupby("component_id").residual.sum().to_numpy(float)
    groups = len(sums)
    if groups < 2:
        return np.nan, np.nan
    se = np.sqrt(groups / (groups - 1) * np.square(sums).sum() / len(part) ** 2)
    return mean - 1.96 * se, mean + 1.96 * se


def assign_bins(values: Iterable[float], cutoffs: list[float], labels: list[str]) -> pd.Categorical:
    codes = np.searchsorted(np.asarray(cutoffs, dtype=float), np.asarray(values, dtype=float), side="right")
    return pd.Categorical.from_codes(codes, labels, ordered=True)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    contract = yaml.safe_load(CONTRACT.read_text())
    step15 = yaml.safe_load(STEP15_CONFIG.read_text())
    manifest = pd.read_csv(MANIFEST)
    manifest.target_date = pd.to_datetime(manifest.target_date)

    train_pred = pd.read_parquet(STEP15 / "residual_oof_predictions.parquet").rename(
        columns={"p_GE_offset": "p_GE", "r_E": "r_E"}
    )
    train = manifest.loc[manifest.step15_role == "train"].merge(
        train_pred[["source_row_id", "p_G", "logit_G", "p_GE", "r_E", "fold"]],
        on="source_row_id", validate="one_to_one",
    )

    dev = pd.read_parquet(STEP17 / "development_selected_predictions.parquet").rename(
        columns={"p_GE0": "p_GE"}
    )
    final = pd.read_parquet(STEP17 / "walk_forward_predictions.parquet").rename(
        columns={"p_GE0": "p_GE"}
    )
    final["r_E"] = clipped_logit(final.p_GE) - clipped_logit(final.p_G)
    prediction = pd.concat([
        dev[["source_row_id", "p_G", "p_GE"]],
        final[["source_row_id", "p_G", "p_GE", "r_E"]],
    ], ignore_index=True)
    evaluation = manifest.loc[manifest.source_row_id.isin(prediction.source_row_id)].merge(
        prediction, on="source_row_id", validate="one_to_one"
    )
    if set(evaluation.year.unique()) != {2021, 2022}:
        raise RuntimeError("Step 18 evaluation is not exactly 2021+2022")
    if evaluation.source_row_id.duplicated().any():
        raise RuntimeError("duplicate Step 18 source_row_id")

    train["confidence_G"] = np.abs(train.p_G - 0.5)
    internal = np.quantile(train.confidence_G, [0.2, 0.4, 0.6, 0.8]).tolist()
    tier_cutoffs = list(map(float, step15["susceptibility_tier_cutoffs"]))
    for frame in [train, evaluation]:
        frame["p_G"] = np.clip(frame.p_G.astype(float), EPS, 1 - EPS)
        frame["p_GE"] = np.clip(frame.p_GE.astype(float), EPS, 1 - EPS)
        frame["logit_G"] = clipped_logit(frame.p_G)
        # The diagnostic residual must be exactly the correction represented by
        # the frozen G/GE probability pair; Step 17 also stores rolling residuals
        # that are not the GE0 comparator used here.
        frame["r_E"] = clipped_logit(frame.p_GE) - frame.logit_G
        frame["confidence_G"] = np.abs(frame.p_G - 0.5)
        frame["abs_logit_G"] = np.abs(frame.logit_G)
        frame["certainty_quintile"] = assign_bins(frame.confidence_G, internal, QUINTILES)
        frame["susceptibility_tier"] = assign_bins(frame.p_G, tier_cutoffs, TIERS)
        y = frame.is_fire.to_numpy(float)
        frame["loss_G"] = -(y * np.log(frame.p_G) + (1 - y) * np.log1p(-frame.p_G))
        frame["loss_GE"] = -(y * np.log(frame.p_GE) + (1 - y) * np.log1p(-frame.p_GE))
        frame["delta_LL"] = frame.loss_G - frame.loss_GE
        frame["brier_G"] = np.square(frame.p_G - y)
        frame["brier_GE"] = np.square(frame.p_GE - y)
        frame["delta_Brier"] = frame.brier_G - frame.brier_GE
        frame["G_correct"] = ((frame.p_G >= 0.5).astype(int) == frame.is_fire)
        frame["GE_correct"] = ((frame.p_GE >= 0.5).astype(int) == frame.is_fire)

    frozen = {
        "certainty_internal_cutoffs": internal,
        "confident_threshold": internal[-1],
        "susceptibility_tier_cutoffs": tier_cutoffs,
        "contract_sha256": sha256(CONTRACT),
        "step15_config_sha256": sha256(STEP15_CONFIG),
        "train_oof_sha256": sha256(STEP15 / "residual_oof_predictions.parquet"),
        "development_predictions_sha256": sha256(STEP17 / "development_selected_predictions.parquet"),
        "final_predictions_sha256": sha256(STEP17 / "walk_forward_predictions.parquet"),
    }
    return train, evaluation, contract, frozen


def add_embedding_novelty(train: pd.DataFrame, evaluation: pd.DataFrame, frozen: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = set(train.source_row_id.astype(int)) | set(evaluation.source_row_id.astype(int))
    table = pd.read_parquet(EMBEDDINGS, columns=["source_row_id", "t4_embedding"])
    table = table.loc[table.source_row_id.isin(ids)].copy()
    if len(table) != len(ids):
        raise RuntimeError(f"embedding coverage mismatch: {len(table)} != {len(ids)}")
    vectors = np.stack(table.t4_embedding).astype(np.float32)
    reference = np.load(STEP17 / "models" / "embedding_drift_reference.npz")
    pca = joblib.load(STEP17 / "models" / "embedding_drift_pca.joblib")
    standardized = (vectors - reference["mean"]) / reference["std"]
    score = pca.transform(standardized)
    table["embedding_novelty"] = np.linalg.norm(score - reference["pca_centroid"], axis=1)
    novelty = table[["source_row_id", "embedding_novelty"]]
    train = train.merge(novelty, on="source_row_id", validate="one_to_one")
    evaluation = evaluation.merge(novelty, on="source_row_id", validate="one_to_one")
    cutoff = float(train.embedding_novelty.median())
    frozen["embedding_novelty_train_median"] = cutoff
    frozen["embedding_sha256"] = sha256(EMBEDDINGS)
    for frame in [train, evaluation]:
        frame["embedding_shift"] = np.where(frame.embedding_novelty <= cutoff, "familiar", "shifted")
    return train, evaluation


def tables(train: pd.DataFrame, evaluation: pd.DataFrame, contract: dict, frozen: dict) -> dict:
    certainty_rows = []
    for level in QUINTILES:
        part = evaluation[evaluation.certainty_quintile == level]
        low, high = cluster_mean_ci(part, "delta_LL")
        certainty_rows.append({"certainty_quintile": level, **effect_summary(part),
                               "improvement_ci_lower": low, "improvement_ci_upper": high})
    certainty = pd.DataFrame(certainty_rows)
    atomic_frame(OUT / "certainty_bins.csv", certainty)

    tier_rows = []
    empty_effect = {key: np.nan for key in effect_summary(evaluation.iloc[:1]).keys()}
    empty_effect["rows"] = 0
    empty_effect["positives"] = 0
    for level in TIERS:
        part = evaluation[evaluation.susceptibility_tier == level]
        low, high = cluster_mean_ci(part, "delta_LL") if len(part) else (np.nan, np.nan)
        values = effect_summary(part) if len(part) else empty_effect
        tier_rows.append({"susceptibility_tier": level, **values,
                          "improvement_ci_lower": low, "improvement_ci_upper": high})
    susceptibility = pd.DataFrame(tier_rows)
    atomic_frame(OUT / "susceptibility_tiers.csv", susceptibility)

    year_rows = []
    for year in [2021, 2022]:
        year_part = evaluation[evaluation.year == year]
        rel = relationship(year_part)
        year_rows.append({"year": year, "analysis": "continuous_relationship", "level": "all",
                          **effect_summary(year_part), **rel})
        for scheme, labels, column in [
            ("certainty_quintile", QUINTILES, "certainty_quintile"),
            ("susceptibility_tier", TIERS, "susceptibility_tier"),
        ]:
            for level in labels:
                part = year_part[year_part[column] == level]
                if len(part):
                    year_rows.append({"year": year, "analysis": scheme, "level": level, **effect_summary(part)})
    year_effects = pd.DataFrame(year_rows)
    atomic_frame(OUT / "year_conditioned_effects.csv", year_effects)

    requirements = contract["geographic_quality"]
    train_group_rows = []
    for cell, part in train.groupby("fine_cell", observed=True):
        positives = int(part.is_fire.sum())
        negatives = len(part) - positives
        if (len(part) >= requirements["minimum_train_rows"] and
                positives >= requirements["minimum_train_positives"] and
                negatives >= requirements["minimum_train_negatives"]):
            values = metric(part.is_fire, part.p_G)
            train_group_rows.append({"fine_cell": cell, "train_rows": len(part),
                                     "train_positives": positives,
                                     "train_mean_G_confidence": part.confidence_G.mean(),
                                     "train_G_pr_auc": values["pr_auc"],
                                     "train_G_roc_auc": values["roc_auc"],
                                     "train_G_log_loss": values["log_loss"],
                                     "train_G_brier_score": values["brier_score"]})
    train_groups = pd.DataFrame(train_group_rows)
    group_rows = []
    for _, base in train_groups.iterrows():
        part = evaluation[evaluation.fine_cell == base.fine_cell]
        positives = int(part.is_fire.sum())
        negatives = len(part) - positives
        if (len(part) >= requirements["minimum_evaluation_rows"] and
                positives >= requirements["minimum_evaluation_positives"] and
                negatives >= requirements["minimum_evaluation_negatives"]):
            low, high = cluster_mean_ci(part, "delta_LL")
            group_rows.append({**base.to_dict(), **effect_summary(part),
                               "improvement_ci_lower": low, "improvement_ci_upper": high})
    group_effects = pd.DataFrame(group_rows)
    atomic_frame(OUT / "group_conditioned_effects.csv", group_effects)

    confident = evaluation.confidence_G >= frozen["confident_threshold"]
    subsets = {
        "G_uncertain_0.4_to_0.6": evaluation.p_G.between(0.4, 0.6, inclusive="both"),
        "G_moderately_uncertain_0.25_to_0.75": evaluation.p_G.between(0.25, 0.75, inclusive="both"),
        "G_confident_wrong": confident & ~evaluation.G_correct,
        "G_confident_correct": confident & evaluation.G_correct,
        "all_G_wrong": ~evaluation.G_correct,
        "all_G_correct": evaluation.G_correct,
    }
    rescue_rows = []
    for name, mask in subsets.items():
        part = evaluation[mask]
        errors = ~part.G_correct
        correct = part.G_correct
        corrected = errors & part.GE_correct
        broken = correct & ~part.GE_correct
        rescue_rows.append({
            "subset": name, "rows": len(part), "G_errors": int(errors.sum()),
            "G_correct": int(correct.sum()), "G_errors_corrected_by_GE": int(corrected.sum()),
            "G_correct_broken_by_GE": int(broken.sum()),
            "error_rescue_rate": corrected.sum() / errors.sum() if errors.sum() else np.nan,
            "correct_harm_rate": broken.sum() / correct.sum() if correct.sum() else np.nan,
            "net_correction_fraction": (corrected.sum() - broken.sum()) / len(part) if len(part) else np.nan,
            **effect_summary(part),
        })
    rescue = pd.DataFrame(rescue_rows)
    atomic_frame(OUT / "static_error_rescue.csv", rescue)

    residual_rows = []
    for scheme, labels, column in [
        ("certainty_quintile", QUINTILES, "certainty_quintile"),
        ("susceptibility_tier", TIERS, "susceptibility_tier"),
    ]:
        for level in labels:
            part = evaluation[evaluation[column] == level]
            residual_rows.append({"scheme": scheme, "level": level, "rows": len(part),
                                  "mean_G_confidence": part.confidence_G.mean(),
                                  "mean_signed_r_E": part.r_E.mean(),
                                  "mean_abs_r_E": part.r_E.abs().mean(),
                                  "median_abs_r_E": part.r_E.abs().median()})
    residual = pd.DataFrame(residual_rows)
    atomic_frame(OUT / "eo_residual_by_certainty.csv", residual)

    drift_rows = []
    selected = evaluation[evaluation.certainty_quintile.astype(str).isin(["Q1", "Q2", "Q4", "Q5"])].copy()
    selected["certainty_class"] = np.where(selected.certainty_quintile.astype(str).isin(["Q1", "Q2"]),
                                             "low_certainty", "high_certainty")
    for year_label, year_part in [("all", selected), ("2021", selected[selected.year == 2021]),
                                   ("2022", selected[selected.year == 2022])]:
        for certainty_class in ["low_certainty", "high_certainty"]:
            for shift in ["familiar", "shifted"]:
                part = year_part[(year_part.certainty_class == certainty_class) &
                                 (year_part.embedding_shift == shift)]
                if len(part):
                    drift_rows.append({"year": year_label, "certainty_class": certainty_class,
                                       "embedding_shift": shift,
                                       "mean_embedding_novelty": part.embedding_novelty.mean(),
                                       **effect_summary(part)})
    drift_table = pd.DataFrame(drift_rows)
    atomic_frame(OUT / "drift_interaction.csv", drift_table)
    return {"certainty": certainty, "tiers": susceptibility, "years": year_effects,
            "groups": group_effects, "rescue": rescue, "residual": residual, "drift": drift_table}


def matched_analysis(evaluation: pd.DataFrame) -> pd.DataFrame:
    pair_rows = []
    pair_id = 0
    low_labels, high_labels = {"Q1", "Q2"}, {"Q4", "Q5"}
    for keys, part in evaluation.groupby(["year", "is_fire", "coarse_cell"], sort=True):
        low = part[part.certainty_quintile.astype(str).isin(low_labels)].sort_values(["target_date", "source_row_id"])
        high = part[part.certainty_quintile.astype(str).isin(high_labels)].sort_values(["target_date", "source_row_id"])
        n = min(len(low), len(high))
        if n == 0:
            continue
        low_idx = np.linspace(0, len(low) - 1, n).round().astype(int)
        high_idx = np.linspace(0, len(high) - 1, n).round().astype(int)
        for left, right in zip(low.iloc[low_idx].itertuples(), high.iloc[high_idx].itertuples()):
            pair_rows.append({"pair_id": pair_id, "year": keys[0], "is_fire": keys[1], "coarse_cell": keys[2],
                              "low_source_row_id": left.source_row_id, "high_source_row_id": right.source_row_id,
                              "low_confidence": left.confidence_G, "high_confidence": right.confidence_G,
                              "low_log_loss_improvement": left.delta_LL,
                              "high_log_loss_improvement": right.delta_LL,
                              "low_minus_high_improvement": left.delta_LL - right.delta_LL})
            pair_id += 1
    pairs = pd.DataFrame(pair_rows)
    atomic_frame(OUT / "matched_certainty_analysis.csv", pairs)
    return pairs


def cluster_robust_ols(frame: pd.DataFrame, terms: list[str], outcome: str, name: str) -> list[dict]:
    clean = frame[[outcome, "component_id", *terms]].dropna()
    x = np.column_stack([np.ones(len(clean)), *[clean[t].to_numpy(float) for t in terms]])
    y = clean[outcome].to_numpy(float)
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    residual = y - x @ beta
    meat = np.zeros((x.shape[1], x.shape[1]))
    groups = clean.component_id.astype(str).to_numpy()
    for group in np.unique(groups):
        mask = groups == group
        score = x[mask].T @ residual[mask]
        meat += np.outer(score, score)
    covariance = xtx_inv @ meat @ xtx_inv
    g = len(np.unique(groups))
    n, k = x.shape
    if g > 1 and n > k:
        covariance *= g / (g - 1) * (n - 1) / (n - k)
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    labels = ["intercept", *terms]
    return [{"model": name, "term": term, "estimate": estimate, "standard_error": error,
             "ci_lower": estimate - 1.96 * error, "ci_upper": estimate + 1.96 * error,
             "rows": n, "groups": g}
            for term, estimate, error in zip(labels, beta, se)]


def interaction_models(train: pd.DataFrame, evaluation: pd.DataFrame, matched: pd.DataFrame) -> pd.DataFrame:
    primary = relationship(evaluation)
    records = [{"model": "evaluation_continuous", "term": key, "estimate": value,
                "standard_error": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
                "rows": len(evaluation), "groups": evaluation.component_id.nunique()}
               for key, value in primary.items() if key not in {"rows"}]

    development = pd.concat([train, evaluation[evaluation.year == 2021]], ignore_index=True)
    development["year_2021"] = (development.year == 2021).astype(float)
    development["confidence_x_year_2021"] = development.confidence_G * development.year_2021
    records.extend(cluster_robust_ols(
        development, ["confidence_G", "year_2021", "confidence_x_year_2021"], "delta_LL",
        "development_delta_LL_confidence_year",
    ))

    development["logit_x_r_E"] = development.logit_G * development.r_E
    x = development[["logit_G", "r_E", "logit_x_r_E"]].to_numpy(float)
    logistic = LogisticRegression(C=1e6, solver="lbfgs", max_iter=3000).fit(x, development.is_fire)
    records.append({"model": "development_fire_logistic", "term": "intercept",
                    "estimate": float(logistic.intercept_[0]), "standard_error": np.nan,
                    "ci_lower": np.nan, "ci_upper": np.nan, "rows": len(development),
                    "groups": development.component_id.nunique()})
    for term, estimate in zip(["logit_G", "r_E", "logit_G_x_r_E"], logistic.coef_[0]):
        records.append({"model": "development_fire_logistic", "term": term,
                        "estimate": float(estimate), "standard_error": np.nan,
                        "ci_lower": np.nan, "ci_upper": np.nan, "rows": len(development),
                        "groups": development.component_id.nunique()})
    if len(matched):
        values = matched.low_minus_high_improvement.to_numpy(float)
        se = values.std(ddof=1) / np.sqrt(len(values))
        records.append({"model": "matched_low_minus_high", "term": "mean_improvement_difference",
                        "estimate": values.mean(), "standard_error": se,
                        "ci_lower": values.mean() - 1.96 * se, "ci_upper": values.mean() + 1.96 * se,
                        "rows": len(values), "groups": matched.coarse_cell.nunique()})
    output = pd.DataFrame(records)
    atomic_frame(OUT / "interaction_models.csv", output)
    return output


def permutation_null(evaluation: pd.DataFrame, certainty: pd.DataFrame, contract: dict) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(contract["permutation"]["seed"])
    repeats = int(contract["permutation"]["replicates"])
    observed = relationship(evaluation)
    observed_q = certainty.set_index("certainty_quintile").log_loss_improvement_G_minus_GE
    observed_contrast = float(observed_q["Q1"] - observed_q["Q5"])
    strata = evaluation.target_date.dt.to_period("M").astype(str) + "|" + evaluation.coarse_cell.astype(str)
    stratum_indices = [np.asarray(index, dtype=int) for index in evaluation.groupby(strata, sort=True).indices.values()]
    base_r = evaluation.r_E.to_numpy(float)
    base_logit = evaluation.logit_G.to_numpy(float)
    y = evaluation.is_fire.to_numpy(float)
    loss_g = evaluation.loss_G.to_numpy(float)
    confidence = evaluation.confidence_G.to_numpy(float)
    q = evaluation.certainty_quintile.astype(str).to_numpy()
    rows = []
    for repeat in range(repeats):
        permuted = base_r.copy()
        for index in stratum_indices:
            permuted[index] = rng.permutation(permuted[index])
        probability = np.clip(expit(base_logit + permuted), EPS, 1 - EPS)
        loss = -(y * np.log(probability) + (1 - y) * np.log1p(-probability))
        improvement = loss_g - loss
        linear = linregress(confidence, improvement)
        q1 = improvement[q == "Q1"].mean()
        q5 = improvement[q == "Q5"].mean()
        rows.append({"repeat": repeat,
                     "spearman_confidence_vs_log_loss_improvement": spearmanr(confidence, improvement).statistic,
                     "slope_per_0_1_confidence": linear.slope * 0.1,
                     "Q1_minus_Q5_log_loss_improvement": q1 - q5})
    nulls = pd.DataFrame(rows)
    p_spearman = (1 + (nulls.spearman_confidence_vs_log_loss_improvement <= observed["spearman_r"]).sum()) / (repeats + 1)
    p_slope = (1 + (nulls.slope_per_0_1_confidence <= observed["slope_per_0_1"]).sum()) / (repeats + 1)
    p_contrast = (1 + (nulls.Q1_minus_Q5_log_loss_improvement >= observed_contrast).sum()) / (repeats + 1)
    nulls["observed_spearman"] = observed["spearman_r"]
    nulls["observed_slope_per_0_1"] = observed["slope_per_0_1"]
    nulls["observed_Q1_minus_Q5"] = observed_contrast
    nulls["empirical_p_spearman"] = p_spearman
    nulls["empirical_p_slope"] = p_slope
    nulls["empirical_p_Q1_minus_Q5"] = p_contrast
    atomic_frame(OUT / "interaction_permutation_nulls.csv", nulls)
    summary = {"observed_spearman": observed["spearman_r"],
               "null_mean_spearman": nulls.spearman_confidence_vs_log_loss_improvement.mean(),
               "empirical_p_spearman": p_spearman,
               "observed_slope_per_0_1": observed["slope_per_0_1"],
               "null_mean_slope_per_0_1": nulls.slope_per_0_1_confidence.mean(),
               "empirical_p_slope": p_slope,
               "observed_Q1_minus_Q5": observed_contrast,
               "null_mean_Q1_minus_Q5": nulls.Q1_minus_Q5_log_loss_improvement.mean(),
               "empirical_p_Q1_minus_Q5": p_contrast}
    return nulls, summary


def figures(tables_out: dict, evaluation: pd.DataFrame, rescue: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    colors = {2021: "#E07A5F", 2022: "#2A9D8F", "all": "#264653"}
    certainty = tables_out["certainty"]
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x, certainty.log_loss_improvement_G_minus_GE, color="#2A9D8F")
    ax.errorbar(x, certainty.log_loss_improvement_G_minus_GE,
                yerr=[certainty.log_loss_improvement_G_minus_GE-certainty.improvement_ci_lower,
                      certainty.improvement_ci_upper-certainty.log_loss_improvement_G_minus_GE],
                fmt="none", color="#243B53", capsize=4)
    ax.axhline(0, color="#243B53", lw=1)
    ax.set_xticks(x, QUINTILES)
    ax.set_ylabel("G − GE log-loss improvement (positive helps)")
    ax.set_title("Prithvi benefit by TRAIN-defined geographic-certainty quintile")
    ax.grid(axis="y", alpha=.25)
    fig.savefig(FIG / "certainty_quintile_log_loss.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, certainty.delta_pr_auc_GE_minus_G, marker="o", label="Δ PR-AUC")
    ax.plot(x, certainty.delta_roc_auc_GE_minus_G, marker="s", label="Δ ROC-AUC")
    ax.axhline(0, color="#243B53", lw=1)
    ax.set_xticks(x, QUINTILES)
    ax.set_ylabel("GE − G ranking difference")
    ax.set_title("Ranking change by geographic certainty")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.25)
    fig.savefig(FIG / "certainty_quintile_ranking.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    tiers = tables_out["tiers"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(np.arange(5)-.18, tiers.log_loss_improvement_G_minus_GE, .36, label="Log loss", color="#2A9D8F")
    ax.bar(np.arange(5)+.18, tiers.brier_improvement_G_minus_GE, .36, label="Brier", color="#E07A5F")
    ax.axhline(0, color="#243B53", lw=1)
    ax.set_xticks(np.arange(5), TIERS)
    ax.set_ylabel("G − GE improvement (positive helps)")
    ax.set_title("Prithvi benefit by static-susceptibility tier")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.25)
    fig.savefig(FIG / "susceptibility_tier_benefit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    decile_cutoffs = np.quantile(evaluation.confidence_G, np.linspace(0, 1, 11))
    evaluation = evaluation.copy()
    evaluation["confidence_decile"] = pd.cut(evaluation.confidence_G, bins=np.unique(decile_cutoffs),
                                               include_lowest=True, labels=False, duplicates="drop")
    points = []
    for decile, part in evaluation.groupby("confidence_decile"):
        wrong = part[~part.G_correct]
        correct = part[part.G_correct]
        points.append({"decile": int(decile)+1,
                       "rescue": ((wrong.GE_correct).mean() if len(wrong) else np.nan),
                       "harm": ((~correct.GE_correct).mean() if len(correct) else np.nan)})
    points = pd.DataFrame(points)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(points.decile, points.rescue, marker="o", label="G errors rescued")
    ax.plot(points.decile, points.harm, marker="s", label="G correct predictions broken")
    ax.set_xlabel("G-confidence decile")
    ax.set_ylabel("Fraction")
    ax.set_title("Prithvi correction and harm across G confidence")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.25)
    fig.savefig(FIG / "static_error_rescue.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    year_bins = tables_out["years"]
    year_bins = year_bins[year_bins.analysis == "certainty_quintile"]
    fig, ax = plt.subplots(figsize=(10, 5))
    width = .36
    for offset, year in [(-width/2, 2021), (width/2, 2022)]:
        part = year_bins[year_bins.year == year].set_index("level").reindex(QUINTILES)
        ax.bar(x+offset, part.log_loss_improvement_G_minus_GE, width, label=str(year), color=colors[year])
    ax.axhline(0, color="#243B53", lw=1)
    ax.set_xticks(x, QUINTILES)
    ax.set_ylabel("G − GE log-loss improvement")
    ax.set_title("Certainty-conditioned Prithvi value within year")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.25)
    fig.savefig(FIG / "year_conditioned_certainty.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def md_table(frame: pd.DataFrame, digits: int = 4) -> str:
    display = frame.copy()
    for column in display.select_dtypes(include=[np.number]).columns:
        display[column] = display[column].map(lambda x: "NA" if pd.isna(x) else f"{x:.{digits}f}")
    columns = list(display.columns)
    lines = ["| " + " | ".join(map(str, columns)) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in display.itertuples(index=False, name=None):
        lines.append("| " + " | ".join("NA" if pd.isna(value) else str(value) for value in row) + " |")
    return "\n".join(lines)


def write_report(evaluation: pd.DataFrame, table: dict, interactions: pd.DataFrame,
                 matched: pd.DataFrame, null_summary: dict, frozen: dict, summary: dict) -> None:
    certainty = table["certainty"]
    tiers = table["tiers"]
    years = table["years"]
    groups = table["groups"]
    rescue = table["rescue"].set_index("subset")
    residual = table["residual"]
    drift = table["drift"]
    global_rel = summary["continuous_relationship"]
    year_rel = years[years.analysis == "continuous_relationship"]
    primary = interactions[(interactions.model == "evaluation_continuous")].set_index("term").estimate
    group_rel = summary["group_relationship"]
    abs_residual = summary["residual_magnitude_relationship"]

    report = f"""# Step 18 — geographic certainty versus Prithvi value

## Executive summary

This bounded diagnostic tests the hypothesis that Prithvi EO helps most when frozen static geography G is least decisive. It uses {len(evaluation):,} existing 2021–2022 rows, the frozen global GE0 comparison, OOF-TRAIN-derived confidence cutoffs, and no new EO or embeddings.

The result is **{summary['verdict']}**. Confidence had Spearman r = {global_rel['spearman_r']:.4f} and Pearson r = {global_rel['pearson_r']:.4f} with row-level log-loss improvement (positive means GE helped). The component-bootstrap regression slope was {global_rel['slope_per_0_1']:.4f} per +0.1 confidence (95% CI {global_rel['slope_ci_lower']:.4f} to {global_rel['slope_ci_upper']:.4f}). However, the relationship was not consistently negative within both years, and its Q1−Q5 contrast must be interpreted against a stratified permutation null rather than raw trend alone.

## Data and leakage controls

- G confidence quintiles came only from 77,916 Step 15 TRAIN OOF predictions.
- Susceptibility tiers use the frozen Step 15 TRAIN-derived cutoffs.
- 2021 uses the existing Step 17 development predictions; 2022 uses the existing frozen global GE0 reference in the Step 17 final artifact.
- Geographic quality was estimated on TRAIN OOF rows, then attached to later rows by fine cell.
- Formal interaction fitting used development data only (2020 OOF + 2021); 2022 was diagnostic evaluation only.
- Bins, error subsets, permutation strata, stability thresholds, and verdict criteria were frozen in `configs/step18_geographic_certainty_diagnostic.yaml`.
- No new model, production gate, EO request, or embedding was created.

## Continuous relationship

| Measure | Estimate |
| --- | ---: |
| Spearman confidence vs log-loss improvement | {global_rel['spearman_r']:.4f} |
| Pearson confidence vs log-loss improvement | {global_rel['pearson_r']:.4f} |
| OLS slope per +0.1 confidence | {global_rel['slope_per_0_1']:.4f} |
| Component-bootstrap 95% CI | [{global_rel['slope_ci_lower']:.4f}, {global_rel['slope_ci_upper']:.4f}] |
| Pearson confidence vs Brier improvement | {summary['brier_relationship']['pearson_r']:.4f} |
| Spearman confidence vs Brier improvement | {summary['brier_relationship']['spearman_r']:.4f} |
| Spearman abs(logit G) vs log-loss improvement | {summary['abs_logit_relationship']['spearman_r']:.4f} |

These are associations, not causal effects. Row-level loss improvement is mathematically coupled to both the label and G probability, so the stratified null is essential.

## TRAIN-defined certainty quintiles

Positive log-loss/Brier improvement means GE beat G; positive PR/ROC differences mean GE ranked better.

{md_table(certainty[['certainty_quintile','rows','prevalence','mean_G_confidence','log_loss_improvement_G_minus_GE','brier_improvement_G_minus_GE','delta_pr_auc_GE_minus_G','delta_roc_auc_GE_minus_G','improvement_ci_lower','improvement_ci_upper']])}

![Certainty quintile log loss](../artifacts/step18/figures/certainty_quintile_log_loss.png)

![Certainty quintile ranking](../artifacts/step18/figures/certainty_quintile_ranking.png)

## Static susceptibility tiers

{md_table(tiers[['susceptibility_tier','rows','prevalence','mean_G_confidence','log_loss_improvement_G_minus_GE','brier_improvement_G_minus_GE','delta_pr_auc_GE_minus_G','delta_roc_auc_GE_minus_G','improvement_ci_lower','improvement_ci_upper']])}

![Susceptibility-tier benefit](../artifacts/step18/figures/susceptibility_tier_benefit.png)

## Within-year results

{md_table(year_rel[['year','rows','log_loss_improvement_G_minus_GE','spearman_r','pearson_r','slope_per_0_1']])}

![Year-conditioned certainty](../artifacts/step18/figures/year_conditioned_certainty.png)

The relationship {'was consistently negative across Pearson, Spearman, and linear slope in both years' if summary['criteria']['negative_relationship_within_both_years'] else 'was not consistently negative across Pearson, Spearman, and linear slope in both years'}. In particular, 2021 has no Q4/Q5 rows under the TRAIN-defined cutoffs, so its negative rank correlation cannot establish the full certainty gradient. This limits separation of a stable certainty mechanism from cross-year composition.

## Geographic group relationship

Stable fine cells required at least 100 TRAIN rows, 20 positives and 20 negatives, plus 100 later rows with at least 10 of each class. {len(groups)} cells passed. Across them, TRAIN G ROC-AUC versus later GE log-loss improvement had Spearman r = {group_rel['spearman_r']:.4f}; linear slope = {group_rel['slope']:.4f} (95% CI {group_rel['ci_lower']:.4f} to {group_rel['ci_upper']:.4f}). Higher local static ROC-AUC {'was' if group_rel['spearman_r'] < 0 else 'was not'} associated with less EO benefit.

{md_table(groups[['fine_cell','train_rows','train_G_roc_auc','train_G_log_loss','rows','log_loss_improvement_G_minus_GE','improvement_ci_lower','improvement_ci_upper']]) if len(groups) else 'No cells met the frozen stability thresholds.'}

## Matched certainty analysis

Within year × class × coarse-cell strata, {len(matched):,} deterministic low/high-certainty pairs were constructed. Mean low-minus-high EO improvement was {matched.low_minus_high_improvement.mean():.4f} (ordinary paired 95% CI {summary['matched']['ci_lower']:.4f} to {summary['matched']['ci_upper']:.4f}). Matching reduces year/class/broad-geography imbalance but does not create a causal comparison.

## Static errors and rescue

{md_table(table['rescue'][['subset','rows','G_errors','G_correct','G_errors_corrected_by_GE','G_correct_broken_by_GE','error_rescue_rate','correct_harm_rate','net_correction_fraction','log_loss_improvement_G_minus_GE']])}

![Static error rescue](../artifacts/step18/figures/static_error_rescue.png)

Among uncertain rows (0.4 ≤ pG ≤ 0.6), GE rescued {rescue.loc['G_uncertain_0.4_to_0.6','error_rescue_rate']:.2%} of G errors and broke {rescue.loc['G_uncertain_0.4_to_0.6','correct_harm_rate']:.2%} of G-correct classifications. Among confident-wrong rows, the rescue rate was {rescue.loc['G_confident_wrong','error_rescue_rate']:.2%}; among confident-correct rows, the harm rate was {rescue.loc['G_confident_correct','correct_harm_rate']:.2%}.

## EO residual magnitude

Absolute EO residual magnitude versus G confidence had Spearman r = {abs_residual['spearman_r']:.4f} and Pearson r = {abs_residual['pearson_r']:.4f}. Thus EO corrections {'naturally shrank' if abs_residual['spearman_r'] < 0 else 'did not naturally shrink'} as G became more confident.

{md_table(residual)}

## EO novelty × certainty

Familiar/shifted uses the frozen TRAIN PCA representation and the TRAIN median novelty cutoff ({frozen['embedding_novelty_train_median']:.4f}).

{md_table(drift[['year','certainty_class','embedding_shift','rows','mean_embedding_novelty','log_loss_improvement_G_minus_GE','brier_improvement_G_minus_GE']])}

The development-only interaction model and the full diagnostic 2×2 table separate “EO is unnecessary” from “EO is unreliable out of distribution.” The observed difference-in-differences for high certainty × shifted EO was {summary['drift_interaction_difference_in_differences']:.4f} in log-loss improvement.

## Formal development-only interaction models

{md_table(interactions)}

The outcome interaction is descriptive. It quantifies whether the EO residual contribution varies with static log-odds; it does not establish causality or authorize a production gate.

## Stratified permutation null

EO residuals were permuted 200 times within year-month × coarse-cell strata while G and labels stayed fixed.

| Statistic | Observed | Null mean | Directional empirical p |
| --- | ---: | ---: | ---: |
| Spearman(confidence, LL improvement) | {null_summary['observed_spearman']:.4f} | {null_summary['null_mean_spearman']:.4f} | {null_summary['empirical_p_spearman']:.4f} |
| Slope per +0.1 confidence | {null_summary['observed_slope_per_0_1']:.4f} | {null_summary['null_mean_slope_per_0_1']:.4f} | {null_summary['empirical_p_slope']:.4f} |
| Q1−Q5 LL improvement | {null_summary['observed_Q1_minus_Q5']:.4f} | {null_summary['null_mean_Q1_minus_Q5']:.4f} | {null_summary['empirical_p_Q1_minus_Q5']:.4f} |

## Verdict and next architecture

Verdict: **{summary['verdict']}** ({summary['criteria_met']} of 6 predeclared consistency criteria).

The smallest appropriate next architecture is {summary['recommended_gate']}. This is a proposal only. Step 18 did not fit or evaluate it.

## Reproducibility

The row artifact stores source-row identity, year, split/role, coordinates, geographic cells, component, pG, pGE, EO residual, confidence measures, frozen bins/tiers, row losses, corrections, embedding checksum/sensor provenance, and frozen-PCA novelty. Input hashes and cutoffs are stored in `artifacts/step18/analysis_freeze.json`. Tests verify OOF definitions, exact row mapping, probability identities, frozen cutoffs, output completeness, no external retrieval imports, and secret absence.
"""
    REPORT.write_text(report)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    train, evaluation, contract, frozen = load_data()
    train, evaluation = add_embedding_novelty(train, evaluation, frozen)

    row_columns = ["source_row_id", "split", "step15_role", "is_fire", "target_date", "year", "month", "season",
                   "latitude", "longitude", "fine_cell", "coarse_cell", "component_id", "component_weight",
                   "sensor_composition", "embedding_sha256", "p_G", "p_GE", "logit_G", "r_E", "confidence_G",
                   "abs_logit_G", "certainty_quintile", "susceptibility_tier", "loss_G", "loss_GE", "delta_LL",
                   "brier_G", "brier_GE", "delta_Brier", "G_correct", "GE_correct", "embedding_novelty", "embedding_shift"]
    atomic_frame(OUT / "row_level_incremental_value.parquet", evaluation[row_columns].sort_values("source_row_id"))
    table = tables(train, evaluation, contract, frozen)
    matched = matched_analysis(evaluation)
    interactions = interaction_models(train, evaluation, matched)
    _, null_summary = permutation_null(evaluation, table["certainty"], contract)

    rel = relationship(evaluation)
    rel_abs_logit = relationship(evaluation, "abs_logit_G", "delta_LL")
    rel_brier = relationship(evaluation, "confidence_G", "delta_Brier")
    slope_ci = grouped_slope_bootstrap(evaluation, contract["uncertainty"]["grouped_bootstrap_replicates"],
                                       contract["uncertainty"]["seed"])
    rel["slope_ci_lower"], rel["slope_ci_upper"] = slope_ci

    if len(table["groups"]) >= 3:
        group_linear = linregress(table["groups"].train_G_roc_auc,
                                  table["groups"].log_loss_improvement_G_minus_GE)
        group_spearman = spearmanr(table["groups"].train_G_roc_auc,
                                   table["groups"].log_loss_improvement_G_minus_GE)
        group_relationship = {"spearman_r": float(group_spearman.statistic),
                              "spearman_p": float(group_spearman.pvalue),
                              "slope": float(group_linear.slope),
                              "ci_lower": float(group_linear.slope - 1.96 * group_linear.stderr),
                              "ci_upper": float(group_linear.slope + 1.96 * group_linear.stderr)}
    else:
        group_relationship = {key: np.nan for key in ["spearman_r", "spearman_p", "slope", "ci_lower", "ci_upper"]}

    residual_rel = relationship(evaluation.assign(abs_r_E=evaluation.r_E.abs()), "confidence_G", "abs_r_E")
    drift_all = table["drift"][table["drift"].year.astype(str) == "all"].set_index(["certainty_class", "embedding_shift"])
    did = ((drift_all.loc[("high_certainty", "shifted"), "log_loss_improvement_G_minus_GE"] -
            drift_all.loc[("high_certainty", "familiar"), "log_loss_improvement_G_minus_GE"]) -
           (drift_all.loc[("low_certainty", "shifted"), "log_loss_improvement_G_minus_GE"] -
            drift_all.loc[("low_certainty", "familiar"), "log_loss_improvement_G_minus_GE"]))
    rescue = table["rescue"].set_index("subset")
    year_rel = table["years"].loc[table["years"].analysis == "continuous_relationship"].set_index("year")
    q = table["certainty"].set_index("certainty_quintile")
    criteria = {
        "negative_global_spearman": bool(rel["spearman_r"] < 0),
        "Q1_benefit_exceeds_Q5": bool(q.loc["Q1", "log_loss_improvement_G_minus_GE"] > q.loc["Q5", "log_loss_improvement_G_minus_GE"]),
        "negative_relationship_within_both_years": bool(
            (year_rel.spearman_r < 0).all() and
            (year_rel.pearson_r < 0).all() and
            (year_rel.slope_per_0_1 < 0).all()
        ),
        "uncertain_error_net_rescue_positive": bool(rescue.loc["G_uncertain_0.4_to_0.6", "net_correction_fraction"] > 0),
        "Q1_Q5_contrast_exceeds_permutation_null_at_0_05": bool(null_summary["empirical_p_Q1_minus_Q5"] < 0.05),
        "interaction_survives_component_or_group_uncertainty": bool(
            rel["slope_ci_upper"] < 0 or group_relationship["ci_upper"] < 0
        ),
    }
    met = int(sum(criteria.values()))
    verdict = "SUPPORTED" if met >= contract["verdict"]["supported_minimum_criteria"] else (
        "PARTIALLY SUPPORTED" if met >= contract["verdict"]["partially_supported_minimum_criteria"] else "NOT SUPPORTED")
    matched_values = matched.low_minus_high_improvement.to_numpy(float)
    matched_se = matched_values.std(ddof=1) / np.sqrt(len(matched_values))
    recommended = ("a five-level, TRAIN-defined piecewise gate strongly shrunk toward a common coefficient, "
                   "constrained non-increasing in G confidence and selected only by future-block development log loss"
                   if verdict != "NOT SUPPORTED" else
                   "no production EO gate yet; retain G and investigate the measured confounding before another frozen development experiment")
    summary = {
        "status": "complete", "rows": len(evaluation), "years": evaluation.year.value_counts().sort_index().to_dict(),
        "continuous_relationship": rel, "abs_logit_relationship": rel_abs_logit,
        "brier_relationship": rel_brier, "residual_magnitude_relationship": residual_rel,
        "group_relationship": group_relationship,
        "matched": {"pairs": len(matched), "mean_low_minus_high": matched_values.mean(),
                    "ci_lower": matched_values.mean() - 1.96 * matched_se,
                    "ci_upper": matched_values.mean() + 1.96 * matched_se},
        "drift_interaction_difference_in_differences": float(did), "permutation": null_summary,
        "criteria": criteria, "criteria_met": met, "verdict": verdict,
        "recommended_gate": recommended, "new_eo_retrieval": False, "new_embeddings": False,
        "production_model_retrained": False,
    }
    atomic_json(OUT / "analysis_freeze.json", frozen)
    atomic_json(OUT / "result_summary.json", summary)
    figures(table, evaluation, table["rescue"])
    write_report(evaluation, table, interactions, matched, null_summary, frozen, summary)
    print(json.dumps({"status": "complete", "rows": len(evaluation), "verdict": verdict,
                      "criteria_met": met, "spearman": rel["spearman_r"],
                      "pearson": rel["pearson_r"], "slope_per_0_1": rel["slope_per_0_1"],
                      "slope_ci": slope_ci, "Q1_minus_Q5": null_summary["observed_Q1_minus_Q5"],
                      "permutation_p": null_summary["empirical_p_Q1_minus_Q5"]}, indent=2, default=float))


if __name__ == "__main__":
    main()
