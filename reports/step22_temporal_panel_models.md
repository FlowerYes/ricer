# Step 22 — temporal panel models

## Executive summary

The frozen same-cell temporal experiment is complete. Models were selected using 224 TRAIN risk sets from 2020 and 100 VALIDATION risk sets from 2021 before the 23-risk-set 2022 TEST was opened once. No EO retrieval, new embedding generation, Prithvi fine-tuning, static geography, or timing-uncertain weather feature entered A/B/C.

Final verdict: **MULTIMODAL TEMPORAL SIGNAL**.

## Task and data

The task is to rank one recorded fire date above same-cell, same-year recorded no-fire controls. The frozen cohort contains 347 risk sets and 1,613 rows. Each case has weight 1 and its controls share total weight 1. All risk sets and fire components are split atomically by year.

## Feature limitation

A_TEMPORAL_TABULAR uses only `day_of_week, day_of_year, is_holiday, is_weekend, month, season, year`. These are the only features currently marked timing-safe; all 170 weather/environment variables remain excluded because their prediction-time anchor is unresolved. CAL uses the same calendar inputs in a lower-capacity logistic model. B uses only the frozen eo_contract_v2 192-D Prithvi T4 embedding.

## Matched metrics

| split | model | risk_sets | top1_count | top1 | mrr | concordance | pr_auc | roc_auc | log_loss | brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation | RANDOM | 100.00000 | 25.30437 | 0.25304 | 0.50509 | 0.50000 | NA | 0.50000 | NA | NA |
| validation | GEO | 100.00000 | 25.30437 | 0.25304 | 0.50509 | 0.50000 | 0.50000 | 0.50000 | 0.88980 | 0.32486 |
| validation | CAL | 100.00000 | 34.00000 | 0.34000 | 0.53887 | 0.52100 | 0.52186 | 0.47641 | 0.90405 | 0.32863 |
| validation | A | 100.00000 | 35.67143 | 0.35671 | 0.57063 | 0.57474 | 0.54744 | 0.51754 | 0.88792 | 0.32408 |
| validation | B | 100.00000 | 36.54444 | 0.36544 | 0.59653 | 0.61490 | 0.52168 | 0.52114 | 0.88680 | 0.32387 |
| validation | C | 100.00000 | 43.58333 | 0.43583 | 0.63638 | 0.66602 | 0.54358 | 0.52612 | 0.88722 | 0.32395 |
| test | RANDOM | 23.00000 | 6.80119 | 0.29570 | 0.55423 | 0.50000 | NA | 0.50000 | NA | NA |
| test | GEO | 23.00000 | 6.80119 | 0.29570 | 0.55423 | 0.50000 | 0.50000 | 0.50000 | 0.83544 | 0.30688 |
| test | CAL | 23.00000 | 11.00000 | 0.47826 | 0.68043 | 0.60176 | 0.54762 | 0.53262 | 0.80663 | 0.29444 |
| test | A | 23.00000 | 10.09286 | 0.43882 | 0.64749 | 0.61102 | 0.55071 | 0.53137 | 0.83207 | 0.30546 |
| test | B | 23.00000 | 9.41667 | 0.40942 | 0.64058 | 0.62733 | 0.58592 | 0.51956 | 0.83255 | 0.30565 |
| test | C | 23.00000 | 11.83333 | 0.51449 | 0.70284 | 0.68530 | 0.59980 | 0.53688 | 0.83232 | 0.30557 |

![Matched metrics](../artifacts/step22/figures/test_matched_metrics.png)

Random expected top-1 is computed per set as `1 / set_size`; ties receive random-order expected credit. Matched top-1, MRR, and pairwise concordance are primary. Global probability metrics use risk-set-balanced weights and within-set normalized scores.

## Risk-set bootstrap

| comparison | metric | observed | ci_lower | ci_upper | replicates | risk_sets |
| --- | --- | --- | --- | --- | --- | --- |
| B-A | top1 | -0.02940 | -0.19203 | 0.13903 | 2000.00000 | 23.00000 |
| B-A | mrr | -0.00691 | -0.12359 | 0.11063 | 2000.00000 | 23.00000 |
| B-A | concordance | 0.01630 | -0.15222 | 0.17935 | 2000.00000 | 23.00000 |
| C-A | top1 | 0.07567 | -0.06317 | 0.21804 | 2000.00000 | 23.00000 |
| C-A | mrr | 0.05534 | -0.04883 | 0.15353 | 2000.00000 | 23.00000 |
| C-A | concordance | 0.07428 | -0.07980 | 0.22464 | 2000.00000 | 23.00000 |
| C-B | top1 | 0.10507 | 0.02174 | 0.21014 | 2000.00000 | 23.00000 |
| C-B | mrr | 0.06226 | 0.01266 | 0.12258 | 2000.00000 | 23.00000 |
| C-B | concordance | 0.05797 | 0.00362 | 0.12138 | 2000.00000 | 23.00000 |
| A-RANDOM | top1 | 0.14312 | 0.04348 | 0.24964 | 2000.00000 | 23.00000 |
| A-RANDOM | mrr | 0.09326 | 0.02141 | 0.17022 | 2000.00000 | 23.00000 |
| A-RANDOM | concordance | 0.11102 | 0.00595 | 0.21429 | 2000.00000 | 23.00000 |
| B-RANDOM | top1 | 0.11372 | -0.01705 | 0.25327 | 2000.00000 | 23.00000 |
| B-RANDOM | mrr | 0.08635 | -0.00941 | 0.18197 | 2000.00000 | 23.00000 |
| B-RANDOM | concordance | 0.12733 | -0.00906 | 0.24924 | 2000.00000 | 23.00000 |
| C-RANDOM | top1 | 0.21879 | 0.06262 | 0.37097 | 2000.00000 | 23.00000 |
| C-RANDOM | mrr | 0.14861 | 0.03710 | 0.25266 | 2000.00000 | 23.00000 |
| C-RANDOM | concordance | 0.18530 | 0.03261 | 0.31885 | 2000.00000 | 23.00000 |

The paired bootstrap resampled the 23 TEST risk sets 2,000 times. Wide intervals are expected and constrain interpretation.

## Permutation controls

| model | null_top1_mean | null_mrr_mean | null_concordance_mean | real_top1 | real_mrr | real_concordance | p_top1 | p_mrr | p_concordance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.28752 | 0.52465 | 0.50630 | 0.35671 | 0.57063 | 0.57474 | 0.07843 | 0.05882 | 0.01961 |
| B | 0.26271 | 0.51255 | 0.50662 | 0.36544 | 0.59653 | 0.61490 | 0.03922 | 0.01961 | 0.03922 |

Each null selects a random TRAIN case within every fixed risk set, retrains the frozen A/B configuration, and evaluates against unchanged 2021 labels. Geography, dates, features, and membership remain fixed.

## 2021 versus 2022

![Validation vs TEST](../artifacts/step22/figures/validation_test_concordance.png)

Validation provides the larger development result; TEST is a small out-of-time confirmation and is not pooled with validation.

## Pairwise signed-orientation diagnostic

| model | validation_roc_auc | validation_accuracy | test_roc_auc | test_accuracy | mean_embedding_distance |
| --- | --- | --- | --- | --- | --- |
| A | 0.57057 | 0.54617 | 0.52165 | 0.46377 | NA |
| B | 0.56594 | 0.54617 | 0.40068 | 0.36232 | 2.40978 |

The case-control difference orientation was deterministically randomized before fitting. B dimensions are not assigned physical meaning. Euclidean embedding distance is descriptive only.

## Event capture

| split | model | top_fraction | risk_sets | event_hit_count | event_hit_rate |
| --- | --- | --- | --- | --- | --- |
| validation | GEO | 0.05000 | 100.00000 | 100.00000 | 1.00000 |
| validation | GEO | 0.10000 | 100.00000 | 100.00000 | 1.00000 |
| validation | GEO | 0.20000 | 100.00000 | 100.00000 | 1.00000 |
| validation | CAL | 0.05000 | 100.00000 | 34.00000 | 0.34000 |
| validation | CAL | 0.10000 | 100.00000 | 34.00000 | 0.34000 |
| validation | CAL | 0.20000 | 100.00000 | 37.00000 | 0.37000 |
| validation | A | 0.05000 | 100.00000 | 67.00000 | 0.67000 |
| validation | A | 0.10000 | 100.00000 | 67.00000 | 0.67000 |
| validation | A | 0.20000 | 100.00000 | 67.00000 | 0.67000 |
| validation | B | 0.05000 | 100.00000 | 58.00000 | 0.58000 |
| validation | B | 0.10000 | 100.00000 | 58.00000 | 0.58000 |
| validation | B | 0.20000 | 100.00000 | 67.00000 | 0.67000 |
| validation | C | 0.05000 | 100.00000 | 53.00000 | 0.53000 |
| validation | C | 0.10000 | 100.00000 | 53.00000 | 0.53000 |
| validation | C | 0.20000 | 100.00000 | 56.00000 | 0.56000 |
| test | GEO | 0.05000 | 23.00000 | 23.00000 | 1.00000 |
| test | GEO | 0.10000 | 23.00000 | 23.00000 | 1.00000 |
| test | GEO | 0.20000 | 23.00000 | 23.00000 | 1.00000 |
| test | CAL | 0.05000 | 23.00000 | 11.00000 | 0.47826 |
| test | CAL | 0.10000 | 23.00000 | 11.00000 | 0.47826 |
| test | CAL | 0.20000 | 23.00000 | 12.00000 | 0.52174 |
| test | A | 0.05000 | 23.00000 | 21.00000 | 0.91304 |
| test | A | 0.10000 | 23.00000 | 21.00000 | 0.91304 |
| test | A | 0.20000 | 23.00000 | 21.00000 | 0.91304 |
| test | B | 0.05000 | 23.00000 | 15.00000 | 0.65217 |
| test | B | 0.10000 | 23.00000 | 15.00000 | 0.65217 |
| test | B | 0.20000 | 23.00000 | 16.00000 | 0.69565 |
| test | C | 0.05000 | 23.00000 | 15.00000 | 0.65217 |
| test | C | 0.10000 | 23.00000 | 15.00000 | 0.65217 |
| test | C | 0.20000 | 23.00000 | 16.00000 | 0.69565 |

## Examples

| example_type | risk_set_id | cell_id | fire_date | control_dates | scores_A | case_rank_A | scores_B | case_rank_B | scores_C | case_rank_C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strongest_correct_B | event_000277|g10km_r389_c-54|225 | g10km_r389_c-54 | 2022-07-13 | ["2022-06-05"] | [-0.00012174, -0.00012174] | 1.00000 | [0.01806885, -0.03573411] | 1.00000 | [0.5080685, 0.4919315] | 1.00000 |
| strongest_incorrect_B | event_000272|g10km_r350_c-78|1033 | g10km_r350_c-78 | 2022-03-10 | ["2022-03-25", "2022-03-29", "2022-04-08", "2022-05-25"] | [0.0241915, 0.0241915, 0.0241915, -0.00012174, -0.00012174] | 1.00000 | [-0.03573411, 0.00525425, 0.00525425, 0.03207888, 0.03207888] | 5.00000 | [0.19563039, 0.20043589, 0.20043589, 0.20174891, 0.20174891] | 5.00000 |
| largest_A_B_rank_disagreement | event_000277|g10km_r389_c-55|716 | g10km_r389_c-55 | 2022-07-13 | ["2022-06-02", "2022-06-02", "2022-06-10", "2022-06-13"] | [-0.00012174, -0.00012174, -0.00012174, -0.00012174, -0.00012174] | 1.00000 | [0.01806885, -0.03573411, -0.02165819, 0.00525425, 0.00525425] | 1.00000 | [0.20287013, 0.19643404, 0.19808455, 0.20130564, 0.20130564] | 1.00000 |

Examples were selected after metrics were frozen by deterministic rules spanning strongest B success, strongest B failure, fusion rescue when available, and maximum A/B disagreement.

## Frozen model definitions

```json
{
  "CAL": {
    "model": "CAL",
    "trial": 1,
    "C": 0.01,
    "risk_sets": 100,
    "top1_count": 34.0,
    "top1": 0.34,
    "mrr": 0.5388690476190476,
    "concordance": 0.5209960317460317,
    "pr_auc": 0.5218625828230672,
    "roc_auc": 0.4764114285714292,
    "log_loss": 0.9040476638428251,
    "brier_score": 0.32862922446170856,
    "model_path": "artifacts/step22/models/CAL_logistic.joblib",
    "model_sha256": "b417a1ad1f84935d022a2e893a7ad4f0ad5dd3372c0f374ecd53c15f8b2f2544",
    "preprocessor_path": "artifacts/step22/models/CAL_preprocessor.joblib",
    "preprocessor_sha256": "9a6b918e55575f17e3cdd20c0fd4bbd1af6e2d0e6b9fe137e8937ca76acf5ad8"
  },
  "A": {
    "model": "A",
    "trial": 20,
    "best_iteration": 0,
    "max_depth": 4,
    "eta": 0.05,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.05,
    "reg_lambda": 3.0,
    "risk_sets": 100,
    "top1_count": 35.671428571428564,
    "top1": 0.35671428571428565,
    "mrr": 0.5706325963718821,
    "concordance": 0.5747440476190476,
    "pr_auc": 0.5474385936336857,
    "roc_auc": 0.5175390674603182,
    "log_loss": 0.887920380976294,
    "brier_score": 0.32407730730544027,
    "model_path": "artifacts/step22/models/A_temporal_tabular.json",
    "model_sha256": "a4772d2f3d40b7d63493cbc4bcee1e1ab613eeb5ddafeefe8d1aaea4deb3c171",
    "preprocessor_path": "artifacts/step22/models/A_preprocessor.joblib",
    "preprocessor_sha256": "e370414b821b206fc9798cad51274b639ae43bfebf07f519c0da77780368ab14"
  },
  "B": {
    "model": "B",
    "trial": 20,
    "best_iteration": 0,
    "max_depth": 4,
    "eta": 0.05,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.05,
    "reg_lambda": 3.0,
    "risk_sets": 100,
    "top1_count": 36.544444444444444,
    "top1": 0.36544444444444446,
    "mrr": 0.5965334908037289,
    "concordance": 0.6148988095238095,
    "pr_auc": 0.5216782869844332,
    "roc_auc": 0.5211389880952388,
    "log_loss": 0.8868039176658286,
    "brier_score": 0.3238698372522333,
    "model_path": "artifacts/step22/models/B_prithvi_temporal.json",
    "model_sha256": "aa207b11616d90b3880940ff82e24a5ad0f3532b5ffc19a4e12fb262fd031f18"
  },
  "C": {
    "family": "probability_blend",
    "alpha": 0.6000000000000001,
    "C": null,
    "validation_metrics": {
      "top1_count": 43.583333333333336,
      "top1": 0.43583333333333335,
      "mrr": 0.6363789682539682,
      "concordance": 0.6660218253968253,
      "pr_auc": 0.543579093264585,
      "roc_auc": 0.5261221230158738,
      "log_loss": 0.8872248605233429,
      "brier_score": 0.3239475201165003
    }
  }
}
```

## Scientific interpretation

The verdict is **MULTIMODAL TEMPORAL SIGNAL** under predeclared rules. This is conditional discrimination within sampled matched risk sets, not calibrated population ignition probability. The 2022 result contains only 23 fire cases and must not support strong claims when intervals include chance or model differences include zero.

## Reproducibility

- Frozen panel and split hashes were written before TEST.
- TEST was evaluated once by a hash-gated runner.
- Source SHA-256 remained `266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`.
- No new EO data, credentials, signed URLs, or raster caches were used.
