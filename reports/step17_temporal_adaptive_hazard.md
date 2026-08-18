# Step 17 — temporal-adaptive Prithvi hazard

## Executive summary

The past-only walk-forward experiment is complete. Development used ten available monthly 2021 blocks to choose among 160 predeclared combinations; the architecture was frozen before opening 2022. Final evaluation predicted 10,122 rows in twelve monthly 2022 blocks, updating the EO residual model only with outcomes dated before each block.

Development selected **no susceptibility gate**, **no rolling calibrator**, and **no exponential time decay**. “No decay” still means a fresh monthly EO residual fit on all available past rows; it does not mean a frozen global model. All tested gates, calibration methods, and half-lives worsened development log loss. The prospective hypothesis that EO should be smoothly attenuated as susceptibility rises was therefore not supported strongly enough to deploy.

On cumulative 2022 data, static G remained best: log loss 0.4105 versus 0.4757 for GE_ADAPT. The adaptive delta was +0.0652 (95% grouped-bootstrap CI -0.0837 to 0.1254); positive is worse. GE_ADAPT improved log loss in April, May, and October only. It nevertheless helped identifiable susceptibility tiers and retained component-level ranking signal, so the predeclared verdict is **CONDITIONAL EO SIGNAL**, not a globally successful temporally adaptive hazard model.

No EO was retrieved, no new embeddings were generated, no pre-2020 data were used, and nothing was retuned after final 2022 was opened.

## Scientific design and chronology

The static susceptibility score G was held fixed. For a prediction month beginning at T, the EO residual model and any candidate gate/calibrator could use only rows with outcomes dated before T. Initial fitting used 77,916 observations from 2020. Development covered 12,771 observations in the ten available monthly 2021 blocks (February–June and August–December). After selection and a file-hash freeze, final evaluation covered all twelve 2022 months. The manifest records row hashes, training cutoffs, and per-block model-version hashes.

![Architecture](../artifacts/step17/figures/architecture.png)

![Walk-forward timeline](../artifacts/step17/figures/walk_forward_timeline.png)

## Frozen selection

- EO half-life: **none** (all past rows, no exponential decay).
- Gate: **none**, coefficient 1 for every susceptibility tier.
- Rolling calibration: **none**.
- Primary development criterion: future-block log loss, with Brier score then PR-AUC as tie-breakers.
- Development winner: log loss 0.4532, Brier 0.1459, PR-AUC 0.8300, ROC-AUC 0.8678.
- Drift-aware shrinkage was not promoted: the predeclared low-capacity development grid did not support even susceptibility gating, and final-2022 drift outcomes were reserved for diagnosis rather than post-hoc selection.
- The optional temporal ensemble was not run because the no-decay, all-history refit was the most stable and best development candidate.

### Recency trials

| half_life | gate_family | gate_penalty | calibration_method | log_loss | brier_score | pr_auc | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | none | 0.0 | none | 0.4532 | 0.1459 | 0.8300 | 0.8678 |
| 365d | none | 0.0 | none | 0.4600 | 0.1481 | 0.8276 | 0.8650 |
| 180d | none | 0.0 | none | 0.4644 | 0.1491 | 0.8349 | 0.8650 |
| 90d | none | 0.0 | none | 0.4861 | 0.1557 | 0.8256 | 0.8582 |

### Calibration trials

| calibration_method | half_life | gate_family | gate_penalty | log_loss | brier_score | pr_auc | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | none | none | 0.0 | 0.4532 | 0.1459 | 0.8300 | 0.8678 |
| isotonic | none | none | 0.0 | 0.5422 | 0.1783 | 0.8054 | 0.8553 |
| tier_platt | none | none | 0.0 | 0.5621 | 0.1864 | 0.8316 | 0.8728 |
| global_platt | none | smooth_logistic | 0.1 | 0.5815 | 0.1955 | 0.8263 | 0.8664 |

### Gate trials

| gate_family | gate_penalty | half_life | calibration_method | log_loss | brier_score | pr_auc | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | 0.0 | none | none | 0.4532 | 0.1459 | 0.8300 | 0.8678 |
| smooth_logistic | 10.0 | none | none | 0.4910 | 0.1575 | 0.8284 | 0.8695 |
| smooth_logistic | 1.0 | none | none | 0.4922 | 0.1579 | 0.8283 | 0.8694 |
| smooth_logistic | 0.1 | none | none | 0.5015 | 0.1616 | 0.8278 | 0.8690 |
| tier_pooled | 0.1 | 90d | none | 0.5529 | 0.1823 | 0.8153 | 0.8509 |
| monotone_tier | 0.1 | 90d | none | 0.5601 | 0.1857 | 0.8116 | 0.8490 |
| monotone_tier | 1.0 | none | isotonic | 0.5866 | 0.1976 | 0.7577 | 0.8179 |
| tier_pooled | 1.0 | 90d | tier_platt | 0.5908 | 0.1996 | 0.7719 | 0.8135 |
| tier_pooled | 10.0 | 90d | tier_platt | 0.5940 | 0.2011 | 0.7455 | 0.8053 |
| monotone_tier | 10.0 | 90d | tier_platt | 0.5944 | 0.2013 | 0.7450 | 0.8049 |

![Frozen EO gate](../artifacts/step17/figures/gate_by_tier.png)

## Final 2022 cumulative results

| model | rows | positives | log_loss | brier_score | pr_auc | roc_auc | ece | calibration_intercept | calibration_slope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G | 10122 | 5056 | 0.4105 | 0.1239 | 0.9334 | 0.9391 | 0.1741 | -1.2366 | 1.8030 |
| GE0 | 10122 | 5056 | 0.4471 | 0.1362 | 0.8477 | 0.9147 | 0.1617 | -1.3645 | 1.6337 |
| GE_GATE | 10122 | 5056 | 0.4471 | 0.1362 | 0.8477 | 0.9147 | 0.1617 | -1.3645 | 1.6337 |
| GE_CAL | 10122 | 5056 | 0.4471 | 0.1362 | 0.8477 | 0.9147 | 0.1617 | -1.3645 | 1.6337 |
| GE_GATE_CAL | 10122 | 5056 | 0.4471 | 0.1362 | 0.8477 | 0.9147 | 0.1617 | -1.3645 | 1.6337 |
| GE_RECENT | 10122 | 5056 | 0.4757 | 0.1462 | 0.8103 | 0.8916 | 0.1397 | -1.1139 | 1.4281 |
| GE_ADAPT | 10122 | 5056 | 0.4757 | 0.1462 | 0.8103 | 0.8916 | 0.1397 | -1.1139 | 1.4281 |

GE_GATE and GE_CAL reproduce GE0 to numerical precision because development froze both interventions as “none.” GE_RECENT and GE_ADAPT are likewise identical because GE_ADAPT is the monthly all-history refit without an added gate or calibrator.

### Paired grouped-bootstrap differences versus G

| comparison | metric | observed | ci_lower | ci_upper | replicates | groups |
| --- | --- | --- | --- | --- | --- | --- |
| GE_ADAPT-G | log_loss | 0.0652 | -0.0837 | 0.1254 | 2000 | 59 |
| GE_ADAPT-G | brier_score | 0.0224 | -0.0674 | 0.0463 | 2000 | 59 |
| GE_ADAPT-G | pr_auc | -0.1232 | -0.2108 | 0.1646 | 2000 | 59 |
| GE_ADAPT-G | roc_auc | -0.0475 | -0.4253 | 0.2136 | 2000 | 59 |

Bootstrap intervals used 2,000 replicates over 59 spatiotemporal components. None of the four GE_ADAPT−G intervals excludes zero.

## Monthly walk-forward performance

Negative log-loss/Brier deltas indicate improvement over G.

| block | N | prevalence | GE0−G ΔLL | ADAPT−G ΔLL | ADAPT−G ΔBrier | G PR | ADAPT PR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2022-01 | 454 | 0.000 | -0.0301 | 0.0965 | 0.0594 | NA | NA |
| 2022-02 | 468 | 0.122 | 0.0328 | 0.0738 | 0.0437 | 0.4930 | 0.3486 |
| 2022-03 | 464 | 0.075 | -0.0667 | 0.0115 | 0.0063 | 0.1246 | 0.2022 |
| 2022-04 | 497 | 0.129 | -0.0690 | -0.0288 | -0.0120 | 0.1957 | 0.3870 |
| 2022-05 | 513 | 0.125 | -0.0458 | -0.0425 | -0.0126 | 0.7191 | 0.7014 |
| 2022-06 | 532 | 0.186 | -0.0048 | 0.0228 | -0.0138 | 0.2712 | 0.3269 |
| 2022-07 | 4697 | 0.905 | 0.0626 | 0.0816 | 0.0258 | 0.9956 | 0.9645 |
| 2022-08 | 529 | 0.216 | 0.0984 | 0.1019 | 0.0320 | 0.6935 | 0.6629 |
| 2022-09 | 468 | 0.094 | 0.1956 | 0.2002 | 0.0649 | 0.1375 | 0.1202 |
| 2022-10 | 681 | 0.426 | -0.0316 | -0.0109 | -0.0000 | 0.8164 | 0.8677 |
| 2022-11 | 429 | 0.000 | 0.0576 | 0.0925 | 0.0312 | NA | NA |
| 2022-12 | 390 | 0.097 | 0.0480 | 0.0945 | 0.0357 | 0.1502 | 0.2963 |

The only GE_ADAPT log-loss improvements were April (-0.0288), May (-0.0425), and October (-0.0109). April–May is the longest consecutive run (two blocks), and May is the strongest improvement. September was the largest degradation (+0.2002).

![Incremental log loss](../artifacts/step17/figures/incremental_log_loss.png)

![Metrics through time](../artifacts/step17/figures/metrics_through_time.png)

## Composition-aware susceptibility tiers

The following table is cumulative GE_ADAPT−G within the frozen G susceptibility tiers.

| tier | rows | positives | prevalence | delta_log_loss | delta_brier_score | delta_pr_auc | delta_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Very Low | 1065 | 0 | 0.0000 | -0.1778 | -0.0490 | NA | NA |
| Low | 3703 | 419 | 0.1132 | 0.0979 | 0.0508 | 0.1739 | 0.3466 |
| Moderate | 815 | 479 | 0.5877 | -0.0956 | -0.0419 | -0.0297 | -0.0397 |
| High | 221 | 207 | 0.9367 | -0.0512 | -0.0126 | -0.0217 | -0.1289 |
| Very High | 4318 | 3951 | 0.9150 | 0.1333 | 0.0295 | -0.1288 | -0.5619 |

GE_ADAPT lowered log loss in Very Low, Moderate, and High tiers, but worsened it in Low and Very High. The Low tier illustrates why ranking alone is insufficient: PR-AUC and ROC-AUC improved while log loss and Brier worsened. The 4,318-row Very High tier (91.50% fire prevalence) dominated the cumulative harm and suffered a +0.1333 log-loss delta. This is conditional EO value, not a prospectively learned decreasing gate.

## Calibration drift

| model | brier_score | ece | calibration_intercept | calibration_slope |
| --- | --- | --- | --- | --- |
| G | 0.1239 | 0.1741 | -1.2366 | 1.8030 |
| GE0 | 0.1362 | 0.1617 | -1.3645 | 1.6337 |
| GE_GATE | 0.1362 | 0.1617 | -1.3645 | 1.6337 |
| GE_CAL | 0.1362 | 0.1617 | -1.3645 | 1.6337 |
| GE_GATE_CAL | 0.1362 | 0.1617 | -1.3645 | 1.6337 |
| GE_RECENT | 0.1462 | 0.1397 | -1.1139 | 1.4281 |
| GE_ADAPT | 0.1462 | 0.1397 | -1.1139 | 1.4281 |

GE_ADAPT reduced cumulative ECE from 0.1741 to 0.1397, but worsened Brier score and log loss. That lower ECE came from the rolling EO residual predictions, not from an active calibrator: development selected no rolling calibration. Calibration intercept/slope remained materially non-ideal, and monthly calibration was unstable in single-class blocks.

## EO representation drift

| period | rows | pca_centroid_distance | very_high_fraction | GE_ADAPT_delta_log_loss |
| --- | --- | --- | --- | --- |
| 2022-01 | 454 | 2.2484 | 0.0639 | 0.0965 |
| 2022-02 | 468 | 1.9061 | 0.1261 | 0.0738 |
| 2022-03 | 464 | 2.3140 | 0.0776 | 0.0115 |
| 2022-04 | 497 | 2.2844 | 0.0523 | -0.0288 |
| 2022-05 | 513 | 2.0835 | 0.2027 | -0.0425 |
| 2022-06 | 532 | 2.7517 | 0.0695 | 0.0228 |
| 2022-07 | 4697 | 5.3352 | 0.7954 | 0.0816 |
| 2022-08 | 529 | 2.1641 | 0.1021 | 0.1019 |
| 2022-09 | 468 | 2.2420 | 0.0705 | 0.2002 |
| 2022-10 | 681 | 2.2221 | 0.2173 | -0.0109 |
| 2022-11 | 429 | 2.2322 | 0.0629 | 0.0925 |
| 2022-12 | 390 | 2.7212 | 0.0744 | 0.0945 |

PCA-centroid drift and GE_ADAPT incremental log loss had Pearson r = 0.108, a weak relationship. July had the largest PCA drift (5.3352) and a 79.54% Very High composition, yet September had the worst EO delta despite moderate PCA drift. The evidence continues to favor changing susceptibility composition over drift magnitude alone as the proximate explanation.

## Adaptive EO permutation null

The bounded null used 20 permutations of EO residual alignment within temporal/component structure while holding G fixed. The null mean GE_ADAPT−G delta log loss was 0.1376; the observed delta was 0.0652, empirical p = 0.095. The null mean delta Brier was 0.0577; observed 0.0224, empirical p = 0.095. Real alignment was less harmful than the permuted null, but it did not improve G and did not cross the conventional 0.05 threshold.

## Component-level backtest

Predictions were aggregated to 59 spatiotemporal components using the predeclared maximum-risk rule so dense episodes could not dominate.

| model | components | positives | log_loss | brier_score | pr_auc | roc_auc |
| --- | --- | --- | --- | --- | --- | --- |
| G | 59 | 18 | 0.6801 | 0.2307 | 0.4485 | 0.6707 |
| GE0 | 59 | 18 | 0.6753 | 0.2012 | 0.6316 | 0.8672 |
| GE_GATE | 59 | 18 | 0.6753 | 0.2012 | 0.6316 | 0.8672 |
| GE_CAL | 59 | 18 | 0.6753 | 0.2012 | 0.6316 | 0.8672 |
| GE_GATE_CAL | 59 | 18 | 0.6753 | 0.2012 | 0.6316 | 0.8672 |
| GE_RECENT | 59 | 18 | 0.7002 | 0.2138 | 0.6203 | 0.8577 |
| GE_ADAPT | 59 | 18 | 0.7002 | 0.2138 | 0.6203 | 0.8577 |

GE0 improved component-level Brier, PR-AUC, and ROC-AUC relative to G and slightly improved log loss. GE_ADAPT retained substantial component ranking signal but had worse component log loss than G, reinforcing the conclusion that signal exists without reliable row-level probability improvement.

## Frozen risk bands

| model | risk_band | rows | positives | observed_fire_fraction | monotonic |
| --- | --- | --- | --- | --- | --- |
| G | Very Low | 1516 | 0 | 0.0000 | False |
| G | Low | 2700 | 314 | 0.1163 | False |
| G | Moderate | 552 | 105 | 0.1902 | False |
| G | High | 0 | 0 | NA | False |
| G | Very High | 5354 | 4637 | 0.8661 | False |
| GE_ADAPT | Very Low | 1075 | 0 | 0.0000 | True |
| GE_ADAPT | Low | 1251 | 0 | 0.0000 | True |
| GE_ADAPT | Moderate | 1927 | 374 | 0.1941 | True |
| GE_ADAPT | High | 2519 | 1768 | 0.7019 | True |
| GE_ADAPT | Very High | 3350 | 2914 | 0.8699 | True |

![Risk bands](../artifacts/step17/figures/risk_bands.png)

GE_ADAPT risk bands were monotonically ordered in 2022. G was marked non-monotonic because the frozen Moderate and High cutoffs coincide, leaving the High band empty; among non-empty G bands, observed fire fractions increased. The adaptive bands therefore improve the operational band layout, but this does not override their worse global proper-scoring-rule performance.

## Optional early-warning analysis

No early-warning trajectories were produced. Existing artifacts do not define repeated, fixed-lead observations within confirmed events cleanly enough to support defensible lead-time claims, and creating such trajectories would have required new EO processing outside this task.

## Interpretation and verdict

The central strong result is negative: past-only monthly updating, with the architecture chosen before 2022, did **not** beat static susceptibility globally in 2022. Static G had lower log loss and Brier and higher PR/ROC ranking. Neither recency decay, low-capacity susceptibility gates, nor rolling calibration improved 2021 future-block log loss enough to be frozen.

EO nevertheless improved probability loss in three susceptibility strata, improved three isolated/short runs of months, and materially improved component-level ranking for the frozen global GE0 reference. The appropriate predeclared verdict is **CONDITIONAL EO SIGNAL**. The criteria for **TEMPORALLY ADAPTIVE PRITHVI HAZARD** were not met: cumulative proper scores worsened, improvement lasted only two consecutive blocks, and the grouped confidence intervals included zero.

## Reproducibility and safeguards

- Final 2022 predictions contain exactly 10,122 unique source rows and finite probabilities.
- The final-open marker binds the frozen config and prediction file hashes and records one evaluation only.
- Each manifest cutoff precedes its prediction block; each monthly EO fit is based on rows no later than the cutoff.
- Source Step 15 configuration, prediction, and embedding hashes are frozen in the Step 17 config.
- No Earthdata or Planetary Computer client appears in the runner; no credentials or signed URLs are persisted.
- Weather/calendar fusion, new EO retrieval, new embeddings, Prithvi fine-tuning, and pre-2020 processing were not performed.
- The focused Step 17 tests and full regression suite are reported in the final handoff after execution.

## Files created

- `configs/step17_temporal_adaptive_hazard_frozen.yaml`
- `reports/step17_temporal_adaptive_hazard.md`
- `artifacts/step17/walk_forward_manifest.csv`
- `artifacts/step17/gate_trials.csv`
- `artifacts/step17/calibration_trials.csv`
- `artifacts/step17/recency_trials.csv`
- `artifacts/step17/walk_forward_predictions.parquet`
- `artifacts/step17/block_metrics.csv`
- `artifacts/step17/tier_metrics.csv`
- `artifacts/step17/calibration_drift.csv`
- `artifacts/step17/embedding_drift.csv`
- `artifacts/step17/adaptive_nulls.csv`
- `artifacts/step17/component_metrics.csv`
- `artifacts/step17/risk_bands.csv`
- six poster figures under `artifacts/step17/figures/`
