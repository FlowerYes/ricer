# Step 18 — geographic certainty versus Prithvi value

## Executive summary

This bounded diagnostic tests the hypothesis that Prithvi EO helps most when frozen static geography G is least decisive. It uses 22,893 existing 2021–2022 rows, the frozen global GE0 comparison, OOF-TRAIN-derived confidence cutoffs, and no new EO or embeddings.

The result is **PARTIALLY SUPPORTED**. Confidence had Spearman r = -0.3176 and Pearson r = -0.1661 with row-level log-loss improvement (positive means GE helped). The component-bootstrap regression slope was -0.0531 per +0.1 confidence (95% CI -0.1079 to 0.0235). However, the relationship was not consistently negative within both years, and its Q1−Q5 contrast must be interpreted against a stratified permutation null rather than raw trend alone.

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
| Spearman confidence vs log-loss improvement | -0.3176 |
| Pearson confidence vs log-loss improvement | -0.1661 |
| OLS slope per +0.1 confidence | -0.0531 |
| Component-bootstrap 95% CI | [-0.1079, 0.0235] |
| Pearson confidence vs Brier improvement | -0.1434 |
| Spearman confidence vs Brier improvement | -0.3597 |
| Spearman abs(logit G) vs log-loss improvement | -0.3176 |

These are associations, not causal effects. Row-level loss improvement is mathematically coupled to both the label and G probability, so the stratified null is essential.

## TRAIN-defined certainty quintiles

Positive log-loss/Brier improvement means GE beat G; positive PR/ROC differences mean GE ranked better.

| certainty_quintile | rows | prevalence | mean_G_confidence | log_loss_improvement_G_minus_GE | brier_improvement_G_minus_GE | delta_pr_auc_GE_minus_G | delta_roc_auc_GE_minus_G | improvement_ci_lower | improvement_ci_upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q1 | 13591.0000 | 0.4630 | 0.0615 | 0.1091 | 0.0427 | 0.0565 | 0.0389 | -0.0294 | 0.2476 |
| Q2 | 2583.0000 | 0.2400 | 0.1533 | 0.0686 | 0.0237 | 0.1202 | 0.5083 | -0.0532 | 0.1904 |
| Q3 | 2340.0000 | 0.1765 | 0.2108 | 0.1785 | 0.0524 | 0.0570 | 0.0230 | 0.1372 | 0.2198 |
| Q4 | 61.0000 | 0.0000 | 0.3747 | 0.0425 | -0.0068 | NA | NA | 0.0276 | 0.0575 |
| Q5 | 4318.0000 | 0.9150 | 0.4023 | -0.0923 | -0.0163 | -0.1056 | -0.4861 | -0.1463 | -0.0383 |

![Certainty quintile log loss](../artifacts/step18/figures/certainty_quintile_log_loss.png)

![Certainty quintile ranking](../artifacts/step18/figures/certainty_quintile_ranking.png)

## Static susceptibility tiers

| susceptibility_tier | rows | prevalence | mean_G_confidence | log_loss_improvement_G_minus_GE | brier_improvement_G_minus_GE | delta_pr_auc_GE_minus_G | delta_roc_auc_GE_minus_G | improvement_ci_lower | improvement_ci_upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Very Low | 1993.0000 | 0.0140 | 0.2095 | 0.1918 | 0.0564 | 0.4520 | 0.3246 | 0.1404 | 0.2432 |
| Low | 8772.0000 | 0.1539 | 0.1145 | 0.0825 | 0.0239 | 0.1464 | 0.3552 | -0.0822 | 0.2472 |
| Moderate | 7589.0000 | 0.7565 | 0.0351 | 0.1259 | 0.0578 | 0.0899 | 0.2718 | -0.0534 | 0.3051 |
| High | 221.0000 | 0.9367 | 0.2697 | 0.0838 | 0.0187 | 0.0231 | 0.0719 | -0.0688 | 0.2365 |
| Very High | 4318.0000 | 0.9150 | 0.4023 | -0.0923 | -0.0163 | -0.1056 | -0.4861 | -0.1463 | -0.0383 |

![Susceptibility-tier benefit](../artifacts/step18/figures/susceptibility_tier_benefit.png)

## Within-year results

| year | rows | log_loss_improvement_G_minus_GE | spearman_r | pearson_r | slope_per_0_1 |
| --- | --- | --- | --- | --- | --- |
| 2021.0000 | 12771.0000 | 0.1606 | -0.1289 | 0.0380 | 0.0270 |
| 2022.0000 | 10122.0000 | -0.0366 | -0.1632 | -0.0723 | -0.0205 |

![Year-conditioned certainty](../artifacts/step18/figures/year_conditioned_certainty.png)

The relationship was not consistently negative across Pearson, Spearman, and linear slope in both years. In particular, 2021 has no Q4/Q5 rows under the TRAIN-defined cutoffs, so its negative rank correlation cannot establish the full certainty gradient. This limits separation of a stable certainty mechanism from cross-year composition.

## Geographic group relationship

Stable fine cells required at least 100 TRAIN rows, 20 positives and 20 negatives, plus 100 later rows with at least 10 of each class. 4 cells passed. Across them, TRAIN G ROC-AUC versus later GE log-loss improvement had Spearman r = -0.6000; linear slope = -0.0885 (95% CI -0.4688 to 0.2917). Higher local static ROC-AUC was associated with less EO benefit.

| fine_cell | train_rows | train_G_roc_auc | train_G_log_loss | rows | log_loss_improvement_G_minus_GE | improvement_ci_lower | improvement_ci_upper |
| --- | --- | --- | --- | --- | --- | --- | --- |
| f33_-5 | 743.0000 | 0.6367 | 0.5604 | 1070.0000 | 0.1016 | -0.1510 | 0.3542 |
| f33_-7 | 783.0000 | 0.0000 | 1.1581 | 304.0000 | 0.0221 | -0.2283 | 0.2724 |
| f34_-6 | 1792.0000 | 0.6685 | 0.6195 | 737.0000 | -0.0993 | -0.2510 | 0.0525 |
| f35_-6 | 27316.0000 | 0.6700 | 0.2404 | 4173.0000 | -0.0858 | -0.1262 | -0.0455 |

## Matched certainty analysis

Within year × class × coarse-cell strata, 186 deterministic low/high-certainty pairs were constructed. Mean low-minus-high EO improvement was 0.1701 (ordinary paired 95% CI 0.0741 to 0.2662). Matching reduces year/class/broad-geography imbalance but does not create a causal comparison.

## Static errors and rescue

| subset | rows | G_errors | G_correct | G_errors_corrected_by_GE | G_correct_broken_by_GE | error_rescue_rate | correct_harm_rate | net_correction_fraction | log_loss_improvement_G_minus_GE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G_uncertain_0.4_to_0.6 | 9512.0000 | 2001.0000 | 7511.0000 | 823.0000 | 1254.0000 | 0.4113 | 0.1670 | -0.0453 | 0.1310 |
| G_moderately_uncertain_0.25_to_0.75 | 18404.0000 | 3254.0000 | 15150.0000 | 1209.0000 | 2318.0000 | 0.3715 | 0.1530 | -0.0603 | 0.1123 |
| G_confident_wrong | 367.0000 | 367.0000 | 0.0000 | 12.0000 | 0.0000 | 0.0327 | NA | 0.0327 | -0.4226 |
| G_confident_correct | 3951.0000 | 0.0000 | 3951.0000 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 | -0.0616 |
| all_G_wrong | 3624.0000 | 3624.0000 | 0.0000 | 1221.0000 | 0.0000 | 0.3369 | NA | 0.3369 | -0.1627 |
| all_G_correct | 19269.0000 | 0.0000 | 19269.0000 | 0.0000 | 2322.0000 | NA | 0.1205 | -0.1205 | 0.1179 |

![Static error rescue](../artifacts/step18/figures/static_error_rescue.png)

Among uncertain rows (0.4 ≤ pG ≤ 0.6), GE rescued 41.13% of G errors and broke 16.70% of G-correct classifications. Among confident-wrong rows, the rescue rate was 3.27%; among confident-correct rows, the harm rate was 0.00%.

## EO residual magnitude

Absolute EO residual magnitude versus G confidence had Spearman r = -0.1381 and Pearson r = -0.1628. Thus EO corrections naturally shrank as G became more confident.

| scheme | level | rows | mean_G_confidence | mean_signed_r_E | mean_abs_r_E | median_abs_r_E |
| --- | --- | --- | --- | --- | --- | --- |
| certainty_quintile | Q1 | 13591.0000 | 0.0615 | 0.1715 | 1.2128 | 1.1482 |
| certainty_quintile | Q2 | 2583.0000 | 0.1533 | -0.8005 | 1.1336 | 0.8621 |
| certainty_quintile | Q3 | 2340.0000 | 0.2108 | -0.8283 | 1.3535 | 1.3369 |
| certainty_quintile | Q4 | 61.0000 | 0.3747 | -2.4495 | 2.9075 | 3.4829 |
| certainty_quintile | Q5 | 4318.0000 | 0.4023 | -0.2276 | 0.7765 | 0.7063 |
| susceptibility_tier | Very Low | 1993.0000 | 0.2095 | -1.2741 | 1.4272 | 1.3394 |
| susceptibility_tier | Low | 8772.0000 | 0.1145 | -0.6311 | 1.2429 | 1.1049 |
| susceptibility_tier | Moderate | 7589.0000 | 0.0351 | 0.7876 | 1.1482 | 1.1151 |
| susceptibility_tier | High | 221.0000 | 0.2697 | 1.2345 | 1.3355 | 1.5773 |
| susceptibility_tier | Very High | 4318.0000 | 0.4023 | -0.2276 | 0.7765 | 0.7063 |

## EO novelty × certainty

Familiar/shifted uses the frozen TRAIN PCA representation and the TRAIN median novelty cutoff (63.8933).

| year | certainty_class | embedding_shift | rows | mean_embedding_novelty | log_loss_improvement_G_minus_GE | brier_improvement_G_minus_GE |
| --- | --- | --- | --- | --- | --- | --- |
| all | low_certainty | familiar | 6738.0000 | 55.9255 | 0.0651 | 0.0265 |
| all | low_certainty | shifted | 9436.0000 | 77.8461 | 0.1294 | 0.0491 |
| all | high_certainty | familiar | 367.0000 | 58.9568 | -0.2915 | -0.0311 |
| all | high_certainty | shifted | 4012.0000 | 74.0988 | -0.0720 | -0.0148 |
| 2021 | low_certainty | familiar | 4911.0000 | 56.0952 | 0.1446 | 0.0633 |
| 2021 | low_certainty | shifted | 6932.0000 | 78.1183 | 0.1614 | 0.0632 |
| 2022 | low_certainty | familiar | 1827.0000 | 55.4693 | -0.1487 | -0.0725 |
| 2022 | low_certainty | shifted | 2504.0000 | 77.0927 | 0.0410 | 0.0100 |
| 2022 | high_certainty | familiar | 367.0000 | 58.9568 | -0.2915 | -0.0311 |
| 2022 | high_certainty | shifted | 4012.0000 | 74.0988 | -0.0720 | -0.0148 |

The development-only interaction model and the full diagnostic 2×2 table separate “EO is unnecessary” from “EO is unreliable out of distribution.” The observed difference-in-differences for high certainty × shifted EO was 0.1552 in log-loss improvement.

## Formal development-only interaction models

| model | term | estimate | standard_error | ci_lower | ci_upper | rows | groups |
| --- | --- | --- | --- | --- | --- | --- | --- |
| evaluation_continuous | pearson_r | -0.1661 | NA | NA | NA | 22893.0000 | 258.0000 |
| evaluation_continuous | pearson_p | 0.0000 | NA | NA | NA | 22893.0000 | 258.0000 |
| evaluation_continuous | spearman_r | -0.3176 | NA | NA | NA | 22893.0000 | 258.0000 |
| evaluation_continuous | spearman_p | 0.0000 | NA | NA | NA | 22893.0000 | 258.0000 |
| evaluation_continuous | slope_per_unit | -0.5312 | NA | NA | NA | 22893.0000 | 258.0000 |
| evaluation_continuous | slope_per_0_1 | -0.0531 | NA | NA | NA | 22893.0000 | 258.0000 |
| evaluation_continuous | slope_standard_error_iid | 0.0208 | NA | NA | NA | 22893.0000 | 258.0000 |
| evaluation_continuous | intercept | 0.1543 | NA | NA | NA | 22893.0000 | 258.0000 |
| development_delta_LL_confidence_year | intercept | 0.0923 | 0.0745 | -0.0537 | 0.2384 | 90687.0000 | 737.0000 |
| development_delta_LL_confidence_year | confidence_G | -0.1613 | 0.1811 | -0.5163 | 0.1937 | 90687.0000 | 737.0000 |
| development_delta_LL_confidence_year | year_2021 | 0.0485 | 0.1306 | -0.2074 | 0.3045 | 90687.0000 | 737.0000 |
| development_delta_LL_confidence_year | confidence_x_year_2021 | 0.4310 | 0.7697 | -1.0777 | 1.9397 | 90687.0000 | 737.0000 |
| development_fire_logistic | intercept | -0.2218 | NA | NA | NA | 90687.0000 | 737.0000 |
| development_fire_logistic | logit_G | 0.9485 | NA | NA | NA | 90687.0000 | 737.0000 |
| development_fire_logistic | r_E | 0.7887 | NA | NA | NA | 90687.0000 | 737.0000 |
| development_fire_logistic | logit_G_x_r_E | -0.1572 | NA | NA | NA | 90687.0000 | 737.0000 |
| matched_low_minus_high | mean_improvement_difference | 0.1701 | 0.0490 | 0.0741 | 0.2662 | 186.0000 | 3.0000 |

The outcome interaction is descriptive. It quantifies whether the EO residual contribution varies with static log-odds; it does not establish causality or authorize a production gate.

## Stratified permutation null

EO residuals were permuted 200 times within year-month × coarse-cell strata while G and labels stayed fixed.

| Statistic | Observed | Null mean | Directional empirical p |
| --- | ---: | ---: | ---: |
| Spearman(confidence, LL improvement) | -0.3176 | -0.2620 | 0.0050 |
| Slope per +0.1 confidence | -0.0531 | -0.0293 | 0.0050 |
| Q1−Q5 LL improvement | 0.2013 | 0.1115 | 0.0050 |

## Verdict and next architecture

Verdict: **PARTIALLY SUPPORTED** (3 of 6 predeclared consistency criteria).

The smallest appropriate next architecture is a five-level, TRAIN-defined piecewise gate strongly shrunk toward a common coefficient, constrained non-increasing in G confidence and selected only by future-block development log loss. This is a proposal only. Step 18 did not fit or evaluate it.

## Reproducibility

The row artifact stores source-row identity, year, split/role, coordinates, geographic cells, component, pG, pGE, EO residual, confidence measures, frozen bins/tiers, row losses, corrections, embedding checksum/sensor provenance, and frozen-PCA novelty. Input hashes and cutoffs are stored in `artifacts/step18/analysis_freeze.json`. Tests verify OOF definitions, exact row mapping, probability identities, frozen cutoffs, output completeness, no external retrieval imports, and secret absence.
