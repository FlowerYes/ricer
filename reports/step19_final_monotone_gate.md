# Step 19 — final monotone susceptibility-conditioned Prithvi gate

## Executive summary

The final low-capacity gating experiment is complete. Gate family, pooling penalty, numeric parameters, confidence cutoffs, and risk thresholds were selected using past-only monthly 2021 development predictions and hashed before 2022 was opened. The 2022 evaluation contains 10,122 existing rows; no EO, embeddings, or model features were created.

Selected family: **GE0** with pooling penalty 0.0. Final verdict: **GATING FAILS**.

## Frozen gate

```json
{
  "gamma": 1.0
}
```

The gate is non-negative and monotone non-increasing in `abs(p_G - 0.5)`. It cannot reverse the frozen EO residual. It uses neither year, geography, labels, nor embedding dimensions at prediction time.

![Gate](../artifacts/step19/figures/gate_weight_vs_confidence.png)

## 2021 development selection

| family | pooling_penalty | rows | log_loss | brier_score | pr_auc | roc_auc | balanced_accuracy | precision | recall | f1 | G_log_loss | GE0_log_loss | delta_log_loss_vs_G | delta_log_loss_vs_GE0 | comparison_reference | months_better_than_reference | mean_monthly_improvement_without_best | worst_large_tier_log_loss_harm_vs_GE0 | stability_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| piecewise_monotone | 0.1000 | 12771.0000 | 0.5382 | 0.1763 | 0.8174 | 0.8635 | 0.7918 | 0.8005 | 0.7645 | 0.7821 | 0.6161 | 0.4555 | -0.0779 | 0.0828 | GE0 | 0.0000 | -0.0988 | 0.2402 | False |
| smooth_monotone | 0.1000 | 12771.0000 | 0.5388 | 0.1762 | 0.8209 | 0.8502 | 0.7858 | 0.7966 | 0.7547 | 0.7751 | 0.6161 | 0.4555 | -0.0773 | 0.0833 | GE0 | 0.0000 | -0.1067 | 0.2281 | False |
| piecewise_monotone | 1.0000 | 12771.0000 | 0.5719 | 0.1912 | 0.7998 | 0.8510 | 0.7995 | 0.7931 | 0.7962 | 0.7946 | 0.6161 | 0.4555 | -0.0443 | 0.1164 | GE0 | 0.0000 | -0.1326 | 0.2398 | False |
| smooth_monotone | 1.0000 | 12771.0000 | 0.5744 | 0.1922 | 0.8074 | 0.8392 | 0.7941 | 0.7892 | 0.7881 | 0.7886 | 0.6161 | 0.4555 | -0.0417 | 0.1189 | GE0 | 0.0000 | -0.1390 | 0.2252 | False |
| piecewise_monotone | 10.0000 | 12771.0000 | 0.5966 | 0.2030 | 0.7595 | 0.8229 | 0.8030 | 0.7743 | 0.8381 | 0.8049 | 0.6161 | 0.4555 | -0.0195 | 0.1412 | GE0 | 0.0000 | -0.1584 | 0.2246 | False |
| smooth_monotone | 10.0000 | 12771.0000 | 0.5982 | 0.2037 | 0.7579 | 0.8210 | 0.8031 | 0.7740 | 0.8389 | 0.8052 | 0.6161 | 0.4555 | -0.0179 | 0.1427 | GE0 | 0.0000 | -0.1605 | 0.2223 | False |

The stability filter required aggregate improvement over the better of G/GE0, improvement in at least three future months, positive mean improvement after removing the best month, monotone/sensible weights, and no >0.05 log-loss harm versus GE0 in any sufficiently large two-class susceptibility tier. Gating was not forced if no candidate passed.

## Cumulative 2022 results

| model | rows | positives | log_loss | brier_score | pr_auc | roc_auc | balanced_accuracy | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G | 10122.0000 | 5056.0000 | 0.4105 | 0.1239 | 0.9334 | 0.9391 | 0.8878 | 0.8661 | 0.9171 | 0.8909 |
| GE0 | 10122.0000 | 5056.0000 | 0.4471 | 0.1362 | 0.8477 | 0.9147 | 0.8134 | 0.7321 | 0.9875 | 0.8409 |
| GE_GATE_FINAL | 10122.0000 | 5056.0000 | 0.4471 | 0.1362 | 0.8477 | 0.9147 | 0.8134 | 0.7321 | 0.9875 | 0.8409 |

![Cumulative metrics](../artifacts/step19/figures/cumulative_2022_metrics.png)

### Grouped component-bootstrap differences

| comparison | metric | observed | ci_lower | ci_upper | replicates | groups |
| --- | --- | --- | --- | --- | --- | --- |
| GE_GATE_FINAL-G | log_loss | 0.0366 | -0.0936 | 0.0809 | 2000.0000 | 59.0000 |
| GE_GATE_FINAL-G | brier_score | 0.0124 | -0.0669 | 0.0297 | 2000.0000 | 59.0000 |
| GE_GATE_FINAL-G | pr_auc | -0.0858 | -0.1599 | 0.2052 | 2000.0000 | 59.0000 |
| GE_GATE_FINAL-G | roc_auc | -0.0243 | -0.3334 | 0.2369 | 2000.0000 | 59.0000 |
| GE_GATE_FINAL-GE0 | log_loss | 0.0000 | -0.0000 | 0.0000 | 2000.0000 | 59.0000 |
| GE_GATE_FINAL-GE0 | brier_score | 0.0000 | 0.0000 | 0.0000 | 2000.0000 | 59.0000 |
| GE_GATE_FINAL-GE0 | pr_auc | 0.0000 | 0.0000 | 0.0000 | 2000.0000 | 59.0000 |
| GE_GATE_FINAL-GE0 | roc_auc | 0.0000 | 0.0000 | 0.0000 | 2000.0000 | 59.0000 |

The bootstrap used 2,000 paired resamples over 59 spatiotemporal components.

## Monthly results

| period | rows | positives | prevalence | G_log_loss | G_brier_score | G_pr_auc | G_roc_auc | G_balanced_accuracy | G_precision | G_recall | G_f1 | GE0_log_loss | GE0_brier_score | GE0_pr_auc | GE0_roc_auc | GE0_balanced_accuracy | GE0_precision | GE0_recall | GE0_f1 | GE_GATE_FINAL_log_loss | GE_GATE_FINAL_brier_score | GE_GATE_FINAL_pr_auc | GE_GATE_FINAL_roc_auc | GE_GATE_FINAL_balanced_accuracy | GE_GATE_FINAL_precision | GE_GATE_FINAL_recall | GE_GATE_FINAL_f1 | gate_minus_G_log_loss | gate_minus_GE0_log_loss | gate_minus_G_brier_score | gate_minus_GE0_brier_score | gate_minus_G_pr_auc | gate_minus_GE0_pr_auc | gate_minus_G_roc_auc | gate_minus_GE0_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022-01 | 454.0000 | 0.0000 | 0.0000 | 0.5801 | 0.1826 | NA | NA | NA | 0.0000 | 0.0000 | 0.0000 | 0.5499 | 0.1884 | NA | NA | NA | 0.0000 | 0.0000 | 0.0000 | 0.5499 | 0.1884 | NA | NA | NA | 0.0000 | 0.0000 | 0.0000 | -0.0301 | 0.0000 | 0.0058 | 0.0000 | NA | NA | NA | NA |
| 2022-02 | 468.0000 | 57.0000 | 0.1218 | 0.5954 | 0.1929 | 0.4930 | 0.8792 | 0.6889 | 0.3297 | 0.5263 | 0.4054 | 0.6282 | 0.2189 | 0.3452 | 0.7482 | 0.5894 | 0.1713 | 0.5439 | 0.2605 | 0.6282 | 0.2189 | 0.3452 | 0.7482 | 0.5894 | 0.1713 | 0.5439 | 0.2605 | 0.0328 | 0.0000 | 0.0260 | 0.0000 | -0.1479 | 0.0000 | -0.1310 | 0.0000 |
| 2022-03 | 464.0000 | 35.0000 | 0.0754 | 0.6637 | 0.2200 | 0.1246 | 0.4895 | 0.4138 | 0.0000 | 0.0000 | 0.0000 | 0.5970 | 0.1955 | 0.2334 | 0.8779 | 0.8578 | 0.2229 | 1.0000 | 0.3646 | 0.5970 | 0.1955 | 0.2334 | 0.8779 | 0.8578 | 0.2229 | 1.0000 | 0.3646 | -0.0667 | 0.0000 | -0.0245 | 0.0000 | 0.1089 | 0.0000 | 0.3883 | 0.0000 |
| 2022-04 | 497.0000 | 64.0000 | 0.1288 | 0.6408 | 0.2142 | 0.1957 | 0.4619 | 0.4353 | 0.0000 | 0.0000 | 0.0000 | 0.5718 | 0.1862 | 0.4291 | 0.9152 | 0.8464 | 0.3249 | 1.0000 | 0.4904 | 0.5718 | 0.1862 | 0.4291 | 0.9152 | 0.8464 | 0.3249 | 1.0000 | 0.4904 | -0.0690 | 0.0000 | -0.0280 | 0.0000 | 0.2333 | 0.0000 | 0.4533 | 0.0000 |
| 2022-05 | 513.0000 | 64.0000 | 0.1248 | 0.5656 | 0.1785 | 0.7191 | 0.9688 | 0.9243 | 0.4848 | 1.0000 | 0.6531 | 0.5199 | 0.1672 | 0.7831 | 0.9828 | 0.8608 | 0.3386 | 1.0000 | 0.5059 | 0.5199 | 0.1672 | 0.7831 | 0.9828 | 0.8608 | 0.3386 | 1.0000 | 0.5059 | -0.0458 | 0.0000 | -0.0113 | 0.0000 | 0.0640 | 0.0000 | 0.0140 | 0.0000 |
| 2022-06 | 532.0000 | 99.0000 | 0.1861 | 0.7019 | 0.2402 | 0.2712 | 0.4446 | 0.4238 | 0.0000 | 0.0000 | 0.0000 | 0.6971 | 0.2196 | 0.3866 | 0.8451 | 0.8176 | 0.3852 | 1.0000 | 0.5562 | 0.6971 | 0.2196 | 0.3866 | 0.8451 | 0.8176 | 0.3852 | 1.0000 | 0.5562 | -0.0048 | 0.0000 | -0.0206 | 0.0000 | 0.1154 | 0.0000 | 0.4006 | 0.0000 |
| 2022-07 | 4697.0000 | 4251.0000 | 0.9050 | 0.1860 | 0.0392 | 0.9956 | 0.9753 | 0.9271 | 0.9849 | 1.0000 | 0.9924 | 0.2486 | 0.0577 | 0.9670 | 0.8775 | 0.7715 | 0.9543 | 0.9981 | 0.9757 | 0.2486 | 0.0577 | 0.9670 | 0.8775 | 0.7715 | 0.9543 | 0.9981 | 0.9757 | 0.0626 | 0.0000 | 0.0186 | 0.0000 | -0.0286 | 0.0000 | -0.0979 | 0.0000 |
| 2022-08 | 529.0000 | 114.0000 | 0.2155 | 0.5567 | 0.1801 | 0.6935 | 0.9110 | 0.6025 | 0.4390 | 0.3158 | 0.3673 | 0.6550 | 0.2133 | 0.6196 | 0.9279 | 0.7867 | 0.3918 | 1.0000 | 0.5630 | 0.6550 | 0.2133 | 0.6196 | 0.9279 | 0.7867 | 0.3918 | 1.0000 | 0.5630 | 0.0984 | -0.0000 | 0.0332 | 0.0000 | -0.0740 | 0.0000 | 0.0169 | 0.0000 |
| 2022-09 | 468.0000 | 44.0000 | 0.0940 | 0.6633 | 0.2207 | 0.1375 | 0.3726 | 0.4233 | 0.0000 | 0.0000 | 0.0000 | 0.8588 | 0.2878 | 0.1029 | 0.5708 | 0.6313 | 0.1397 | 0.7273 | 0.2344 | 0.8588 | 0.2878 | 0.1029 | 0.5708 | 0.6313 | 0.1397 | 0.7273 | 0.2344 | 0.1956 | 0.0000 | 0.0671 | 0.0000 | -0.0346 | 0.0000 | 0.1981 | 0.0000 |
| 2022-10 | 681.0000 | 290.0000 | 0.4258 | 0.4759 | 0.1465 | 0.8164 | 0.8720 | 0.8762 | 0.8339 | 0.8828 | 0.8576 | 0.4444 | 0.1420 | 0.8708 | 0.9314 | 0.8006 | 0.6724 | 0.9414 | 0.7845 | 0.4444 | 0.1420 | 0.8708 | 0.9314 | 0.8006 | 0.6724 | 0.9414 | 0.7845 | -0.0316 | 0.0000 | -0.0045 | 0.0000 | 0.0544 | 0.0000 | 0.0595 | 0.0000 |
| 2022-11 | 429.0000 | 0.0000 | 0.0000 | 0.6123 | 0.1977 | NA | NA | NA | 0.0000 | 0.0000 | 0.0000 | 0.6699 | 0.2190 | NA | NA | NA | 0.0000 | 0.0000 | 0.0000 | 0.6699 | 0.2190 | NA | NA | NA | 0.0000 | 0.0000 | 0.0000 | 0.0576 | 0.0000 | 0.0213 | 0.0000 | NA | NA | NA | NA |
| 2022-12 | 390.0000 | 38.0000 | 0.0974 | 0.6623 | 0.2203 | 0.1502 | 0.4489 | 0.4247 | 0.0000 | 0.0000 | 0.0000 | 0.7103 | 0.2458 | 0.3412 | 0.9062 | 0.7798 | 0.1969 | 1.0000 | 0.3290 | 0.7103 | 0.2458 | 0.3412 | 0.9062 | 0.7798 | 0.1969 | 1.0000 | 0.3290 | 0.0480 | 0.0000 | 0.0255 | -0.0000 | 0.1910 | 0.0000 | 0.4573 | 0.0000 |

The gated model improved G in 6 months, harmed it in 6, and had a longest consecutive improvement streak of 4 months.

![Monthly delta](../artifacts/step19/figures/monthly_2022_delta.png)

## Susceptibility-tier mechanism

| susceptibility_tier | rows | positives | prevalence | mean_gamma | G_log_loss | G_brier_score | G_pr_auc | G_roc_auc | G_balanced_accuracy | G_precision | G_recall | G_f1 | GE0_log_loss | GE0_brier_score | GE0_pr_auc | GE0_roc_auc | GE0_balanced_accuracy | GE0_precision | GE0_recall | GE0_f1 | GE_GATE_FINAL_log_loss | GE_GATE_FINAL_brier_score | GE_GATE_FINAL_pr_auc | GE_GATE_FINAL_roc_auc | GE_GATE_FINAL_balanced_accuracy | GE_GATE_FINAL_precision | GE_GATE_FINAL_recall | GE_GATE_FINAL_f1 | gate_minus_G_log_loss | gate_minus_GE0_log_loss | gate_minus_G_brier_score | gate_minus_GE0_brier_score | gate_minus_G_pr_auc | gate_minus_GE0_pr_auc | gate_minus_G_roc_auc | gate_minus_GE0_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Very Low | 1065.0000 | 0.0000 | 0.0000 | 1.0000 | 0.3341 | 0.0817 | NA | NA | NA | 0.0000 | 0.0000 | 0.0000 | 0.1845 | 0.0414 | NA | NA | NA | 0.0000 | 0.0000 | 0.0000 | 0.1845 | 0.0414 | NA | NA | NA | 0.0000 | 0.0000 | 0.0000 | -0.1497 | 0.0000 | -0.0403 | 0.0000 | NA | NA | NA | NA |
| Low | 3703.0000 | 419.0000 | 0.1132 | 1.0000 | 0.5396 | 0.1747 | 0.2019 | 0.5008 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5989 | 0.2102 | 0.4271 | 0.8541 | 0.7439 | 0.2254 | 0.8687 | 0.3579 | 0.5989 | 0.2102 | 0.4271 | 0.8541 | 0.7439 | 0.2254 | 0.8687 | 0.3579 | 0.0593 | 0.0000 | 0.0355 | 0.0000 | 0.2251 | 0.0000 | 0.3533 | 0.0000 |
| Moderate | 815.0000 | 479.0000 | 0.5877 | 1.0000 | 0.6033 | 0.2074 | 0.8700 | 0.8856 | 0.5000 | 0.5877 | 1.0000 | 0.7403 | 0.5176 | 0.1707 | 0.8499 | 0.8275 | 0.7357 | 0.7325 | 0.9833 | 0.8396 | 0.5176 | 0.1707 | 0.8499 | 0.8275 | 0.7357 | 0.7325 | 0.9833 | 0.8396 | -0.0857 | 0.0000 | -0.0367 | 0.0000 | -0.0201 | 0.0000 | -0.0581 | 0.0000 |
| High | 221.0000 | 207.0000 | 0.9367 | 1.0000 | 0.3328 | 0.0863 | 0.9532 | 0.6344 | 0.5000 | 0.9367 | 1.0000 | 0.9673 | 0.2490 | 0.0676 | 0.9763 | 0.7063 | 0.5000 | 0.9367 | 1.0000 | 0.9673 | 0.2490 | 0.0676 | 0.9763 | 0.7063 | 0.5000 | 0.9367 | 1.0000 | 0.9673 | -0.0838 | -0.0000 | -0.0187 | 0.0000 | 0.0231 | 0.0000 | 0.0719 | 0.0000 |
| Very High | 4318.0000 | 3951.0000 | 0.9150 | 1.0000 | 0.2863 | 0.0769 | 0.9650 | 0.7964 | 0.5000 | 0.9150 | 1.0000 | 0.9556 | 0.3786 | 0.0932 | 0.8594 | 0.3103 | 0.5163 | 0.9176 | 1.0000 | 0.9570 | 0.3786 | 0.0932 | 0.8594 | 0.3103 | 0.5163 | 0.9176 | 1.0000 | 0.9570 | 0.0923 | 0.0000 | 0.0163 | 0.0000 | -0.1056 | 0.0000 | -0.4861 | 0.0000 |

![Confidence quintiles](../artifacts/step19/figures/confidence_quintile_delta.png)

## Error rescue

| subset | rows | G_errors | G_correct | errors_rescued | correct_cases_broken | error_rescue_rate | correct_harm_rate | net_correction_fraction | G_log_loss | gated_log_loss | log_loss_improvement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G_uncertain_errors | 337.0000 | 337.0000 | 0.0000 | 202.0000 | 0.0000 | 0.5994 | NA | 0.5994 | 0.7880 | 0.6444 | 0.1436 |
| G_confident_errors | 367.0000 | 367.0000 | 0.0000 | 12.0000 | 0.0000 | 0.0327 | NA | 0.0327 | 2.2684 | 2.6910 | -0.4226 |
| G_confident_correct | 3951.0000 | 0.0000 | 3951.0000 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 | 0.1022 | 0.1638 | -0.0616 |
| G_uncertain_all | 1189.0000 | 337.0000 | 852.0000 | 202.0000 | 393.0000 | 0.5994 | 0.4613 | -0.1606 | 0.6269 | 0.6948 | -0.0678 |

Classification rescue is reported separately from probability-quality change; a gate can improve log loss without crossing the 0.5 classification threshold.

## Calibration

| model | brier_score | ece | calibration_intercept | calibration_slope |
| --- | --- | --- | --- | --- |
| G | 0.1239 | 0.1741 | -1.2366 | 1.8030 |
| GE0 | 0.1362 | 0.1617 | -1.3645 | 1.6337 |
| GE_GATE_FINAL | 0.1362 | 0.1617 | -1.3645 | 1.6337 |

## Permutation interaction control

The selected gate family and penalty were fixed. For each of 100 null replicates, EO residuals were permuted within year-month × coarse-cell strata, the same selected family was refit using permuted 2020/2021 development only, and the permuted 2022 residuals were evaluated without outcome-driven reselection.

| Quantity | Observed | Null mean | Empirical p |
| --- | ---: | ---: | ---: |
| Gated−G log loss | 0.0366 | 0.0738 | 0.0099 |
| Low-confidence log-loss benefit | 0.0045 | -0.0682 | 0.0099 |
| Q5 shrinkage advantage over GE0 | 0.0000 | 0.0000 | 1.0000 |

## Frozen risk bands

| model | risk_band | rows | positives | observed_fire_fraction | ci_lower | ci_upper | monotonic_nonempty | all_bands_populated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G | Very Low | 1516.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0025 | True | False |
| G | Low | 2700.0000 | 314.0000 | 0.1163 | 0.1047 | 0.1289 | True | False |
| G | Moderate | 552.0000 | 105.0000 | 0.1902 | 0.1597 | 0.2251 | True | False |
| G | High | 0.0000 | 0.0000 | NA | NA | NA | True | False |
| G | Very High | 5354.0000 | 4637.0000 | 0.8661 | 0.8567 | 0.8749 | True | False |
| GE_GATE_FINAL | Very Low | 884.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0043 | True | True |
| GE_GATE_FINAL | Low | 1333.0000 | 7.0000 | 0.0053 | 0.0025 | 0.0108 | True | True |
| GE_GATE_FINAL | Moderate | 1769.0000 | 182.0000 | 0.1029 | 0.0896 | 0.1179 | True | True |
| GE_GATE_FINAL | High | 2251.0000 | 1417.0000 | 0.6295 | 0.6093 | 0.6492 | True | True |
| GE_GATE_FINAL | Very High | 3885.0000 | 3450.0000 | 0.8880 | 0.8777 | 0.8976 | True | True |

![Risk bands](../artifacts/step19/figures/risk_band_fire_rates.png)

These are empirical cohort bands, not absolute ignition probabilities.

## Verdict

**GATING FAILS**. The frozen gate did not improve G and GE0 meaningfully and stably under the predeclared final criteria.

No post-2022 retuning was performed. This is the final model-development experiment before poster preparation.

## Reproducibility and safeguards

- `configs/step19_final_monotone_gate.yaml` and `artifacts/step19/pre_2022_freeze.json` bind the development-only decision before final evaluation.
- `artifacts/step19/final_2022_opened_once.json` binds the final row and prediction hashes.
- The final gate uses the exact Step 18 confidence definition and TRAIN OOF cutoffs.
- The final prediction artifact verifies `p_gate = sigmoid(logit(p_G) + gamma*r_E)` row by row.
- No Earthdata/Planetary Computer clients occur in the runner; no credentials or signed URLs are persisted.
