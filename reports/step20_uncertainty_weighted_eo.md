# Step 20 — uncertainty-weighted geography + Prithvi fusion

## Executive summary

Step 20 is complete using only existing 2020+ predictions and embeddings. The selected low-capacity formula was frozen from 2021 past-only development predictions before the 10,122-row 2022 evaluation was opened. No EO retrieval, new embedding generation, raw embedding concatenation, Prithvi fine-tuning, or high-capacity gate was used.

Selected model: **U1**. Verdict: **PARTIAL SUCCESS**.

## Frozen model

```json
{
  "alpha": null,
  "development_metrics": {
    "brier_score": 0.14835234132874459,
    "log_loss": 0.4561731302803761,
    "pr_auc": 0.8253801868057249,
    "roc_auc": 0.865533449250323
  },
  "family": "U1",
  "kappa": 0.5,
  "lambda": 1.0
}
```

The primary geographic uncertainty is `u_G = 4 p_G (1-p_G)`. U1 and U3 operate on the existing correctly offset EO residual; U2 uses the standalone frozen Prithvi probability. The complete 34-candidate grid is in `model_grid.csv`. Selection minimized pooled 2021 log loss, with Brier and deterministic identifiers as tie-breakers.

## Cumulative 2022 evaluation

| brier_score | log_loss | model | period | positives | pr_auc | roc_auc | rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.12389 | 0.41054 | G | 2022 | 5056.00000 | 0.93344 | 0.93908 | 10122.00000 |
| 0.13624 | 0.44709 | GE0 | 2022 | 5056.00000 | 0.84766 | 0.91473 | 10122.00000 |
| 0.13145 | 0.42593 | U_FINAL | 2022 | 5056.00000 | 0.86029 | 0.92563 | 10122.00000 |

## Paired component bootstrap

| comparison | metric | observed | ci_lower | ci_upper | replicates | groups |
| --- | --- | --- | --- | --- | --- | --- |
| U_FINAL-G | log_loss | 0.01539 | -0.11521 | 0.05130 | 2000.00000 | 59.00000 |
| U_FINAL-G | brier_score | 0.00756 | -0.05807 | 0.02658 | 2000.00000 | 59.00000 |
| U_FINAL-G | pr_auc | -0.07315 | -0.15281 | 0.19417 | 2000.00000 | 59.00000 |
| U_FINAL-G | roc_auc | -0.01345 | -0.34244 | 0.22250 | 2000.00000 | 59.00000 |
| U_FINAL-GE0 | log_loss | -0.02117 | -0.04336 | -0.00031 | 2000.00000 | 59.00000 |
| U_FINAL-GE0 | brier_score | -0.00480 | -0.00955 | 0.00227 | 2000.00000 | 59.00000 |
| U_FINAL-GE0 | pr_auc | 0.01263 | -0.00722 | 0.02483 | 2000.00000 | 59.00000 |
| U_FINAL-GE0 | roc_auc | 0.01090 | -0.01244 | 0.01613 | 2000.00000 | 59.00000 |

## G-confidence quintiles

| period | confidence_quintile | rows | positives | prevalence | mean_u_G | mean_effective_eo_multiplier | G_log_loss | G_brier_score | G_pr_auc | G_roc_auc | GE0_log_loss | GE0_brier_score | GE0_pr_auc | GE0_roc_auc | U_FINAL_log_loss | U_FINAL_brier_score | U_FINAL_pr_auc | U_FINAL_roc_auc | U_FINAL_minus_G_log_loss | U_FINAL_minus_GE0_log_loss | U_FINAL_minus_G_brier_score | U_FINAL_minus_GE0_brier_score | U_FINAL_minus_G_pr_auc | U_FINAL_minus_GE0_pr_auc | U_FINAL_minus_G_roc_auc | U_FINAL_minus_GE0_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

Q1 is the least geographically confident quintile and Q5 the most confident. The effective multiplier is the actual coefficient applied to `r_E` (or the probability-mixture weight for U2).

## Susceptibility tiers

| period | susceptibility_tier | rows | positives | prevalence | mean_u_G | mean_effective_eo_multiplier | G_log_loss | G_brier_score | G_pr_auc | G_roc_auc | GE0_log_loss | GE0_brier_score | GE0_pr_auc | GE0_roc_auc | U_FINAL_log_loss | U_FINAL_brier_score | U_FINAL_pr_auc | U_FINAL_roc_auc | U_FINAL_minus_G_log_loss | U_FINAL_minus_GE0_log_loss | U_FINAL_minus_G_brier_score | U_FINAL_minus_GE0_brier_score | U_FINAL_minus_G_pr_auc | U_FINAL_minus_GE0_pr_auc | U_FINAL_minus_G_roc_auc | U_FINAL_minus_GE0_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Error rescue and harm

| subset | rows | positives | G_correct | G_log_loss | GE0_correct | GE0_log_loss | U_FINAL_correct | U_FINAL_log_loss | GE0_errors_rescued | U_FINAL_errors_rescued | GE0_correct_cases_broken | U_FINAL_correct_cases_broken | U_FINAL_log_loss_improvement_vs_G | U_FINAL_harm_reduction_vs_GE0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G_uncertain_wrong | 337.00000 | 105.00000 | 0.00000 | 0.78802 | 202.00000 | 0.64442 | 201.00000 | 0.64422 | 202.00000 | 201.00000 | 0.00000 | 0.00000 | 0.14379 | 0.00019 |
| G_uncertain_correct | 852.00000 | 0.00000 | 852.00000 | 0.56320 | 459.00000 | 0.71468 | 461.00000 | 0.71210 | 0.00000 | 0.00000 | 393.00000 | 391.00000 | -0.14890 | 0.00258 |
| G_confident_wrong | 367.00000 | 0.00000 | 0.00000 | 2.26839 | 12.00000 | 2.69097 | 2.00000 | 2.50805 | 12.00000 | 2.00000 | 0.00000 | 0.00000 | -0.23966 | 0.18292 |
| G_confident_correct | 3951.00000 | 3951.00000 | 3951.00000 | 0.10219 | 3951.00000 | 0.16377 | 3951.00000 | 0.12964 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | -0.02745 | 0.03413 |

## Temporal results

| period | granularity | rows | positives | G_log_loss | G_brier_score | G_pr_auc | G_roc_auc | GE0_log_loss | GE0_brier_score | GE0_pr_auc | GE0_roc_auc | U_FINAL_log_loss | U_FINAL_brier_score | U_FINAL_pr_auc | U_FINAL_roc_auc | U_FINAL_minus_G_log_loss | U_FINAL_minus_GE0_log_loss | U_FINAL_minus_G_brier_score | U_FINAL_minus_GE0_brier_score | U_FINAL_minus_G_pr_auc | U_FINAL_minus_GE0_pr_auc | U_FINAL_minus_G_roc_auc | U_FINAL_minus_GE0_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | year | 12771.00000 | 6221.00000 | 0.61611 | 0.21233 | 0.73672 | 0.78630 | 0.45547 | 0.14823 | 0.82485 | 0.86547 | 0.45617 | 0.14835 | 0.82538 | 0.86553 | -0.15994 | 0.00070 | -0.06398 | 0.00012 | 0.08866 | 0.00053 | 0.07923 | 0.00007 |
| 2022 | year | 10122.00000 | 5056.00000 | 0.41054 | 0.12389 | 0.93344 | 0.93908 | 0.44709 | 0.13624 | 0.84766 | 0.91473 | 0.42593 | 0.13145 | 0.86029 | 0.92563 | 0.01539 | -0.02117 | 0.00756 | -0.00480 | -0.07315 | 0.01263 | -0.01345 | 0.01090 |
| 2022-01 | month | 454.00000 | 0.00000 | 0.58006 | 0.18259 | NA | NA | 0.54991 | 0.18838 | NA | NA | 0.56308 | 0.19369 | NA | NA | -0.01698 | 0.01317 | 0.01109 | 0.00531 | NA | NA | NA | NA |
| 2022-02 | month | 468.00000 | 57.00000 | 0.59540 | 0.19288 | 0.49305 | 0.87918 | 0.62817 | 0.21887 | 0.34517 | 0.74815 | 0.63064 | 0.22052 | 0.34838 | 0.74786 | 0.03524 | 0.00247 | 0.02764 | 0.00165 | -0.14467 | 0.00321 | -0.13132 | -0.00030 |
| 2022-03 | month | 464.00000 | 35.00000 | 0.66372 | 0.21999 | 0.12456 | 0.48951 | 0.59699 | 0.19547 | 0.23343 | 0.87786 | 0.59620 | 0.19716 | 0.21659 | 0.86547 | -0.06752 | -0.00079 | -0.02282 | 0.00170 | 0.09204 | -0.01684 | 0.37596 | -0.01239 |
| 2022-04 | month | 497.00000 | 64.00000 | 0.64080 | 0.21419 | 0.19572 | 0.46189 | 0.57184 | 0.18623 | 0.42905 | 0.91520 | 0.56591 | 0.18585 | 0.40805 | 0.90795 | -0.07488 | -0.00593 | -0.02833 | -0.00037 | 0.21233 | -0.02100 | 0.44605 | -0.00725 |
| 2022-05 | month | 513.00000 | 64.00000 | 0.56565 | 0.17850 | 0.71910 | 0.96882 | 0.51989 | 0.16723 | 0.78310 | 0.98281 | 0.51769 | 0.16882 | 0.78521 | 0.98305 | -0.04796 | -0.00220 | -0.00968 | 0.00158 | 0.06611 | 0.00211 | 0.01423 | 0.00024 |
| 2022-06 | month | 532.00000 | 99.00000 | 0.70186 | 0.24023 | 0.27123 | 0.44457 | 0.69709 | 0.21960 | 0.38659 | 0.84515 | 0.66915 | 0.21708 | 0.38359 | 0.84303 | -0.03271 | -0.02795 | -0.02315 | -0.00252 | 0.11235 | -0.00300 | 0.39845 | -0.00212 |
| 2022-07 | month | 4697.00000 | 4251.00000 | 0.18597 | 0.03916 | 0.99558 | 0.97533 | 0.24858 | 0.05775 | 0.96702 | 0.87747 | 0.21535 | 0.04794 | 0.96976 | 0.89634 | 0.02938 | -0.03323 | 0.00878 | -0.00980 | -0.02581 | 0.00275 | -0.07899 | 0.01887 |
| 2022-08 | month | 529.00000 | 114.00000 | 0.55666 | 0.18008 | 0.69355 | 0.91103 | 0.65504 | 0.21325 | 0.61957 | 0.92794 | 0.62952 | 0.20998 | 0.62336 | 0.93018 | 0.07286 | -0.02552 | 0.02989 | -0.00328 | -0.07019 | 0.00380 | 0.01915 | 0.00224 |
| 2022-09 | month | 468.00000 | 44.00000 | 0.66326 | 0.22069 | 0.13750 | 0.37264 | 0.85884 | 0.28779 | 0.10291 | 0.57075 | 0.82254 | 0.28316 | 0.10295 | 0.57043 | 0.15928 | -0.03630 | 0.06247 | -0.00463 | -0.03455 | 0.00005 | 0.19779 | -0.00032 |
| 2022-10 | month | 681.00000 | 290.00000 | 0.47595 | 0.14647 | 0.81637 | 0.87198 | 0.44440 | 0.14198 | 0.87080 | 0.93145 | 0.43786 | 0.14096 | 0.88777 | 0.93352 | -0.03809 | -0.00654 | -0.00550 | -0.00101 | 0.07140 | 0.01697 | 0.06154 | 0.00207 |
| 2022-11 | month | 429.00000 | 0.00000 | 0.61228 | 0.19770 | NA | NA | 0.66992 | 0.21898 | NA | NA | 0.65034 | 0.21682 | NA | NA | 0.03806 | -0.01959 | 0.01912 | -0.00216 | NA | NA | NA | NA |
| 2022-12 | month | 390.00000 | 38.00000 | 0.66232 | 0.22033 | 0.15020 | 0.44886 | 0.71032 | 0.24580 | 0.34116 | 0.90618 | 0.70346 | 0.24519 | 0.31907 | 0.89616 | 0.04114 | -0.00687 | 0.02486 | -0.00061 | 0.16887 | -0.02209 | 0.44729 | -0.01002 |

The frozen U_FINAL improved G log loss in **6** 2022 months, harmed it in **6**, tied in **0**, and had a longest improvement streak of **4** months.

## Permutation null

| real_delta_log_loss_vs_G | null_mean_delta_log_loss_vs_G | empirical_p_log_loss | real_delta_brier_vs_G | null_mean_delta_brier_vs_G | empirical_p_brier | real_low_confidence_benefit | empirical_p_low_confidence | real_high_confidence_harm_reduction | empirical_p_high_confidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| -0.15994 | -0.04688 | 0.00498 | -0.06398 | -0.02588 | 0.00498 | 0.15994 | 0.00498 | NA | NA |

The 200 deterministic null replicates permuted the paired EO probability/residual alignment within 2021 year-month × coarse geographic cell while keeping G, outcomes, rows, and the selected formula fixed.

## Closed-form shrinkage diagnostic

| confidence_quintile | rows | mean_u_G | optimal_gamma | optimal_log_loss |
| --- | --- | --- | --- | --- |
| Q1 | 10002.00000 | 0.98505 | 1.01601 | 0.46719 |
| Q2 | 1841.00000 | 0.90348 | 0.76465 | 0.54540 |
| Q3 | 928.00000 | 0.83837 | 1.49999 | 0.10521 |
| Q4 | 0.00000 | NA | NA | NA |
| Q5 | 0.00000 | NA | NA | NA |

These five independently optimized coefficients are diagnostic only and were not deployed.

## Interpretation

The predeclared verdict is **PARTIAL SUCCESS**. This is an uncertainty-weighted multimodal wildfire-risk experiment: static geographic susceptibility plus a frozen Prithvi EO correction weighted by uncertainty in the geographic prior. Results are predictive associations and do not establish causality.

## Reproducibility and safeguards

- 2020: 77,916 frozen OOF rows; 2021: 12,771 past-only development rows; 2022: 10,122 evaluation rows.
- Candidate family/parameters, cutoffs, success criteria, input hashes, and 2021 row hash were frozen before Step 20 read 2022.
- 2022 was evaluated once; the marker and frozen-model hash prevent reopening through this runner.
- Standalone `p_E` came from the existing frozen Step 12 model applied to existing frozen 192-D embeddings.
- `r_E` came from existing offset static+EO predictions; it was not reconstructed from raw embedding concatenation.
- No network or EO service was accessed.
