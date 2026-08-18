# Step 15 — Hierarchical susceptibility plus temporal hazard

## Executive summary

This local-only experiment used the already-mined 2020+ cohort and frozen
`eo_contract_v2` embeddings. It retrieved no EO data, processed no pre-2020 rows,
and did not fine-tune Prithvi. The frozen model decomposes relative risk into a
static location baseline and temporal residuals. The confirmatory verdict is
**STATIC SUSCEPTIBILITY ONLY**: no tested temporal addition achieved a grouped 95% interval
that excluded no improvement over G on the full 2021–2022 backtest.

Prithvi nevertheless gave the strongest directional temporal result: GE reduced
overall log loss by -0.040048
and Brier score by -0.017713,
with much better calibration than G, but reduced global PR-AUC/ROC-AUC and had a
grouped interval crossing zero. The sigmoid-gated multimodal model selected before
backtest did not generalize.

## Data and temporal design

- TRAIN: 77,916 rows / 538 components, through 2020-12-31.
- VALIDATION: 5,176 rows / 125 components, 2021-02-01 to 2021-06-30.
- Backtest: 17,717 rows / 133 components, beginning 2021-08-01 and reported separately for 2021 and 2022.
- Components use the frozen 10 km / 14 day same-label rule and never cross temporal partitions.
- Forecast horizon: D-1 to D only. Additional horizons were not run because they are not rigorously constructible from existing row/EO artifacts.
- The quarterly table is a fixed-origin diagnostic: every quarter uses the same frozen model trained through 2020; no future period was used to refit an earlier prediction.

## Feature contracts

Static G uses only `latitude, longitude, sea_distance`. The evaluated
TRAIN-only hierarchical propensity prior was not selected. W is a tabular temporal
hazard name retained for consistency, but it contains only the seven timing-safe
calendar variables `is_holiday, day_of_week, day_of_year, is_weekend, year, month, season`; no weather field was
used because all candidate weather measurements still have uncertain forecast-time
provenance. E uses only the frozen 192-D T4 Prithvi embedding. No geography enters W
or E directly.

Static TRAIN predictions are five-fold grouped OOF predictions. Both W and E were
trained with `logit(p_G)` supplied as XGBoost `base_margin` at fit and prediction.
The low-dimensional gate received only `z_G`, `r_W`, and `r_E`; raw features never
entered it.

## Uncertain-background sensitivity

The VALIDATION-only weight grid selected **0.75**.

| background_weight | model | best_iteration | pr_auc | roc_auc | log_loss | brier_score |
| --- | --- | --- | --- | --- | --- | --- |
| 0.250000 | G_fixed | 36 | 0.670418 | 0.729315 | 0.684024 | 0.244656 |
| 0.500000 | G_fixed | 4 | 0.638771 | 0.742856 | 0.749878 | 0.277748 |
| 0.750000 | G_fixed | 35 | 0.653874 | 0.715066 | 0.626132 | 0.217149 |
| 1.000000 | G_fixed | 13 | 0.632183 | 0.718179 | 0.663605 | 0.235568 |

With static margins and hyperparameters fixed, the direction of EO improvement was
stable across all four weights for log loss, Brier, PR-AUC, and ROC-AUC:
**True**.

| background_weight | modality | pr_auc | roc_auc | log_loss | brier_score | delta_log_loss_vs_G | delta_brier_vs_G | delta_pr_auc_vs_G | delta_roc_auc_vs_G |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.000000 | weather | 0.658928 | 0.707827 | 0.635734 | 0.222251 | 0.009602 | 0.005102 | 0.005054 | -0.007239 |
| 1.000000 | eo | 0.828518 | 0.877389 | 0.451200 | 0.149521 | -0.174933 | -0.067628 | 0.174644 | 0.162323 |
| 0.750000 | weather | 0.659120 | 0.706460 | 0.633669 | 0.221012 | 0.007537 | 0.003863 | 0.005246 | -0.008606 |
| 0.750000 | eo | 0.826006 | 0.876477 | 0.438339 | 0.143772 | -0.187793 | -0.073377 | 0.172133 | 0.161411 |
| 0.500000 | weather | 0.650600 | 0.707276 | 0.631533 | 0.219848 | 0.005401 | 0.002699 | -0.003274 | -0.007790 |
| 0.500000 | eo | 0.816909 | 0.871468 | 0.450744 | 0.146060 | -0.175388 | -0.071089 | 0.163035 | 0.156402 |
| 0.250000 | weather | 0.637592 | 0.695748 | 0.636349 | 0.221961 | 0.010217 | 0.004812 | -0.016282 | -0.019318 |
| 0.250000 | eo | 0.803056 | 0.858056 | 0.507248 | 0.165445 | -0.118885 | -0.051704 | 0.149182 | 0.142990 |

This is an uncertain-background loss sensitivity, not formal PU learning. PU was
skipped because artificial background sampling makes representative-unlabeled and
class-prior assumptions indefensible.

## Frozen gate

Architecture: **sigmoid_gate**, penalty
0.001, parameters `[-2.6442551449758063, 0.22141875194103328, 1.0363918073671337, -1.6987005899736662]`. It was chosen by
the predeclared rule: simplest architecture within 0.002 validation log loss of best. For the selected sigmoid,
EO trust decreases as static susceptibility rises because the fitted susceptibility
slope is negative.

Validation gate behavior:

| tier | rows | mean_gate |
| --- | --- | --- |
| Very Low | 413 | 0.923006 |
| Low | 2338 | 0.866943 |
| Moderate | 2425 | 0.703774 |
| High | 0 | NA |
| Very High | 0 | NA |

Backtest gate behavior:

| susceptibility_tier | rows | mean_gate | min_gate | max_gate |
| --- | --- | --- | --- | --- |
| High | 221 | 0.268993 | 0.181869 | 0.345043 |
| Low | 6434 | 0.855176 | 0.730122 | 0.898613 |
| Moderate | 5164 | 0.678665 | 0.384093 | 0.709184 |
| Very High | 4318 | 0.060766 | 0.058129 | 0.083602 |
| Very Low | 1580 | 0.927694 | 0.923006 | 0.987103 |

## Overall frozen backtest metrics

| model | rows | positives | prevalence | log_loss | brier_score | pr_auc | roc_auc | calibration_intercept | calibration_slope | ece |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G | 17717 | 9015 | 0.508833 | 0.495737 | 0.160399 | 0.885957 | 0.894964 | -0.202718 | 1.946913 | 0.201636 |
| GW | 17717 | 9015 | 0.508833 | 0.491357 | 0.158214 | 0.880649 | 0.896854 | -0.276900 | 1.958771 | 0.157329 |
| GE | 17717 | 9015 | 0.508833 | 0.455689 | 0.142686 | 0.826794 | 0.875234 | -0.409514 | 1.114697 | 0.077678 |
| FINAL | 17717 | 9015 | 0.508833 | 0.506775 | 0.167925 | 0.819000 | 0.831449 | -0.211289 | 1.209938 | 0.059407 |

## Incremental effects with paired grouped 95% intervals

| comparison | metric | observed | ci_lower | ci_upper | valid_replicates | bootstrap_groups |
| --- | --- | --- | --- | --- | --- | --- |
| GW-G | log_loss | -0.004381 | -0.024400 | 0.009619 | 2000 | 133 |
| GW-G | brier_score | -0.002185 | -0.011516 | 0.004602 | 2000 | 133 |
| GW-G | pr_auc | -0.005308 | -0.057400 | 0.030982 | 2000 | 133 |
| GW-G | roc_auc | 0.001890 | -0.022587 | 0.039080 | 2000 | 133 |
| GE-G | log_loss | -0.040048 | -0.174453 | 0.075480 | 2000 | 133 |
| GE-G | brier_score | -0.017713 | -0.074981 | 0.026019 | 2000 | 133 |
| GE-G | pr_auc | -0.059163 | -0.120859 | 0.061531 | 2000 | 133 |
| GE-G | roc_auc | -0.019730 | -0.078608 | 0.091382 | 2000 | 133 |
| FINAL-G | log_loss | 0.011038 | -0.037649 | 0.065643 | 2000 | 133 |
| FINAL-G | brier_score | 0.007526 | -0.014220 | 0.031202 | 2000 | 133 |
| FINAL-G | pr_auc | -0.066957 | -0.227952 | 0.001272 | 2000 | 133 |
| FINAL-G | roc_auc | -0.063515 | -0.171248 | 0.012133 | 2000 | 133 |

The bootstrap used 2,000 replicates over all 133
spatiotemporal backtest components.

## Temporal robustness

| period | model | rows | positives | prevalence | log_loss | brier_score | pr_auc | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | G | 7595 | 3959 | 0.521264 | 0.609281 | 0.209053 | 0.788102 | 0.828270 |
| 2021 | GW | 7595 | 3959 | 0.521264 | 0.603096 | 0.206050 | 0.777891 | 0.825724 |
| 2021 | GE | 7595 | 3959 | 0.521264 | 0.467142 | 0.151272 | 0.820420 | 0.854778 |
| 2021 | FINAL | 7595 | 3959 | 0.521264 | 0.615466 | 0.215118 | 0.736386 | 0.764168 |
| 2022 | G | 10122 | 5056 | 0.499506 | 0.410540 | 0.123892 | 0.933438 | 0.939078 |
| 2022 | GW | 10122 | 5056 | 0.499506 | 0.407513 | 0.122320 | 0.911323 | 0.930736 |
| 2022 | GE | 10122 | 5056 | 0.499506 | 0.447095 | 0.136244 | 0.847658 | 0.914734 |
| 2022 | FINAL | 10122 | 5056 | 0.499506 | 0.425220 | 0.132515 | 0.882937 | 0.936032 |

Quarterly fixed-origin diagnostics:

| period | model | rows | positives | pr_auc | roc_auc | log_loss | brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2021Q3 | G | 3086 | 1659 | 0.802380 | 0.844319 | 0.601949 | 0.205447 |
| 2021Q3 | GW | 3086 | 1659 | 0.805002 | 0.831633 | 0.603139 | 0.205949 |
| 2021Q3 | GE | 3086 | 1659 | 0.806877 | 0.836709 | 0.471027 | 0.151718 |
| 2021Q3 | FINAL | 3086 | 1659 | 0.809845 | 0.805134 | 0.596071 | 0.205948 |
| 2021Q4 | G | 4509 | 2300 | 0.783227 | 0.816156 | 0.614298 | 0.211521 |
| 2021Q4 | GW | 4509 | 2300 | 0.764555 | 0.820058 | 0.603067 | 0.206119 |
| 2021Q4 | GE | 4509 | 2300 | 0.840456 | 0.868284 | 0.464483 | 0.150967 |
| 2021Q4 | FINAL | 4509 | 2300 | 0.684205 | 0.739410 | 0.628740 | 0.221393 |
| 2022Q1 | G | 1386 | 92 | 0.191127 | 0.733364 | 0.613248 | 0.198586 |
| 2022Q1 | GW | 1386 | 92 | 0.217561 | 0.789148 | 0.571564 | 0.181268 |
| 2022Q1 | GE | 1386 | 92 | 0.209329 | 0.812580 | 0.592097 | 0.201047 |
| 2022Q1 | FINAL | 1386 | 92 | 0.287604 | 0.691629 | 0.723491 | 0.246320 |
| 2022Q2 | G | 1542 | 227 | 0.297289 | 0.608318 | 0.636861 | 0.211301 |
| 2022Q2 | GW | 1542 | 227 | 0.335287 | 0.674062 | 0.592815 | 0.193355 |
| 2022Q2 | GE | 1542 | 227 | 0.485719 | 0.912089 | 0.597770 | 0.191423 |
| 2022Q2 | FINAL | 1542 | 227 | 0.281274 | 0.720738 | 0.753745 | 0.260318 |
| 2022Q3 | G | 5694 | 4409 | 0.987092 | 0.970312 | 0.259641 | 0.067173 |
| 2022Q3 | GW | 5694 | 4409 | 0.970289 | 0.945521 | 0.273637 | 0.071941 |
| 2022Q3 | GE | 5694 | 4409 | 0.923529 | 0.885468 | 0.336500 | 0.091104 |
| 2022Q3 | FINAL | 5694 | 4409 | 0.983947 | 0.974107 | 0.228895 | 0.058082 |
| 2022Q4 | G | 1500 | 328 | 0.575856 | 0.820413 | 0.563395 | 0.180323 |
| 2022Q4 | GW | 1500 | 328 | 0.676041 | 0.818228 | 0.573634 | 0.186065 |
| 2022Q4 | GE | 1500 | 328 | 0.757602 | 0.932776 | 0.578039 | 0.190991 |
| 2022Q4 | FINAL | 1500 | 328 | 0.508695 | 0.860451 | 0.557142 | 0.178528 |

## Within-susceptibility evaluation

Tiers use TRAIN-OOF G quantiles only. Rows flagged unstable have fewer than 200 rows,
fewer than 30 positives, or fewer than 30 backgrounds.

| tier | model | rows | positives | prevalence | warning | pr_auc | roc_auc | log_loss | brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Very Low | G | 1580 | 28 | 0.017722 | unstable_small_or_single_class | 0.054369 | 0.843106 | 0.356097 | 0.091344 |
| Very Low | GW | 1580 | 28 | 0.017722 | unstable_small_or_single_class | 0.114286 | 0.864691 | 0.354019 | 0.091292 |
| Very Low | GE | 1580 | 28 | 0.017722 | unstable_small_or_single_class | 0.489053 | 0.988839 | 0.171781 | 0.037345 |
| Very Low | FINAL | 1580 | 28 | 0.017722 | unstable_small_or_single_class | 0.016364 | 0.454851 | 0.325066 | 0.084389 |
| Low | G | 6434 | 833 | 0.129468 | NA | 0.266665 | 0.582431 | 0.544645 | 0.177184 |
| Low | GW | 6434 | 833 | 0.129468 | NA | 0.283239 | 0.632607 | 0.544663 | 0.177648 |
| Low | GE | 6434 | 833 | 0.129468 | NA | 0.379196 | 0.746853 | 0.505041 | 0.171404 |
| Low | FINAL | 6434 | 833 | 0.129468 | NA | 0.170313 | 0.594368 | 0.547952 | 0.181941 |
| Moderate | G | 5164 | 3996 | 0.773819 | NA | 0.783948 | 0.378730 | 0.659623 | 0.233593 |
| Moderate | GW | 5164 | 3996 | 0.773819 | NA | 0.796523 | 0.521814 | 0.642904 | 0.225298 |
| Moderate | GE | 5164 | 3996 | 0.773819 | NA | 0.842927 | 0.641040 | 0.554403 | 0.183721 |
| Moderate | FINAL | 5164 | 3996 | 0.773819 | NA | 0.780899 | 0.481041 | 0.704221 | 0.255957 |
| High | G | 221 | 207 | 0.936652 | unstable_small_or_single_class | 0.953184 | 0.634403 | 0.332794 | 0.086322 |
| High | GW | 221 | 207 | 0.936652 | unstable_small_or_single_class | 0.976477 | 0.682540 | 0.321790 | 0.083389 |
| High | GE | 221 | 207 | 0.936652 | unstable_small_or_single_class | 0.976259 | 0.706349 | 0.248961 | 0.067591 |
| High | FINAL | 221 | 207 | 0.936652 | unstable_small_or_single_class | 0.911761 | 0.494479 | 0.366729 | 0.098880 |
| Very High | G | 4318 | 3951 | 0.915007 | NA | 0.964976 | 0.796434 | 0.286303 | 0.076914 |
| Very High | GW | 4318 | 3951 | 0.915007 | NA | 0.933377 | 0.621387 | 0.289620 | 0.077345 |
| Very High | GE | 4318 | 3951 | 0.915007 | NA | 0.859368 | 0.310334 | 0.378563 | 0.093208 |
| Very High | FINAL | 4318 | 3951 | 0.915007 | NA | 0.893645 | 0.606287 | 0.282946 | 0.075863 |

## Residual permutation controls

G was held fixed. TRAIN temporal feature rows were deterministically permuted and
only the corresponding residual learner was refit for 20 replicates. Observed
VALIDATION deltas and empirical log-loss p-values are frozen in the config:
`{"eo": {"delta_brier": -0.07337674294641369, "delta_log_loss": -0.18779294376995465, "delta_pr_auc": 0.17213259000630188, "delta_roc_auc": 0.16141062961998764, "empirical_p_log_loss": 0.047619047619047616}, "weather": {"delta_brier": 0.0038625291647545745, "delta_log_loss": 0.007536871785713162, "delta_pr_auc": 0.005246498842073732, "delta_roc_auc": -0.008605973661709343, "empirical_p_log_loss": 0.9523809523809523}}`.

| kind | delta_log_loss_mean | delta_log_loss_std | delta_brier_mean | delta_brier_std | delta_pr_auc_mean | delta_pr_auc_std | delta_roc_auc_mean | delta_roc_auc_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| eo | 0.023599 | 0.041174 | 0.011530 | 0.019664 | -0.076653 | 0.095439 | -0.049092 | 0.100691 |
| weather | 0.001357 | 0.002787 | 0.000625 | 0.001253 | -0.015717 | 0.017365 | -0.002065 | 0.009092 |

## Relative-risk bands and calibration

Bands use VALIDATION-only cutoffs and describe relative wildfire risk under the sampled
case/background construction, not absolute population ignition probabilities.

| period | risk_band | rows | positives | observed_fire_fraction | ci_lower | ci_upper | monotonic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| overall | Very Low | 5713 | 1072 | 0.187642 | 0.177729 | 0.197975 | False |
| overall | Low | 2843 | 1101 | 0.387267 | 0.369524 | 0.405314 | False |
| overall | Moderate | 2438 | 1339 | 0.549221 | 0.529408 | 0.568879 | False |
| overall | High | 1019 | 441 | 0.432777 | 0.402665 | 0.463394 | False |
| overall | Very High | 5704 | 5062 | 0.887447 | 0.878983 | 0.895390 | False |
| 2021 | Very Low | 3378 | 993 | 0.293961 | 0.278839 | 0.309551 | False |
| 2021 | Low | 1657 | 1045 | 0.630658 | 0.607143 | 0.653569 | False |
| 2021 | Moderate | 1445 | 1122 | 0.776471 | 0.754273 | 0.797202 | False |
| 2021 | High | 529 | 305 | 0.576560 | 0.534051 | 0.617965 | False |
| 2021 | Very High | 586 | 494 | 0.843003 | 0.811326 | 0.870213 | False |
| 2022 | Very Low | 2335 | 79 | 0.033833 | 0.027231 | 0.041966 | True |
| 2022 | Low | 1186 | 56 | 0.047218 | 0.036539 | 0.060820 | True |
| 2022 | Moderate | 993 | 217 | 0.218530 | 0.193938 | 0.245291 | True |
| 2022 | High | 490 | 136 | 0.277551 | 0.239750 | 0.318813 | True |
| 2022 | Very High | 5118 | 4568 | 0.892536 | 0.883755 | 0.900728 | True |

Reliability-bin data for G, GW, GE, and FINAL are stored in
`artifacts/step15/calibration.csv` (40 rows). The overall bands were
not monotonic; 2021 was not monotonic, while 2022 was monotonic.

## Sanity checks and limitations

- Existing provenance confirms exactly four distinct EO acquisitions per backtest row, all 1–90 days before D and separated by at least five days.
- Frozen model reloads reproduce VALIDATION predictions by `source_row_id`.
- Installed XGBoost behavior was tested to ensure predictions change when the required raw-logit base margin is supplied.
- Selection of background weight, gate architecture, gate parameters, and risk cutoffs used TRAIN/VALIDATION only.
- The backtest was opened exactly once and no post-backtest tuning occurred.
- W should not be interpreted as measured weather hazard; it is calendar-only until timing-safe weather fields exist.
- Metrics describe this sampled cohort and are not calibrated real-world ignition probabilities.
