# Step 16 — Explaining the 2021 versus 2022 Prithvi regime shift

## Executive conclusion

The regime difference is **mixed, dominated by static/control composition**, with
material EO representation and calibration drift. It is not explained by degraded
HLS input quality. The 2022 cohort is much easier for static geography: G ROC-AUC
rose from 0.8283 to 0.9391, the frozen G-score standardized difference was 0.848,
and 42.66% of 2022 rows occupied the Very High susceptibility tier versus none in
2021. This creates a ceiling/extrapolation regime in which GE particularly harms
the 2022 Very High stratum.

The cleanest compositional diagnostic is tier standardization: GE−G log loss for
native 2022 was +0.0366 (harm), but became −0.0379 after reweighting 2022 to the
2021 tier mix. This has full target-tier support. The richer tier+geography+label
standardization retained +0.0238 harm but covered only 43.62% of the 2021 target
composition, so it cannot identify a full-population counterfactual and is reported
only as a low-overlap sensitivity.

## Basic distributions and static difficulty

| feature | year_2021_mean | year_2021_std | year_2021_median | year_2022_mean | year_2022_std | year_2022_median | standardized_difference_2022_minus_2021 | wasserstein_distance | ks_statistic | jensen_shannon_distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| is_fire | 0.52126 | 0.49958 | 1.00000 | 0.49951 | 0.50002 | 0.00000 | -0.04353 | 0.02176 | 0.02176 | NA |
| latitude | 32.65530 | 1.50804 | 33.70900 | 34.09208 | 1.45209 | 35.02553 | 0.97058 | 1.43678 | 0.66987 | NA |
| longitude | -6.04086 | 0.80754 | -5.72325 | -5.42185 | 2.12122 | -5.74954 | 0.38569 | 1.08352 | 0.25272 | NA |
| sea_distance | 210322.88233 | 74140.91876 | 182811.36000 | 89960.02561 | 61124.97681 | 58788.72450 | -1.77147 | 120362.85672 | 0.68423 | NA |
| p_G | 0.46115 | 0.08063 | 0.52132 | 0.62377 | 0.25903 | 0.63354 | 0.84772 | 0.18822 | 0.50603 | NA |
| component_size | 1325.69440 | 1057.06089 | 1402.00000 | 2350.69156 | 1182.11761 | 2391.00000 | 0.91409 | 1024.99729 | 0.45725 | NA |
| eo_residual | -0.04118 | 1.55001 | 0.14179 | -0.10661 | 1.14739 | -0.28550 | -0.04798 | 0.46611 | 0.13716 | NA |
| embedding_norm | 12.75398 | 0.49232 | 12.69198 | 12.86207 | 0.79727 | 12.68439 | 0.16314 | 0.17963 | 0.12572 | NA |
| categorical:susceptibility_tier | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0.61467 |
| categorical:coarse_cell | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0.42718 |
| categorical:fine_cell | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0.95266 |
| categorical:sensor_composition | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0.02435 |
| categorical:is_fire | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0.01848 |
| count:row | 7595.00000 | NA | NA | 10122.00000 | NA | NA | NA | NA | NA | NA |
| count:component | 74.00000 | NA | NA | 59.00000 | NA | NA | NA | NA | NA | NA |
| count:coarse_group | 5.00000 | NA | NA | 4.00000 | NA | NA | NA | NA | NA | NA |
| count:fine_group | 11.00000 | NA | NA | 10.00000 | NA | NA | NA | NA | NA | NA |

Susceptibility composition:

| tier | share_2021 | share_2022 |
| --- | --- | --- |
| Very Low | 0.06781 | 0.10522 |
| Low | 0.35958 | 0.36584 |
| Moderate | 0.57261 | 0.08052 |
| High | 0.00000 | 0.02183 |
| Very High | 0.00000 | 0.42660 |

Frozen G class overlap fell from 0.303 in 2021 to 0.178 in 2022. Positive/background
mean G scores were 0.510/0.408 in 2021 and 0.833/0.415 in 2022. This answers the
static-ease question affirmatively: **2022 was dominated by locations where static
geography nearly determined the sampled label**, especially the large Very High
positive stratum and Very Low all-background stratum.

Control construction diagnostics:

| year | class | rows | latitude_mean | latitude_std | longitude_mean | longitude_std | p_G_mean | p_G_std | coarse_groups | station_groups | component_size_mean | nearest_neighbor_agreement | nearest_neighbor_distance_km_median | positive_neighbor_agreement | background_neighbor_agreement | station_prevalence_min | station_prevalence_median | station_prevalence_max | static_G_roc_auc | static_G_pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | background | 3636 | 31.57936 | 1.41562 | -6.51604 | 0.79585 | 0.40830 | 0.07950 | 5 | 3 | 2149.66337 | 0.98934 | 0.09370 | 0.99924 | 0.97855 | 0.10223 | 0.65335 | 0.82011 | 0.82827 | 0.78810 |
| 2021 | fire | 3959 | 33.64346 | 0.69481 | -5.60445 | 0.52113 | 0.50970 | 0.04179 | 4 | 3 | 568.94999 | 0.98934 | 0.09370 | 0.99924 | 0.97855 | 0.10223 | 0.65335 | 0.82011 | 0.82827 | 0.78810 |
| 2022 | background | 5066 | 33.26046 | 1.48082 | -5.03467 | 2.82419 | 0.41534 | 0.15547 | 4 | 3 | 2069.47217 | 0.99249 | 0.11884 | 0.99822 | 0.98677 | 0.05825 | 0.11038 | 0.90602 | 0.93908 | 0.93344 |
| 2022 | fire | 5056 | 34.92535 | 0.79809 | -5.80980 | 0.84637 | 0.83262 | 0.15151 | 4 | 3 | 2632.46717 | 0.99249 | 0.11884 | 0.99822 | 0.98677 | 0.05825 | 0.11038 | 0.90602 | 0.93908 | 0.93344 |

Nearest-coordinate label agreement was already extreme and increased from 98.93%
to 99.25%. Fine-cell composition had Jensen–Shannon distance 0.953. The calendar
domain classifier deliberately excluded literal year but still achieved ROC-AUC
0.848, demonstrating markedly different seasonal sampling support.

## Prithvi representation shift

- Mean absolute per-dimension 2022−2021 SMD: 0.440; RMS: 0.555; maximum: 1.455.
- Dimensions with |SMD| > 0.2: 132/192; with |SMD| > 0.5: 75/192.
- PCA-whitened 2021−2022 centroid distance: 3.466; 32 PCs explain 99.63% variance.
- RBF MMD²: 0.155 on 2000 rows/domain.
- Held-out grouped Prithvi year-classifier ROC-AUC: 0.767.

All held-out year classifiers:

| representation | roc_auc | pr_auc | rows | folds | group |
| --- | --- | --- | --- | --- | --- |
| static | 0.70033 | 0.77018 | 17717 | 5 | spatiotemporal_component |
| dynamic_calendar_without_year | 0.84804 | 0.91013 | 17717 | 5 | spatiotemporal_component |
| Prithvi_embedding | 0.76707 | 0.76830 | 17717 | 5 | spatiotemporal_component |
| G_score | 0.53854 | 0.76588 | 17717 | 5 | spatiotemporal_component |
| EO_residual | 0.18585 | 0.40118 | 17717 | 5 | spatiotemporal_component |

Conditional shifts persist after controlling individually for susceptibility tier,
broad geography, and class:

| conditioning | level | rows_2021 | rows_2022 | train_standardized_centroid_distance | rms_dimension_shift | mean_absolute_dimension_shift |
| --- | --- | --- | --- | --- | --- | --- |
| tier | Low | 2731 | 3703 | 6.06035 | 0.43737 | 0.36089 |
| tier | Moderate | 4349 | 815 | 6.51238 | 0.46999 | 0.35353 |
| tier | Very Low | 515 | 1065 | 15.03311 | 1.08492 | 0.91254 |
| geography | c10_-3 | 2588 | 2446 | 6.37311 | 0.45994 | 0.36588 |
| geography | c11_-2 | 4446 | 4199 | 10.48656 | 0.75680 | 0.60779 |
| geography | c11_-3 | 185 | 919 | 9.20120 | 0.66404 | 0.50852 |
| class | 0 | 3636 | 5066 | 6.29445 | 0.45426 | 0.37865 |
| class | 1 | 3959 | 5056 | 9.98588 | 0.72067 | 0.57496 |

This supports EO representation/domain drift beyond a pure change in locations,
although it does not by itself prove changed fire mechanisms.

## EO provenance and quality

| year | rows | frames | S30_only_fraction | L30_only_fraction | mixed_fraction | candidate_count_mean | candidate_count_median | selected_frame_count_mean | days_before_mean | days_before_median | days_before_p10 | days_before_p90 | spacing_days_mean | spacing_days_median | valid_fraction_mean | nodata_fraction_mean | cloud_fraction_available | cloud_fraction_mean_when_available | unique_products | frame_requests_per_unique_product | products_reused_fraction | unique_tiles | embedding_norm_mean | embedding_norm_std | unique_embedding_checksum_fraction | frame_0_days_before_mean | frame_1_days_before_mean | frame_2_days_before_mean | frame_3_days_before_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | 7595 | 30380 | 1.00000 | 0.00000 | 0.00000 | 4.00000 | 4.00000 | 4.00000 | 16.69579 | 15.00000 | 2.00000 | 33.00000 | 8.11358 | 5.00000 | 0.97450 | 0.02550 | 0.00000 | NA | 445 | 68.26966 | 0.94382 | 14 | 12.75398 | 0.49232 | 0.99987 | 28.77762 | 20.72732 | 12.84134 | 4.43687 |
| 2022 | 10122 | 40488 | 0.99881 | 0.00000 | 0.00119 | 4.00000 | 4.00000 | 4.00000 | 17.10415 | 13.50000 | 2.00000 | 36.00000 | 7.84160 | 5.00000 | 0.98753 | 0.01247 | 0.00000 | NA | 498 | 81.30120 | 0.93173 | 13 | 12.86207 | 0.79727 | 1.00000 | 28.86327 | 21.09741 | 13.11747 | 5.33847 |

Both years were essentially S30-only, candidate/selected counts were exactly four,
mean acquisition recency differed by only 0.41 day, and 2022 valid fraction was
higher (98.75% versus 97.45%). Cloud/shadow/snow statistics are not recoverable from
the existing v2 spectral-nodata-only provenance: their sentinel availability is 0%,
so no cloud-quality comparison is claimed. The database candidate count reflects
the materialized four-frame selection, not a wider archive candidate pool.

## Conditional EO effects

| year | tier | rows | prevalence | delta_log_loss | delta_brier_score | delta_pr_auc | delta_roc_auc | eo_residual_pearson_with_G_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | Low | 2731 | 0.15159 | -0.17365 | -0.06180 | 0.06912 | 0.10970 | 0.31633 |
| 2021 | Moderate | 4349 | 0.80869 | -0.10887 | -0.05235 | 0.04375 | 0.16713 | 0.14395 |
| 2021 | Very Low | 515 | 0.05437 | -0.25598 | -0.08234 | 0.90839 | 0.49795 | 0.54988 |
| 2022 | High | 221 | 0.93665 | -0.08383 | -0.01873 | 0.02307 | 0.07195 | 0.07592 |
| 2022 | Low | 3703 | 0.11315 | 0.05926 | 0.03554 | 0.22513 | 0.35330 | 0.34779 |
| 2022 | Moderate | 815 | 0.58773 | -0.08574 | -0.03666 | -0.02014 | -0.05808 | 0.45912 |
| 2022 | Very High | 4318 | 0.91501 | 0.09226 | 0.01629 | -0.10561 | -0.48610 | -0.21124 |
| 2022 | Very Low | 1065 | 0.00000 | NA | NA | NA | NA | NA |

The year effect does not disappear entirely after conditioning. GE improves log
loss in both years' Moderate tier (−0.109 in 2021; −0.086 in 2022), but the shared
Low tier changes from −0.174 benefit to +0.059 harm. The dominant 2022 Very High
tier is harmed by +0.092 and has negative Pearson EO/error alignment (−0.211); no
2021 rows occupy that tier, so this is extrapolation/non-overlap evidence rather
than a clean same-tier temporal comparison.

Stable broad-geography groups:

| year | coarse_cell | rows | prevalence | delta_log_loss | delta_pr_auc | delta_roc_auc | eo_residual_pearson_with_G_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | c10_-3 | 2588 | 0.10626 | -0.19129 | 0.01521 | 0.16201 | 0.22659 |
| 2021 | c11_-2 | 4446 | 0.80589 | -0.11218 | 0.03253 | 0.08153 | 0.17102 |
| 2021 | c11_-3 | 185 | 0.39459 | 0.03639 | 0.03597 | 0.46979 | 0.31784 |
| 2021 | c9_-3 | 335 | 0.08358 | -0.25705 | 0.88615 | 0.49756 | 0.61609 |
| 2022 | c10_-3 | 2446 | 0.11038 | 0.01145 | 0.36006 | 0.59569 | 0.41126 |
| 2022 | c11_-1 | 2558 | 0.05825 | 0.00871 | -0.02747 | -0.00777 | 0.10574 |
| 2022 | c11_-2 | 4199 | 0.92117 | 0.08726 | -0.09454 | -0.46439 | -0.19414 |
| 2022 | c11_-3 | 919 | 0.83678 | -0.05079 | 0.01762 | 0.04577 | 0.24157 |

The shared c11_-2 group is most consequential: GE improves 2021 log loss by −0.112
but worsens 2022 by +0.087, while its prevalence rises from 80.6% to 92.1%. c10_-3
also changes from −0.191 to +0.011. This shows within-group drift in addition to
different group weights.

Overall EO residual alignment with static error:

| year | rows | eo_residual_mean | eo_residual_pearson_with_G_error | eo_residual_spearman_with_G_error |
| --- | --- | --- | --- | --- |
| 2021 | 7595 | -0.04118 | 0.52978 | 0.39003 |
| 2022 | 10122 | -0.10661 | 0.14344 | 0.08758 |

## Calibration drift

| year | model | log_loss | brier_score | pr_auc | roc_auc | ece | calibration_intercept | calibration_slope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | G | 0.60928 | 0.20905 | 0.78810 | 0.82827 | 0.27260 | 0.75699 | 5.26033 |
| 2021 | GE | 0.46714 | 0.15127 | 0.82042 | 0.85478 | 0.06110 | 0.24009 | 0.98643 |
| 2022 | G | 0.41054 | 0.12389 | 0.93344 | 0.93908 | 0.17408 | -1.23662 | 1.80298 |
| 2022 | GE | 0.44709 | 0.13624 | 0.84766 | 0.91473 | 0.16166 | -1.36453 | 1.63373 |
| 2022 | GE_with_2021_calibration_diagnostic | 0.47984 | 0.14942 | 0.84766 | 0.91473 | NA | NA | NA |
| 2022 | GE_with_2022_in_sample_oracle_calibration | 0.37657 | 0.10632 | 0.84766 | 0.91473 | NA | NA | NA |

GE is close to calibrated in 2021 (intercept 0.240, slope 0.986) but not in 2022
(−1.365, 1.634). Applying the 2021 calibration mapping to 2022 worsens log loss from
0.447 to 0.480. An in-sample 2022 oracle mapping reaches 0.377, showing a substantial
probability-scale component, but calibration cannot explain the GE ranking decline
(PR-AUC 0.848 versus G 0.933; ROC-AUC 0.915 versus 0.939). The oracle is diagnostic,
not a performance claim or deployed recalibration.

## Temporal transition

| period | rows | prevalence | mean_susceptibility | mean_eo_residual | delta_log_loss | delta_pr_auc | delta_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2021Q3 | 3086 | 0.53759 | 0.46679 | 0.16422 | -0.13092 | 0.00450 | -0.00761 |
| 2021Q4 | 4509 | 0.51009 | 0.45729 | -0.18176 | -0.14982 | 0.05723 | 0.05213 |
| 2022Q1 | 1386 | 0.06638 | 0.42261 | -0.32589 | -0.02115 | 0.01820 | 0.07922 |
| 2022Q2 | 1542 | 0.14721 | 0.43183 | -0.09093 | -0.03909 | 0.18843 | 0.30377 |
| 2022Q3 | 5694 | 0.77432 | 0.76130 | -0.12260 | 0.07686 | -0.06356 | -0.08484 |
| 2022Q4 | 1500 | 0.21867 | 0.48491 | 0.14054 | 0.01464 | 0.18175 | 0.11236 |

The clearest regime change begins in **2022 Q3**, where GE−G log loss becomes +0.0769
after remaining favorable through Q2. July is the first clearly harmful month
(+0.0626); September is worst (+0.1956). This coincides with a sharp rise in mean G
susceptibility to 0.761 and prevalence to 77.4% in Q3.

Monthly details:

| period | rows | prevalence | delta_log_loss | delta_pr_auc | delta_roc_auc |
| --- | --- | --- | --- | --- | --- |
| 2021-08 | 1169 | 0.37553 | -0.08012 | 0.00039 | -0.01846 |
| 2021-09 | 1917 | 0.63641 | -0.16190 | 0.00683 | -0.00034 |
| 2021-10 | 2004 | 0.60579 | -0.16878 | 0.01526 | 0.02515 |
| 2021-11 | 1347 | 0.48033 | -0.16894 | 0.11769 | 0.10844 |
| 2021-12 | 1158 | 0.37910 | -0.09474 | -0.01276 | -0.01151 |
| 2022-01 | 454 | 0.00000 | NA | NA | NA |
| 2022-02 | 468 | 0.12179 | 0.03277 | -0.14788 | -0.13102 |
| 2022-03 | 464 | 0.07543 | -0.06674 | 0.10887 | 0.38834 |
| 2022-04 | 497 | 0.12877 | -0.06896 | 0.23333 | 0.45331 |
| 2022-05 | 513 | 0.12476 | -0.04576 | 0.06400 | 0.01399 |
| 2022-06 | 532 | 0.18609 | -0.00476 | 0.11536 | 0.40058 |
| 2022-07 | 4697 | 0.90505 | 0.06261 | -0.02856 | -0.09786 |
| 2022-08 | 529 | 0.21550 | 0.09838 | -0.07398 | 0.01691 |
| 2022-09 | 468 | 0.09402 | 0.19558 | -0.03459 | 0.19811 |
| 2022-10 | 681 | 0.42584 | -0.03155 | 0.05443 | 0.05947 |
| 2022-11 | 429 | 0.00000 | NA | NA | NA |
| 2022-12 | 390 | 0.09744 | 0.04800 | 0.19097 | 0.45731 |

## Composition standardization

| source_year | target_composition_year | scheme | delta_log_loss | delta_brier_score | delta_pr_auc | delta_roc_auc | effective_sample_size | target_common_support_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | 2021 | native | -0.14214 | -0.05778 | 0.03232 | 0.02651 | 7595.00000 | 1.00000 |
| 2021 | 2022 | tier | -0.17989 | -0.06434 | 0.04532 | 0.05021 | 4226.81122 | 0.55157 |
| 2021 | 2022 | tier_geography | -0.14045 | -0.05302 | 0.03886 | 0.12168 | 2034.35908 | 0.27554 |
| 2021 | 2022 | tier_geography_prevalence | -0.16507 | -0.05961 | 0.03534 | 0.14822 | 2601.80710 | 0.27554 |
| 2022 | 2022 | native | 0.03655 | 0.01235 | -0.08578 | -0.02434 | 10122.00000 | 1.00000 |
| 2022 | 2021 | tier | -0.03792 | -0.01093 | -0.02625 | -0.01127 | 2266.31000 | 1.00000 |
| 2022 | 2021 | tier_geography | 0.00878 | 0.01344 | 0.23135 | 0.34227 | 2514.12173 | 0.88966 |
| 2022 | 2021 | tier_geography_prevalence | 0.02377 | 0.01782 | 0.26173 | 0.42729 | 2445.40874 | 0.43621 |

Tier-only reweighting has the strongest interpretable support: every 2021 target
tier is represented in 2022, and it reverses the 2022 log-loss conclusion. Richer
standardizations are unstable because year-specific geography/label strata have
poor overlap. Therefore composition explains most of the aggregate sign reversal,
but shared-tier and shared-group changes leave representation/calibration and
possibly concept drift as material residual explanations.

## Root-cause classification

- **A. STATIC-COMPOSITION SHIFT — strong.** susceptibility-tier JS distance 0.615; p_G SMD 0.848; 42.66% of 2022 was Very High versus 0% in 2021; tier reweighting changed 2022 GE-G log loss from +0.0366 to -0.0379.
- **B. CONTROL-SAMPLING SHIFT — strong.** fine-cell JS distance 0.953; G ROC rose 0.828 to 0.939; nearest-neighbor label agreement rose 0.9893 to 0.9925; calendar-without-year domain AUC 0.848.
- **C. EO INPUT/QUALITY SHIFT — not supported.** near-identical S30 composition/timing and lower 2022 nodata; cloud QA unavailable under v2 spectral-nodata provenance.
- **D. EO REPRESENTATION DRIFT — material.** embedding year AUC 0.767; mean absolute per-dimension SMD 0.440; MMD^2 0.155; shifts remain within shared tiers/groups/classes.
- **E. CALIBRATION DRIFT — material.** GE calibration changed from intercept/slope 0.240/0.986 to -1.365/1.634; 2021 calibration worsened 2022, while 2022 oracle calibration indicates a large probability-scale component.
- **F. TRUE CONCEPT DRIFT — possible but not isolated.** EO-error Pearson correlation fell 0.530 to 0.143 and became -0.211 in 2022 Very High, but non-overlap of that tier prevents separating temporal concept drift from extrapolation/control construction.

Dominant classification: **G. MIXED**, primarily composition/control sampling, then
representation and calibration drift. “True concept drift” remains a residual
hypothesis because the largest harmful 2022 tier has no 2021 support.

## Ranked next-model options — proposed only, not run

1. **Rolling, past-only calibration stratified by broad susceptibility.** Highest simplicity and direct support; update only from labels available before each forecast period.
2. **Temporally validated susceptibility-conditioned EO shrinkage.** Use a tiny monotone or pooled-tier gate to protect high-susceptibility extrapolation; validate strictly forward.
3. **Recency-weighted rolling E residual retraining with a temporal ensemble.** Address residual representation/concept drift only after simpler calibration and shrinkage are exhausted.

No model, split, embedding, EO contract, or frozen Step 15 prediction was changed.
No EO retrieval or Prithvi fine-tuning occurred.
