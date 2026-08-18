# Step 6 Matched A/B/C Model Benchmark

## Research question and verdict

Does the frozen 192-D Prithvi representation add predictive value beyond the approved leakage-safe tabular predictors on exactly the same 2020+ observations?

**Verdict: FUSION HURTS under the frozen setup.** Model C's TEST PR-AUC is 0.7483, versus 0.8882 for Model A (C−A -0.1399). The three-spatial-group paired-bootstrap 95% CI is wide and crosses zero, so spatial generalization uncertainty is substantial; nevertheless, the observed fusion degradation is large and no post-TEST retuning was performed.

The negative controls remain **PLAUSIBLE BUT UNVERIFIED**. Results describe fire-vs-unverified-background classification in this frozen cohort, not calibrated wildfire-occurrence probability estimation.

## Exact matched cohort

All A/B/C matrices use identical rows and immutable primary splits.

| Split | Rows | Positive | Negative | Prevalence | Years | Spatial groups |
|---|---:|---:|---:|---:|---|---:|
| TRAIN | 14,314 | 7,784 | 6,530 | 0.5438 | 2020 | 18 |
| VALIDATION | 2,944 | 1,468 | 1,476 | 0.4986 | 2021 | 3 |
| TEST | 1,859 | 929 | 930 | 0.4997 | 2022 | 3 |

The analysis is 2020+ only: TRAIN is 2020, VALIDATION is 2021, and untouched TEST is 2022. Historical 2013–2019 generalization is not evaluated.

## Predictors and preprocessing

Model A uses only the ten approved source predictors: `latitude, longitude, sea_distance, is_holiday, day_of_week, day_of_year, is_weekend, year, month, season`. TRAIN-only median imputation is used for numeric features; TRAIN-only most-frequent imputation and one-hot encoding are used for categorical features, with unknown categories ignored. This produces 30 transformed columns.

Model B uses exactly the frozen 192-D `eo_contract_v2` embedding. Model C concatenates the same 30 tabular columns and 192 EO dimensions (222 total). No row IDs, spatial groups, sensor metadata, product identities, acquisition dates, or target-derived variables enter any predictor matrix.

`eo_contract_v2` is the validated scalable approximation to the bounded pixel-Fmask v1 reference. Tiny-TL is frozen; no Prithvi fine-tuning, LoRA, or label input to the EO pipeline was used.

## Tuning and frozen configuration

Each model received the same deterministic 12-trial XGBoost search. Models were fit on matched TRAIN only and selected on matched VALIDATION average precision, with 75-round early stopping. `scale_pos_weight`=0.838900 was derived from TRAIN only. Thresholds maximize VALIDATION F1 with deterministic tie-breaking. XGBoost 3.3.0 used the `cuda` backend under Python 3.12.3.

`configs/step6_final_models.yaml` and its SHA-256 gate were written before TEST evaluation. TEST was evaluated once; models and thresholds were not changed afterward.

## Primary validation and untouched TEST results

Threshold-dependent columns below use each model's frozen VALIDATION-F1 threshold.

| Model | VAL PR-AUC | TEST PR-AUC | TEST ROC-AUC | TEST log loss | TEST Brier | TEST bal. acc. | TEST F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A Tabular | 0.7910 | 0.8882 | 0.9031 | 0.5237 | 0.1681 | 0.5075 | 0.6698 |
| B Prithvi | 0.8126 | 0.8937 | 0.9283 | 0.3821 | 0.1237 | 0.7726 | 0.8144 |
| C Fusion | 0.8297 | 0.7483 | 0.8532 | 0.9392 | 0.3380 | 0.7812 | 0.8197 |

TEST N=1,859; positives=929; negatives=930; prevalence=0.4997.

## Threshold-dependent TEST results

| Model | Rule | Threshold | Accuracy | Bal. acc. | Precision | Recall | F1 | Specificity | TN/FP/FN/TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A | 0.5 | 0.500000 | 0.9188 | 0.9188 | 0.9069 | 0.9333 | 0.9199 | 0.9043 | 841/89/62/867 |
| A | validation-F1 | 0.263566 | 0.5073 | 0.5075 | 0.5035 | 1.0000 | 0.6698 | 0.0151 | 14/916/0/929 |
| B | 0.5 | 0.500000 | 0.8295 | 0.8294 | 0.8844 | 0.7578 | 0.8162 | 0.9011 | 838/92/225/704 |
| B | validation-F1 | 0.049777 | 0.7725 | 0.7726 | 0.6874 | 0.9989 | 0.8144 | 0.5462 | 508/422/1/928 |
| C | 0.5 | 0.500000 | 0.5245 | 0.5242 | 0.6772 | 0.0926 | 0.1629 | 0.9559 | 889/41/843/86 |
| C | validation-F1 | 0.031676 | 0.7811 | 0.7812 | 0.6965 | 0.9957 | 0.8197 | 0.5667 | 527/403/4/925 |

The low VALIDATION-selected thresholds transferred poorly for Model A in particular, whereas its fixed 0.5 threshold was strong. This is reported without threshold retuning.

## Paired model comparisons

The bootstrap resampled the three scientific TEST spatial groups with replacement for 2,000 deterministic paired replicates.

| Comparison | Δ PR-AUC | 95% CI | Δ ROC-AUC | 95% CI |
|---|---:|---|---:|---|
| B-A | +0.0056 | [-0.3823, +0.1973] | +0.0252 | [-0.0110, +0.3973] |
| C-A | -0.1399 | [-0.1995, +0.2688] | -0.0499 | [-0.1573, +0.3870] |
| C-B | -0.1455 | [-0.1776, +0.2031] | -0.0750 | [-0.4381, +0.0586] |

The central C−A comparison is not materially positive. The point differences are negative for both PR-AUC and ROC-AUC. With only three TEST groups, grouped-bootstrap intervals are necessarily coarse and should not be read as precise population uncertainty.

## Robustness diagnostics

| Spatial group | N | Prevalence | A PR-AUC | B PR-AUC | C PR-AUC | A ROC | B ROC | C ROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| station_09 | 450 | 0.1111 | 0.1147 | 0.3120 | 0.3835 | 0.5150 | 0.8690 | 0.8630 |
| station_22 | 469 | 0.0576 | 0.5516 | 0.1692 | 0.3724 | 0.8387 | 0.8441 | 0.9026 |
| station_24 | 940 | 0.9064 | 0.9115 | 0.9355 | 0.8252 | 0.4193 | 0.7001 | 0.2620 |

The result is strongly spatially heterogeneous. Fusion exceeds tabular PR-AUC in the two low-prevalence groups (`station_09`, `station_22`) but underperforms sharply in positive-dominant `station_24`, which supplies 940/1,859 TEST rows and 852/929 positives. Model B is the strongest overall ranking model, but B−A uncertainty also spans zero.

Sensor robustness is not estimable: 1,857/1,859 TEST rows are S30-only and the remaining two are mixed, single-class controls. There are no TEST L30-only rows. Year robustness is likewise unavailable because TEST contains only 2022.

## Feature importance

Model C assigns 44.68% of total gain to the 192 EO dimensions and 55.32% to approved tabular features. This shows that the booster used EO features, but feature use is not evidence of complementary generalization: observed fusion TEST ranking is worse. Individual latent dimensions are not assigned physical meaning.

## V1-v2 sensitivity evidence

No new Fmask imagery was retrieved. Existing bounded evidence shows 80.00% v1/v2 T4 eligibility agreement, 29.15% exact sequence agreement among jointly eligible rows, mean/median shared frames of 2.73/3 out of 4, and embedding cosine similarity median 0.999704 (p10 0.995671, p90 1.000000). Step 5 remains the real pixel-Fmask validation study; v1 remains the high-rigor reference.

## Limitations and interpretation

- Negative controls are plausible but unverified, limiting target semantics.
- The matched benchmark is bounded to 19,117 EO-eligible 2020+ rows and does not estimate the cost of EO eligibility against all leakage-safe rows.
- Temporal year and spatial group change together across the primary split, so 2022 generalization is jointly temporal-spatial.
- Only three TEST spatial groups make cluster uncertainty broad.
- Nearly all TEST EO stacks are S30-only; L30/mixed robustness is unresolved.
- `eo_contract_v2` uses metadata cloud QA and spectral-nodata masking rather than population pixel-Fmask qualification.
- Tiny-TL remained frozen and was not adapted to this task.

Under this exact design, frozen Prithvi embeddings alone provide competitive ranking signal (Model B), but concatenating them with tabular features hurts the primary TEST comparison. Therefore the current Prithvi fusion representation does not provide demonstrated complementary value beyond Model A.

## Figures and artifacts

- `artifacts/step6/model_benchmark/figures/test_pr_curve.png`
- `artifacts/step6/model_benchmark/figures/test_roc_curve.png`
- `artifacts/step6/model_benchmark/figures/test_pr_auc_ci.png`
- `artifacts/step6/model_benchmark/figures/test_calibration.png`
- `artifacts/step6/model_benchmark/validation_predictions.parquet`
- `artifacts/step6/model_benchmark/test_predictions.parquet`
- `artifacts/step6/model_benchmark/xgb_trials.csv`
- `artifacts/step6/model_benchmark/paired_differences.csv`
- `artifacts/step6/model_benchmark/robustness.csv`
- `artifacts/step6/model_benchmark/feature_importance.csv`
