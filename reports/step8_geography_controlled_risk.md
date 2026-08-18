# Step 8 — Geography-controlled wildfire risk experiment

## Scope and status

This is exploratory method development on the existing 20k-derived cohort. TEST labels were already non-pristine before Step 8. No EO data were retrieved, no remaining population rows were touched, embeddings were not regenerated, and `eo_contract_v2` was unchanged.

The scientific estimand is relative discrimination between confirmed-fire and sampled-background observations after controlling baseline geography. Because controls remain plausible but unverified and matching enforces 50% prevalence, model scores are not population wildfire probabilities.

## Static/dynamic policy

Static baseline features were latitude, longitude, and sea distance. Dynamic tabular features were the seven approved calendar fields only. All weather/environmental fields remained timing-uncertain and excluded. The frozen 192-D T4 embedding was the dynamic EO representation. Full justifications are machine-readable in `static_dynamic_feature_manifest.json`.

## Label-blind stratification selection

| Method | Development strata | TRAIN pairs | VALIDATION pairs | VALIDATION coordinate PR-AUC | VALIDATION coordinate ROC-AUC |
|---|---:|---:|---:|---:|---:|
| grid_1deg | 45 | 1468 | 580 | 0.641553 | 0.626139 |
| static_kmeans_16 | 16 | 1552 | 739 | 0.611244 | 0.589094 |
| grid_1p5deg_sea_quartile | 50 | 1522 | 546 | 0.552558 | 0.557204 |

The frozen selection was `grid_1p5deg_sea_quartile`. It produced 40 active matched strata and 2,230 one-to-one pairs (4,460 rows): 1,522 TRAIN, 546 VALIDATION, and 162 exploratory TEST pairs.

Matching used same stratum/year/month first, then same stratum/year/season, then same stratum/year. No cross-stratum fallback was allowed. Matching distance used standardized static features only.

## Pseudo-replication control

Same-label 10 km/14-day components received inverse-component-size weights normalized within split and class. Effective sample sizes were TRAIN 1279.7, VALIDATION 565.5, and TEST 200.0.

## Geography diagnostics

| Model | Split | PR-AUC | ROC-AUC | Balanced accuracy | Precision | Recall | F1 | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| G1_coordinates | train | 0.741355 | 0.760743 | 0.539750 | 0.520698 | 1.000000 | 0.684814 | 0.243431 |
| G2_static | train | 0.843490 | 0.858806 | 0.510841 | 0.505480 | 1.000000 | 0.671520 | 0.171583 |
| G3_stratum | train | 0.500000 | 0.500000 | 0.500000 | 0.500000 | 0.960578 | 0.657670 | 0.250011 |
| G1_coordinates | validation | 0.558986 | 0.549217 | 0.500000 | 0.500000 | 1.000000 | 0.666667 | 0.249691 |
| G2_static | validation | 0.565783 | 0.530621 | 0.500000 | 0.500000 | 1.000000 | 0.666667 | 0.303306 |
| G3_stratum | validation | 0.500000 | 0.500000 | 0.500000 | 0.500000 | 1.000000 | 0.666667 | 0.250003 |
| G1_coordinates | test | 0.514331 | 0.523167 | 0.500000 | 0.500000 | 1.000000 | 0.666667 | 0.249742 |
| G2_static | test | 0.532786 | 0.517375 | 0.500000 | 0.500000 | 1.000000 | 0.666667 | 0.300804 |
| G3_stratum | test | 0.500000 | 0.500000 | 0.500000 | 0.500000 | 1.000000 | 0.666667 | 0.250015 |

Coordinate-only exploratory TEST ROC-AUC fell from 0.895315 before control to 0.523167; static-only ROC-AUC after control was 0.517375. Stratum ID was exactly chance on TEST.

## Uncertain-background weighting

The shared validation-selected background factor was **0.25**; confirmed-fire weight remained 1.0. This is weighted binary classification, not formal PU learning.

| Background weight | Model | VALIDATION PR-AUC | VALIDATION ROC-AUC |
|---:|---|---:|---:|
| 1.00 | R1_A | 0.534399 | 0.547215 |
| 1.00 | R1_B | 0.685414 | 0.715044 |
| 0.75 | R1_A | 0.534782 | 0.548573 |
| 0.75 | R1_B | 0.682492 | 0.713360 |
| 0.50 | R1_A | 0.525660 | 0.527892 |
| 0.50 | R1_B | 0.688363 | 0.709596 |
| 0.25 | R1_A | 0.534603 | 0.540246 |
| 0.25 | R1_B | 0.691249 | 0.707505 |

## Matched risk models

R1-A used only approved dynamic calendar fields; R1-B used only the frozen T4 embedding; R1-L used component-grouped OOF base predictions and two-logit logistic stacking. Raw coordinates, static features, and stratum ID never entered R1-A/B/L.

| Model | Split | PR-AUC | ROC-AUC | Balanced accuracy | Precision | Recall | F1 | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| R1_A | train | 0.583471 | 0.566589 | 0.516097 | 0.508854 | 0.925099 | 0.656563 | 0.337699 |
| R1_B | train | 0.669281 | 0.699560 | 0.625821 | 0.589528 | 0.828515 | 0.688883 | 0.255121 |
| R1_L | train | 0.669181 | 0.699645 | 0.626150 | 0.589636 | 0.829829 | 0.689410 | 0.313553 |
| R1_A | validation | 0.534603 | 0.540246 | 0.509158 | 0.504647 | 0.994505 | 0.669544 | 0.336936 |
| R1_B | validation | 0.691249 | 0.707505 | 0.640110 | 0.588235 | 0.934066 | 0.721868 | 0.262930 |
| R1_L | validation | 0.691466 | 0.707615 | 0.640110 | 0.587830 | 0.937729 | 0.722653 | 0.325882 |
| R1_A | test | 0.607614 | 0.624314 | 0.524691 | 0.512658 | 1.000000 | 0.677824 | 0.336970 |
| R1_B | test | 0.591180 | 0.677679 | 0.574074 | 0.540816 | 0.981481 | 0.697368 | 0.296714 |
| R1_L | test | 0.591662 | 0.678517 | 0.574074 | 0.540816 | 0.981481 | 0.697368 | 0.341444 |

## Location-conditional robustness

No exploratory TEST stratum met the predeclared stability floor of N≥100 with at least 20 rows per class. The largest stratum, `gs_23_-4_q1` (N=86), had coordinate/dynamic/Prithvi/late-fusion ROC-AUC values 0.523256/0.829097/0.669551/0.670633. These are directional only; all stratum estimates carry the instability warning.

## Calibration and descriptive risk bands

Validation-only quintiles of `R1_L` defined the five bands. Brier scores and reliability bins are reported in `matched_model_metrics.csv` and `calibration.csv`. Scores are relative ranking measures in the matched sample.

| Band | Rows | Mean score | Observed fire fraction |
|---|---:|---:|---:|
| Very Low | 30 | 0.691279 | 0.100000 |
| Low | 33 | 0.797604 | 0.121212 |
| Moderate | 86 | 0.823643 | 0.534884 |
| High | 125 | 0.843634 | 0.648000 |
| Very High | 50 | 0.864614 | 0.560000 |

Observed fire fraction was not monotonic across the five bands. The Very High band declined relative to High, so these bands are not operationally validated categories.

## Verdict

**GEOGRAPHIC SHORTCUT REMOVED — DYNAMIC SIGNAL REMAINS**

The aggregate controlled comparison removes the old coordinate shortcut and retains moderate Prithvi/late-fusion discrimination. The small 324-row matched TEST and absence of any stable-size TEST stratum make this evidence exploratory, not confirmatory.
