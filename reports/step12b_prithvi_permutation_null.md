# Step 12B — Prithvi permutation-null diagnosis

## Status

**NULL CONTROL CLEAN: YES.** The Step 12 TEST set remained sealed throughout this
diagnostic. No frozen Step 12 model or configuration changed.

## Alignment and class orientation

All feature, label, weight, OOF-fold, component, prediction, and evaluation tables
were joined explicitly by `source_row_id`. The total mismatch count was zero.

The positive-class path is consistent: background is 0, fire is 1, XGBoost uses
`binary:logistic`, native `Booster.predict` returns the probability of label 1,
logistic regression uses its class-1 probability column, and ROC-AUC treats label 1
as positive. Mean AUC values for `p` and `1-p` sum to one, as expected; there is no
probability-orientation defect.

## Fixed-model nulls

The frozen E hyperparameter configuration was used for 41 boosting rounds, with no
tuning, early stopping, or validation-based model selection.

| Scenario | Repeats | ROC-AUC mean ± SD | Median | p5–p95 | PR-AUC mean ± SD |
|---|---:|---:|---:|---:|---:|
| Global permutation, selected weighting | 50 | 0.4908 ± 0.1372 | 0.4960 | 0.2734–0.7211 | 0.4265 ± 0.0809 |
| Global permutation, uniform weighting | 50 | 0.5279 ± 0.1258 | 0.5019 | 0.3469–0.7169 | 0.4612 ± 0.1105 |
| Geographic-supergroup permutation, uniform | 50 | 0.9073 ± 0.0038 | 0.9068 | 0.9017–0.9126 | 0.8307 ± 0.0096 |
| Logistic regression, global uniform | 50 | 0.5010 ± 0.0852 | 0.4984 | 0.3650–0.6489 | 0.4563 ± 0.0743 |

The selected-weight result also centers near chance. The original component weights
remain inappropriate for a strict shuffled-label null because those weights were
derived from same-label components, but this interaction did not cause a persistent
below-chance shift in the expanded fixed-model run.

## Exact old-seed replay

The exact original 30 permutation and model seeds reproduced ROC-AUC 0.4302 ± 0.1746.
Holding the XGBoost seed fixed while retaining those exact 30 label permutations gave
0.4425 ± 0.1592. Therefore most of the deficit came from the particular small batch
of label-permutation seeds, not from coupling the model seed to the label seed.

Pooling the 30 old fixed-model label permutations with the independent 50 fixed-model
global-uniform permutations produced an 80-run ROC-AUC null of 0.4959 ± 0.1444
(median 0.4847; p5–p95 0.2665–0.7290).

## Grouping interpretation and root cause

The null distribution is unusually wide because the TRAIN-to-VALIDATION transition
is strongly geography/domain structured and the Prithvi embeddings encode that
structure. A finite global shuffle can randomly assign different fire prevalence to
embedding/geographic regions, producing validation rankings far above or below 0.5.
The original 30 seeds were an unrepresentative low tail of this high-variance null.

Permuting within label-independent 3-degree geographic supergroups intentionally
preserves geographic label prevalence and consequently retains strong predictive
signal (ROC-AUC 0.9073); it is not a chance-null test. Permutation within the existing
10 km/14 day components is infeasible: all 538 TRAIN components are single-label by
construction, so within-component permutation is the identity.

## Decision

The anomaly is not caused by row/label misalignment, inverted positive-class
probabilities, leaked validation labels, changed features, class-count drift, or an
XGBoost-specific implementation defect. The independent fixed-model global nulls and
logistic sanity model center near chance. It is scientifically safe to proceed to the
already-frozen one-time TEST evaluation, subject to explicit user authorization.
