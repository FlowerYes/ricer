# Step 7 — Bounded fusion study

## Executive summary

The fusion method selected using VALIDATION PR-AUC only was **C5**. On the frozen matched TEST cohort its PR-AUC was 0.781772 and ROC-AUC was 0.855679. The predeclared verdict is **FUSION REMAINS UNHELPFUL**.

No EO data were retrieved. `eo_contract_v2` and the matched TRAIN/VALIDATION/TEST membership were unchanged. TEST was read only after the Step 7 configuration was frozen.

## Validation error complementarity

At threshold 0.5, A/B probability Pearson correlation was 0.627524; prediction disagreement was 31.18% (918/2,944). A alone was correct on 470 rows, B alone on 448, both were correct on 1,481, and both were wrong on 545.

Within disagreement rows, A PR-AUC/ROC-AUC was 0.831549/0.492780; B was 0.862696/0.568088. These subset metrics are descriptive because disagreement is defined by the two predictions.

Model B confidence was summarized by absolute distance from 0.5; the error pattern is preserved in `model_b_confidence_deciles.csv`. Error rates fell overall from 54.58% in the least-confident decile to 2.71% in the most-confident decile, with a local increase in the sixth decile rather than strict monotonicity.

## Validation-only selection

| Model | Validation PR-AUC | Validation ROC-AUC |
|---|---:|---:|
| A | 0.791018 | 0.826586 |
| B | 0.812622 | 0.846188 |
| C1 | 0.829747 | 0.848262 |
| C2 | 0.821018 | 0.856220 |
| C3 | 0.820601 | 0.854216 |
| C4 | 0.818710 | 0.850988 |
| C5 | 0.843768 | 0.859104 |

C2 used only the two clipped base-model logits and spatial-group OOF TRAIN predictions. C3 used a fixed 0.05 alpha grid. C4 kept B primary and searched ten transparent uncertainty rules. C5 fit PCA on TRAIN only and used equal 12-trial budgets for 8/16/32/64 components.

## Frozen TEST evaluation

| Model | TEST PR-AUC | TEST ROC-AUC |
|---|---:|---:|
| A | 0.888164 | 0.903101 |
| B | 0.893739 | 0.928278 |
| C1 | 0.748253 | 0.853246 |
| C2 | 0.910073 | 0.944918 |
| C3 | 0.907990 | 0.943533 |
| C4 | 0.913325 | 0.941291 |
| C5 | 0.781772 | 0.855679 |

C2 selected logistic C = 100.00. C3 selected alpha = 0.50. C4 selected `use_A` with half-width 0.30; its VALIDATION/TEST routing fractions were 35.77%/47.01%. C5 selected 32 PCA dimensions.

## Why naive early fusion hurts

C1 improved over B on VALIDATION (0.829747 versus 0.812622) but collapsed on TEST (0.748253 versus 0.893739). C5 repeated the pattern: the TRAIN-only 32-D compression won validation selection at 0.843768, then fell to 0.781772 on TEST. Compression therefore does not support a pure 192-D dimensionality explanation.

In contrast, all three prediction-level methods transferred above B on TEST (C2 0.910073, C3 0.907990, C4 0.913325). Together with 31.18% validation disagreement, this is evidence that complementary tabular signal exists, but joint feature-level XGBoost fits unstable interactions under the spatial split. This is a generalization diagnosis, not authority to replace the validation-selected C5 after observing TEST.

## Paired uncertainty

The paired grouped-bootstrap C5−B PR-AUC difference was -0.111967 (95% CI -0.155983 to +0.091357). B−A was +0.005575 (95% CI -0.382331 to +0.197303). TEST contains only 3 spatial groups, so intervals are valid for the frozen grouped procedure but coarse.

## Verdict

**FUSION REMAINS UNHELPFUL**

The study stopped after this bounded fusion analysis. No neural fusion, EO retrieval, population scaling, or Prithvi fine-tuning was performed.
