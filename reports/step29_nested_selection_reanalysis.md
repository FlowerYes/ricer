# Step 29 nested architecture-selection and CAL reanalysis

**Append-only repair analysis.** Existing R1 OOF/base predictions only; no EO access, representation generation, cohort change, or historical result overwrite.

## Design and scope

The five existing overlap-component-safe outer folds were retained. Within each outer-training portion, C9, C10, and C11 were compared using four inner held folds. Candidate fitting and early stopping excluded both the inner-held fold and the eventual outer-held fold. The architecture was selected by pooled inner concordance, then MRR, Top-1, and candidate name as deterministic tie-breakers. After selection, the already-saved candidate-specific OOF prediction for the untouched outer fold was used. Thus no outer outcome influenced the fusion-layer choice.

**Important irreducible limit:** saved A/B2 inputs are globally OOF under the original five folds, not outer-nested base scores. For inner rows, the upstream A/B2 learner may have trained on the eventual outer-held fold. Therefore this is a nested **fusion-layer** selection estimate, stronger than global C11 selection but not a fully nested estimate of the complete base-plus-fusion stack. Fully removing this limit would require retraining the base pipelines and is outside this existing-prediction repair.

All 2,008 rows, 352 risk sets, 261 connected events, and 160 row-overlap components were retained. No event, overlap component, or reused source row crosses an outer fold. Component-clustered intervals are primary because 41 overlap components contain multiple connected events; requested connected-event intervals are shown as sensitivity estimates.

## Architecture selection

- C9 selected: **0/5** outer folds.
- C10 selected: **0/5** outer folds.
- C11 selected: **5/5** outer folds.

## Pooled metrics

| Model | Top-1 | MRR | Concordance |
|---|---:|---:|---:|
| NESTED | 0.3352 | 0.5477 | 0.6086 |
| C11_RANKFUSION | 0.3352 | 0.5477 | 0.6086 |
| A | 0.3077 | 0.5205 | 0.5515 |
| B2 | 0.3040 | 0.5279 | 0.5976 |
| CAL | 0.3438 | 0.5424 | 0.5627 |

## Paired inference

| Comparison | Metric | Difference | 95% overlap-component CI | 95% connected-event CI |
|---|---|---:|---:|---:|
| NESTED-A | top1 | +0.0275 | [-0.0319, +0.0777] | [-0.0325, +0.0903] |
| NESTED-A | mrr | +0.0271 | [-0.0138, +0.0610] | [-0.0141, +0.0708] |
| NESTED-A | concordance | +0.0571 | [+0.0145, +0.0961] | [+0.0081, +0.1072] |
| NESTED-B2 | top1 | +0.0312 | [+0.0032, +0.0661] | [+0.0057, +0.0585] |
| NESTED-B2 | mrr | +0.0197 | [+0.0014, +0.0428] | [+0.0026, +0.0382] |
| NESTED-B2 | concordance | +0.0110 | [-0.0103, +0.0342] | [-0.0088, +0.0311] |
| NESTED-CAL | top1 | -0.0085 | [-0.0805, +0.0472] | [-0.0754, +0.0619] |
| NESTED-CAL | mrr | +0.0053 | [-0.0505, +0.0475] | [-0.0420, +0.0535] |
| NESTED-CAL | concordance | +0.0459 | [-0.0226, +0.0989] | [-0.0096, +0.1015] |
| C11_RANKFUSION-A | top1 | +0.0275 | [-0.0319, +0.0777] | [-0.0325, +0.0903] |
| C11_RANKFUSION-A | mrr | +0.0271 | [-0.0138, +0.0610] | [-0.0141, +0.0708] |
| C11_RANKFUSION-A | concordance | +0.0571 | [+0.0145, +0.0961] | [+0.0081, +0.1072] |
| C11_RANKFUSION-B2 | top1 | +0.0312 | [+0.0032, +0.0661] | [+0.0057, +0.0585] |
| C11_RANKFUSION-B2 | mrr | +0.0197 | [+0.0014, +0.0428] | [+0.0026, +0.0382] |
| C11_RANKFUSION-B2 | concordance | +0.0110 | [-0.0103, +0.0342] | [-0.0088, +0.0311] |
| C11_RANKFUSION-CAL | top1 | -0.0085 | [-0.0805, +0.0472] | [-0.0754, +0.0619] |
| C11_RANKFUSION-CAL | mrr | +0.0053 | [-0.0505, +0.0475] | [-0.0420, +0.0535] |
| C11_RANKFUSION-CAL | concordance | +0.0459 | [-0.0226, +0.0989] | [-0.0096, +0.1015] |
| B2-CAL | top1 | -0.0398 | [-0.1220, +0.0218] | [-0.1086, +0.0315] |
| B2-CAL | mrr | -0.0145 | [-0.0779, +0.0333] | [-0.0633, +0.0354] |
| B2-CAL | concordance | +0.0349 | [-0.0382, +0.0918] | [-0.0220, +0.0924] |
| A-CAL | top1 | -0.0360 | [-0.0907, +0.0124] | [-0.0904, +0.0167] |
| A-CAL | mrr | -0.0219 | [-0.0643, +0.0113] | [-0.0603, +0.0155] |
| A-CAL | concordance | -0.0112 | [-0.0751, +0.0369] | [-0.0598, +0.0350] |

Primary interpretation:

- Nested fusion − A concordance: **+0.0571** (component CI **[+0.0145, +0.0961]**).
- Nested fusion − B2 concordance: **+0.0110** (component CI **[-0.0103, +0.0342]**).
- Nested fusion − CAL concordance: **+0.0459** (component CI **[-0.0226, +0.0989]**).
- C11 − CAL concordance: **+0.0459** (component CI **[-0.0226, +0.0989]**).

## Fold stability

| Fold | Selected | Events | Components | Risk sets | A | B2 | CAL | Nested | C11 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | C11_RANKFUSION | 56 | 24 | 86 | 0.5100 | 0.5764 | 0.4822 | 0.5766 | 0.5766 |
| 1 | C11_RANKFUSION | 51 | 35 | 64 | 0.5900 | 0.5970 | 0.5947 | 0.5945 | 0.5945 |
| 2 | C11_RANKFUSION | 51 | 34 | 65 | 0.5532 | 0.6181 | 0.5312 | 0.6173 | 0.6173 |
| 3 | C11_RANKFUSION | 52 | 34 | 71 | 0.5641 | 0.6342 | 0.6368 | 0.6988 | 0.6988 |
| 4 | C11_RANKFUSION | 51 | 33 | 66 | 0.5531 | 0.5662 | 0.5877 | 0.5582 | 0.5582 |

- Nested fusion exceeds A/B2/CAL in **5/5**, **2/5**, and **3/5** folds, respectively.
- C11 exceeds A/B2/CAL in **5/5**, **2/5**, and **3/5** folds, respectively.

## ≤30-day concordance

Equal-risk-set averaging is retained; component-clustered paired intervals are primary.

| Model | Risk sets | Case-control comparisons | Concordance |
|---|---:|---:|---:|
| NESTED | 264 | 597 | 0.6018 |
| C11_RANKFUSION | 264 | 597 | 0.6018 |
| A | 264 | 597 | 0.5402 |
| B2 | 264 | 597 | 0.5782 |
| CAL | 264 | 597 | 0.5725 |

| Comparison | Difference | 95% overlap-component CI |
|---|---:|---:|
| NESTED-A | +0.0617 | [+0.0061, +0.1082] |
| NESTED-B2 | +0.0236 | [-0.0127, +0.0616] |
| NESTED-CAL | +0.0294 | [-0.0415, +0.0889] |
| C11_RANKFUSION-A | +0.0617 | [+0.0056, +0.1076] |
| C11_RANKFUSION-B2 | +0.0236 | [-0.0116, +0.0610] |
| C11_RANKFUSION-CAL | +0.0294 | [-0.0407, +0.0897] |
| B2-CAL | +0.0058 | [-0.0667, +0.0672] |
| A-CAL | -0.0323 | [-0.0933, +0.0250] |

## Repair verdict

The global-C11 post-selection claim is **partially repaired, not made confirmatory**. Architecture selection is now isolated at the fusion layer, while fully nested base scores remain unavailable. Whether an incremental multimodal association survives nested selection is determined by the component-clustered nested-fusion comparisons above. CAL is now included as the stronger simple baseline; conclusions must use the reported paired intervals rather than point estimates alone.
