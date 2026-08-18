# Step 21 revised temporal-panel gate

## Decision

The user-provided provenance clarification is accepted: `is_fire=0` means no fire was recorded at the row's associated location/date. Under that definition, the existing label-blind 10 km cells support a bounded matched temporal panel. This report completes only the contradiction, coverage, matching, and geography-only gate; temporal T/E/fusion models remain unrun.

## Contradictions

- Full source coordinate/date contradictions across labels: **0**.
- Existing 2020+ embedding cohort contradictions: **0**.
- Same-label repeated coordinate/date units in the full source: 1.

## Panel structure

- Cells containing both recorded fire and no-fire dates: **247**.
- Valid event-cell temporal sets across all allowed tiers: **349**.
- Valid case-control links: **1274**.
- Controls per fire set: mean 3.65, median 3, range 1–9.
- Same-year leakage-safe modeling sets: **347**; adjacent-year links excluded: 8.
- Modeling panel: 1613 rows (347 fire cases, 1266 no-fire controls).
- Split rows: {'test': 92, 'train': 1042, 'validation': 479}; split risk sets: {'test': 23, 'train': 224, 'validation': 100}.

Each risk set assigns weight 1 to its case and total weight 1 across its controls. The geography model uses only the fixed cell centroid, so it cannot exploit within-cell point offsets.

## Geography-only shortcut gate

Historical coordinate-only TEST ROC-AUC: **0.895315**.

New 2022 cell-centroid GEO ROC-AUC:

- balanced risk-set weighted: **0.500000**
- unweighted diagnostic: **0.489918**

Balanced-risk-set PR-AUC/log loss/Brier: **0.500000 / 0.693209 / 0.250031**.

The geography-only shortcut therefore drops substantially. This result is a design diagnostic, not evidence that temporal features work. The 2022 evaluation contains only 23 fire/control sets, so uncertainty will be material.

## Next gate

Temporal tabular, Prithvi, susceptibility-plus-temporal, permutation, event-ranking, and risk-band models were not run. They may proceed only as a separate frozen phase after review of this reconstructed-panel gate.

## Immutability

The original Step 21 artifacts/report/config, source parquet, embeddings, EO contracts, and prior model artifacts were not modified. No EO retrieval or embedding generation occurred.
