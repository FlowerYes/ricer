# Fine-Scale Geography Audit

## Scope and disposition

This is an append-only repair analysis of the frozen R1 cohort. It used only the immutable source coordinates, the saved Step 9 pooled embeddings, saved Step 26 per-frame embeddings, the Step 24 cohort/folds, and the frozen Step 29 OOF predictions. It did **not** contact Planetary Computer, NASA, CMR, or Earthdata; retrieve rasters; regenerate embeddings; create events; change folds; retrain a wildfire model; or alter an EO contract.

**Verdict: FINE-GEOGRAPHY CONTROL PARTIAL.** The 10-km cell match controls coarse geography but does not hold the forecast point fixed. Every R1 case-control comparison uses different exact coordinates and the median separation is 5.3835 km. A weak descriptive representation-distance association appears across only 330 cross-component within-cell pairs in six cells; no valid component-preserving null is available for those shared-row edges. Exact residual-coordinate decoding fails, while a post-hoc subset capped at 5 km retains EO ranking signal. Fine geography therefore remains an unresolved pathway, but the existing evidence does not establish that it dominates EO performance or that the EO signal is purely geographic.

## Cohort identity and row alignment

- R1 contains 2,008 panel instances, 1,852 unique source rows, 352 risk sets, 261 connected events, and 160 row-overlap components.
- An explicit key comparison on `panel_row_id`, `risk_set_id`, `source_row_id`, `target`, and `fold` found the Step 24 cohort and Step 29 C11 OOF rows identical after key sorting. No positional join was used.
- All 1,852 source rows joined one-to-one to pooled and per-frame representations and to exact source coordinates.
- The source SHA-256 rechecked as `266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`.

## What “same cell” actually means

All 352 risk sets have a constant `cell_latitude`/`cell_longitude`, so the explicit cell-centroid GEO baseline must tie and has concordance 0.5000. However, all 352 sets contain a different exact coordinate for every candidate:

| Quantity | Result |
|---|---:|
| Risk sets with a fixed cell centroid | 352 / 352 |
| Risk sets with all candidates at one exact point | 0 / 352 |
| Case-control pairs at an identical exact point | 0 / 1,656 |
| Unique exact coordinates among unique source rows | 1,852 / 1,852 |
| Minimum pair distance | 0.0762 km |
| Median pair distance | 5.3835 km |
| p90 / p95 pair distance | 8.8441 / 9.5692 km |
| Maximum pair distance | 12.9582 km |

Only 50/1,656 pairs (3.02%) are within 1 km, 177 (10.69%) within 2 km, 371 (22.40%) within 3 km, and 754 (45.53%) within 5 km. At the stricter whole-risk-set level, only 1, 5, 10, and 53 sets have every control within 0.5, 1, 2, and 5 km of the case, respectively. Thus this is option **B: different points within the same nominal 10-km cell**, not an exact-location case-crossover.

## Label-blind representation/geography diagnostics

`B2` is a learned head over the same pooled 192-D input denoted `B0_POOLED`; it is not a separate representation. The label-blind tests therefore evaluate the frozen pooled input and the concatenated four 192-D per-frame vectors (`RICHER_FRAME_CONCAT`). No fire labels or OOF scores enter these tests.

### Similarity versus physical distance: cross-component descriptive analysis

The original all-pair diagnostic is dependence-confounded: **7,765/8,095 pairs (95.92%) belong to the same row-overlap component**. Those components were expressly created because rows/events overlap and are not independent. The repaired primary diagnostic excludes every such pair. Only 330 cross-component pairs across six cells remain.

| Representation | Cross-component pairs / cells | Spearman cosine vs distance | Inference | Mean cosine ≤1 km | Mean cosine >10 km |
|---|---:|---:|---|---:|---:|
| B0 pooled | 330 / 6 | -0.0797 | Descriptive only | 0.9732 | 0.9618 |
| Richer frame concatenation | 330 / 6 | -0.0624 | Descriptive only | 0.9620 | 0.9580 |

No permutation p-value is reported. A candidate row-wise within-cell permutation was rejected because it moves representation identities across overlap-component sides: on average 174.86/330 retained coordinate edges then connect representation identities from the same component. It therefore fails to preserve the dependence restriction that motivated the 330-edge subset. The edges also share row endpoints. Without a valid component-preserving randomization over only six contributing cells, both correlations are descriptive only.

For transparency only, the dependence-confounded all-pair Spearman values are -0.2357 for B0 and -0.2109 for richer frames. All permutation p-values for the representation-distance analysis are withdrawn. Treating 8,095 pairs as independent or treating the 330 shared-row edges as having a valid component-preserving null would materially overstate the evidence. The cross-component descriptive effect is weak and geographically narrow.

### Fine-location retrieval and coordinate decoding

Only 90 queries have a same-cell reference outside their row-overlap component, so the cleanest nearest-neighbor diagnostic is small. Even under that restriction, the representation-nearest row is within 3 km for 34.44% (pooled) and 37.78% (richer) of queries versus a 19.93% random-candidate expectation. Within 5 km the corresponding rates are 58.89% and 58.89% versus 42.21%. Fixed global 3-km-bin recovery is weaker: 8.89% and 7.78% versus expectations of 6.47%; fixed 1-km-bin recovery is essentially null.

A one-shot, strongly constrained label-blind five-fold ridge diagnostic attempted to predict the within-cell coordinate residual. It did not improve on the cell centroid:

| Predictor | Median error (km) | p90 error (km) | Residual R² |
|---|---:|---:|---:|
| Cell centroid | 3.8676 | 6.9524 | 0.0000 |
| B0 pooled residual decoder | 3.8719 | 6.9404 | -0.0115 |
| Richer-frame residual decoder | 3.8791 | 6.9555 | -0.0118 |

The correct interpretation is therefore limited: the six-cell cross-component sample shows a weak descriptive *local distance/similarity gradient*, but these diagnostics do not show accurate recovery of exact sub-cell coordinates or generality across R1 cells.

## Frozen OOF performance by case-control distance

The following is descriptive, post-hoc stratification of frozen predictions. Pair-weighted concordance gives every case-control pair equal weight; the equal-set column first averages eligible pairs within a set, then averages sets.

| Distance | Pairs | Sets | B0 pair / set | B2 pair / set | C11 pair / set | A pair / set | CAL pair / set |
|---|---:|---:|---:|---:|---:|---:|---:|
| ≤1 km | 50 | 45 | .5400 / .5389 | .5600 / .5444 | .6000 / .5889 | .5600 / .5556 | .6200 / .6111 |
| 1–3 km | 321 | 203 | .5374 / .5176 | .5670 / .5615 | .5514 / .5443 | .5296 / .5468 | .6075 / .5985 |
| 3–5 km | 383 | 221 | .5431 / .5216 | .5927 / .6154 | .6084 / .6251 | .5352 / .5630 | .5535 / .5135 |
| 5–7 km | 446 | 249 | .5202 / .5096 | .5942 / .5758 | .6099 / .5973 | .5314 / .5411 | .5785 / .5590 |
| 7–10 km | 406 | 213 | .5246 / .5188 | .6059 / .6189 | .6158 / .6238 | .5751 / .5721 | .5690 / .5932 |
| >10 km | 50 | 44 | .5700 / .5227 | .6400 / .5909 | .6600 / .6136 | .6300 / .6345 | .5800 / .5606 |

B2 pair-weighted concordance rises from 0.5600 at ≤1 km to 0.6400 at >10 km, while its equal-set pattern is non-monotone. This is consistent with a geography contribution but is not causal proof: distance is associated with cell/event composition and the bins overlap in risk sets and connected events.

## Small-displacement sensitivity

This sensitivity changes neither folds nor sampling; it merely scores frozen OOF predictions on nested, post-hoc subsets where **every** control in a set lies within the stated case distance.

| Maximum displacement | Sets / events | CAL | A | B0 | B2 | C11 |
|---|---:|---:|---:|---:|---:|---:|
| ≤1 km | 5 / 5 | 1.0000 | .3000 | .7500 | .7000 | .7000 |
| ≤2 km | 10 / 10 | .9000 | .5000 | .6250 | .6000 | .7000 |
| ≤5 km | 53 / 46 | .5377 | .4830 | .5854 | .6120 | .6245 |
| ≤10 km | 308 / 239 | .5556 | .5390 | .5295 | .5947 | .6020 |

These are concordances without newly asserted confidence intervals. The ≤1-km and ≤2-km subsets are far too small for inference. The ≤5-km point estimate argues against the claim that B2's entire signal requires very large displacement, but 5 km remains substantial fine geography and the subset is post-selected.

## Mechanism and scientific interpretation

The EO chip is centered at each candidate's exact source coordinate, not the cell centroid. In addition, the frozen preprocessing passes `[latitude, longitude]` as `location_coords` to Prithvi (`configs/eo_contract_v2.yaml` and `src/prithvi/preprocessing.py`). Static land cover, terrain context, chip center, and explicit coordinate metadata can therefore differ across candidates in the same risk set. A GEO model tied on the shared cell centroid does not test or remove those pathways.

The evidence supports this bounded statement: **EO/Prithvi scores provide geography-conditioned ranking information in R1, with incomplete control of exact location.** A weak descriptive cross-component representation-distance association leaves a fine-location pathway possible, not statistically established and not shown to explain the wildfire ranking. The result does not support “Prithvi measures a purely temporal wildfire precursor.” It also does not support “all Prithvi signal is geography,” because exact-location comparisons do not exist, fixed coordinate decoding fails, and the ≤5-km sensitivity remains above chance.

## Limitations and required future evidence

1. Exact-location temporal comparisons cannot be constructed from R1: all 1,852 source rows have unique exact coordinates. Fixing this requires new sampling/data and is outside this repair loop.
2. Cross-component similarity is estimable for only 330 shared-row pairs in six cells; no valid component-preserving null was found. The clean component-excluded nearest-neighbor diagnostic has only 90 queries. Neither result establishes statistical significance or geographic breadth.
3. The 7,765 same-component representation pairs are retained only as dependence-confounded descriptives. They must not support p-values or primary geography claims.
4. Similarity-distance associations do not identify which embedding variation comes from explicit latitude/longitude, static pixels, atmospheric/sensor effects, or temporal surface change.
5. Distance strata are post-hoc, share risk sets/events, and are not randomized. They are diagnostics, not corrected primary estimates.
6. A fixed-chip-center or location-metadata-ablation representation does not exist. Creating one would require rerunning Prithvi and is prohibited here.
7. The 10-km label-blind cell formulation remains useful for controlling coarse geography, but it is not an exact-point case-crossover.

## Reproducible outputs

- `scripts/run_fine_scale_geography_audit.py`
- `artifacts/fine_scale_geography/summary.json`
- `artifacts/fine_scale_geography/risk_set_geometry.csv`
- `artifacts/fine_scale_geography/case_control_pairs.parquet`
- `artifacts/fine_scale_geography/distance_stratified_oof_metrics.csv`
- `artifacts/fine_scale_geography/small_displacement_sensitivity.csv`
- `artifacts/fine_scale_geography/representation_geography_summary.csv`
- `artifacts/fine_scale_geography/representation_similarity_by_distance.csv`
- `artifacts/fine_scale_geography/fine_coordinate_retrieval.csv`
- `artifacts/fine_scale_geography/coordinate_decoder.csv`

Historical reports, predictions, representations, models, folds, contracts, and source data were not modified.
