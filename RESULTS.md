# Wildfire-Prithvi — Canonical Results

This document consolidates the repository's completed experiment reports into one chronological scientific record. It does not retroactively alter any prior experiment. `PRIMARY_STUDY_STEP22.md` remains the frozen primary-study record; Steps 23 and later are post-hoc or exploratory extensions and do not rewrite that endpoint.

## 1. Data / EO pipeline

- The immutable source is `fire_dataset_v1.0.0.parquet`: **934,586 rows**, **241 columns**, 2013-01-31 through 2022-12-23, with 467,293 recorded-fire and 467,293 recorded-no-fire rows. SHA-256: `266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`.
- The data contract evolved from leakage-audited row splits to strict spatiotemporal evaluation and ultimately to label-blind 10-km-cell temporal risk sets grouped by connected fire event. The target-date semantics remained D-1 → D throughout the EO studies.
- The frozen EO contract uses HLS S30 with L30 fallback, exactly four acquisitions in `[D-90,D)`, at least five days apart, real local Fmask, 224×224 chips, and the six Prithvi bands in frozen order. No D or post-D imagery is permitted.
- The encoder is frozen `ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL`; the original production representation used spatial-token mean pooling to 192 dimensions. Later richer artifacts retained four per-frame vectors and masked spatial tokens without fine-tuning Prithvi.
- NASA CMR/COG access was the operational bottleneck. Exact-window equivalence on 84/84 comparisons supported migration of 2020+ raster reads to Microsoft Planetary Computer. Measured throughput was **126.21 rows/hour** for the NASA baseline, **2,052.60** for Planetary Computer with one worker, and **8,973.13** with eight workers: **71.09×** over the NASA baseline.
- The 2020+ population contained **108,881** rows; **104,068** were EO eligible and **4,813** terminally ineligible. Production used 416,272 acquisitions from 4,139 products. The permanent 192-D embedding file SHA-256 is `8660058cc22523643e3239d1a46cc8df3ece64da7c70d1a3aa81c30e0f98264e`. Full richer representations were subsequently completed for all 104,068 eligible rows; the richer representation payload was 31,816,085,232 bytes.
- Step 5's authenticated 480-row Fmask pilot found true T4 coverage broadly consistent with the planning proxy and approved EO Contract v1; Step 6's v2 migration changed the cloud QA design while preserving causal timing. Permanent multi-terabyte raster caching was avoided in favor of bounded working storage plus durable embeddings and provenance.

## 2. Early modeling / geographic shortcut

The early matched row-classification cohort had 19,117 EO-eligible rows (14,314 TRAIN / 2,944 VALIDATION / 1,859 TEST). Held-out PR-AUC / ROC-AUC was **0.888164 / 0.903101** for tabular A, **0.893739 / 0.928278** for pooled Prithvi B, and **0.748253 / 0.853246** for naive early fusion C.

A coordinate-only diagnostic reached PR-AUC **0.881665** and ROC-AUC **0.895315**; coordinates plus calendar reached **0.869102 / 0.898422**, and nearest-neighbor labels agreed 98.05% overall (99.11% within 1 km). These results showed that the original row-classification task was dominated by **where** rather than **when**. The 1,859-row TEST was consequently marked exploratory/no longer pristine for confirmatory claims.

## 3. Step 21 — temporal panel redesign

Under the clarified label provenance, no coordinate/date contradictions were found. Label-blind 10-km cells produced **247 cells containing both fire and no-fire dates**, **349 valid temporal fire/control sets**, and **1,274 case-control links** (mean 3.6504 controls per case; median 3; range 1–9). The same-year modeling panel retained 347 sets and 1,613 rows.

Static geography collapsed from coordinate-only ROC-AUC 0.895315 to weighted ROC-AUC **0.500000** (unweighted 0.489918) and within-risk-set concordance **0.500000** because every candidate date in a risk set shares the same cell centroid. This established the temporal-ranking task used thereafter.

## 4. Step 22 — frozen primary study

## FROZEN PRIMARY STUDY ENDPOINT

The split was chronological and event-disjoint: 2020 TRAIN (224 sets / 1,042 rows), 2021 VALIDATION (100 / 479), and 2022 TEST (23 / 92). A used approved dynamic calendar/tabular features, B used the frozen pooled Prithvi representation, and C was the validation-frozen blend `0.4 × p_A + 0.6 × p_B`.

| Model | TEST Top-1 | TEST MRR | TEST concordance |
|---|---:|---:|---:|
| Random | 0.295704 | 0.554233 | 0.500000 |
| GEO | 0.295704 | 0.554233 | 0.500000 |
| CAL | 0.478261 | 0.680435 | 0.601760 |
| A | 0.438820 | 0.647494 | 0.611025 |
| B | 0.409420 | 0.640580 | 0.627329 |
| **C** | **0.514493** | **0.702838** | **0.685300** |

Predeclared paired TEST bootstrap results for C−B were Top-1 **+0.105072 [0.021739, 0.210145]**, MRR **+0.062258 [0.012665, 0.122585]**, and concordance **+0.057971 [0.003623, 0.121377]**. C−A point estimates were positive but all intervals crossed zero; concordance was **+0.074275 [−0.079801, 0.224638]**. Validation permutation concordance was 0.574744 versus null 0.506297 for A (p=0.019608) and 0.614899 versus null 0.506617 for B (p=0.039216).

The frozen verdict was **MULTIMODAL TEMPORAL SIGNAL**, bounded by only 23 TEST risk sets. All later results are exploratory and do not rewrite this historical Step 22 result.

## 5. Step 23 — fresh-event replication attempt

Only **23** previously unused connected events existed, and row/event disjointness left just **13 fresh TEST sets**, 13 events, and 85 rows. TEST Top-1 / MRR / concordance was 0.1923 / 0.4438 / 0.3973 for A, 0.3333 / 0.5206 / 0.5862 for B, and 0.2692 / 0.5093 / 0.5168 for C. C−A concordance was +0.1194 with 95% CI [−0.0727, 0.3472]; C−B was −0.0694 [−0.2543, 0.0577]. The verdict was **PARTIAL REPLICATION**: underpowered and not used as the final primary estimate.

## 6. Step 24 / 24A — event-grouped exploratory evaluation

Five outer folds grouped connected events and row-overlap components, yielding OOF predictions only. R0 contained **381 risk sets / 279 connected events / 3,924 rows**. Its concordance was 0.5000 GEO, 0.6161 CAL, 0.6116 A, 0.5138 pooled Prithvi B, and 0.5756 fusion C. R1 (±60 days) contained **352 sets / 261 events / 2,008 rows** and had concordance 0.5000 GEO, 0.5627 CAL, 0.5648 A, 0.5272 pooled B, and 0.5637 C.

The audit found R0 controls temporally distant (median absolute gap 64 days; only 4.43% same-month), while R1 retained 352 sets with materially closer controls. Geography remained exactly neutralized. The sampling design appeared sound; robust calendar/tabular signal and weak pooled Prithvi performance motivated representation and EO-head work. R1 was frozen as the primary exploratory regime; R0 remained secondary.

## 7. Step 25 — EO head

The pooled learned EO head (canonical B2) reached R1 Top-1 **0.3040**, MRR **0.5313**, and concordance **0.5960**, versus B0 0.2403 / 0.4769 / 0.5272. B2−B0 concordance was **+0.0688 [0.0242, 0.1118]** and B2 exceeded B0 in 4/5 folds. A fixed fusion diagnostic reached concordance 0.6033, but C2−A was +0.0385 [−0.0085, 0.0882]. E1/E3 were unavailable because richer per-acquisition/token representations had not yet been retained. Interpretation: the pooled representation contained usable signal, but its original downstream mapping was inadequate.

## 8. Step 26 — richer Prithvi representations

The pilot used 959 R1 rows, 171 sets, and 130 events. Its concordances were B0 0.4570, fixed richer per-frame B2 0.4794, pooled learned B3 0.5264, richer learned B4 0.5497, C4 0.5893, and A 0.5677. Paired differences were B3−B0 **+0.0693 [0.0015, 0.1342]**, B4−B0 **+0.0927 [0.0207, 0.1614]**, and C4−A **+0.0216 [−0.0306, 0.0748]**. This passed the predeclared **STRONG GO** scaling gate.

Full-scale extraction preserved per-frame `[4,192]`, masked spatial tokens `[4,196,192]`, and masks `[4,196]`. An expired Planetary Computer SAS/signing failure interrupted retrieval after 6,166 rows; transport-only fresh signing repaired the 403 condition, preserved completed outputs, and the run ultimately completed all 104,068 representations. Step 27 corrected the canonical B2/B3 semantic labels without changing predictions.

## 9. Step 27 — full-scale richer Prithvi

| Model | Top-1 | MRR | Concordance |
|---|---:|---:|---:|
| A | 0.3077 | 0.5205 | 0.5515 |
| B0 | 0.2263 | 0.4725 | 0.5300 |
| B2 pooled learned head | 0.3040 | 0.5279 | 0.5976 |
| B3 fixed richer per-frame | 0.2060 | 0.4547 | 0.4932 |
| B4 richer learned head | 0.2841 | 0.5215 | 0.5770 |
| C4 | 0.2898 | 0.5279 | 0.5890 |

B2−B0 concordance was **+0.0676 [0.0208, 0.1171]**; B4−B0 was +0.0470 [−0.0017, 0.0983]; B4−B2 was −0.0206 [−0.0539, 0.0105]; and C4−A was +0.0375 [−0.0183, 0.0916]. At ≤30 days, concordance was A 0.5402, B0 0.5253, B2 0.5782, B3 0.4937, B4 0.5741, and C4 0.5841. B4 beat B0 in 4/5 folds but B2 in only 2/5; C4 beat A in 5/5 folds.

Permutation p-values for concordance were 0.0356 B0 and 0.0002 each for B2, B4, and C4. The verdict was **PARTIAL EO IMPROVEMENT**: B2 remained the strongest simple EO architecture, while neither richer B4 nor C4 established a reliable gain over B2/A.

## 10. Step 28 — architecture sweep

| EO model | EO Top-1 | EO MRR | EO concordance | Fusion | Fusion Top-1 | Fusion MRR | Fusion concordance |
|---|---:|---:|---:|---|---:|---:|---:|
| B5 residual | 0.3097 | 0.5336 | 0.5984 | C5 | 0.3125 | 0.5373 | 0.6019 |
| B6 delta | 0.2301 | 0.4897 | 0.5682 | C6 | 0.2307 | 0.4896 | 0.5620 |
| B7 temporal transformer | 0.2841 | 0.5144 | 0.5707 | C7 | 0.3153 | 0.5344 | 0.5929 |
| B8 hierarchical | 0.2812 | 0.5160 | 0.5693 | C8 | 0.3045 | 0.5296 | 0.5850 |

B5 was essentially tied with B2: B5−B2 concordance **+0.0008 [−0.0225, 0.0244]**. The strongest fusion point estimate, C5, exceeded A by **+0.0504 [−0.0018, 0.1032]**, close to but not excluding zero; ≤30-day concordance was 0.5867. B6/B7/B8 did not reliably improve EO. The sweep therefore retained B2 as the EO reference and C5 as an exploratory near-positive fusion, not a paper-level incremental claim.

## 11. Step 29 — fusion complementarity

A and B2 were weakly related (Pearson **0.1037**, Spearman **0.0356**) and chose the same top row in only 26.99% of sets (73.01% disagreement). A alone was correct in 130 sets, B2 alone in 41, both in 66, and neither in 115. B2−A concordance was strongest in A-confidence Q1 (+0.0864), approximately absent in Q4 (−0.0059), and largest under high probability disagreement (+0.1564). B2−A remained positive at both 0–30 days (+0.0477) and 31–60 days (+0.0439).

| Model | Top-1 | MRR | Concordance |
|---|---:|---:|---:|
| A | 0.3077 | 0.5205 | 0.5515 |
| B2 | 0.3040 | 0.5279 | 0.5976 |
| C5 | 0.3125 | 0.5373 | 0.6019 |
| C9 fixed blend | 0.3239 | 0.5400 | 0.6024 |
| C10 confidence gate | 0.3153 | 0.5346 | 0.6028 |
| **C11 rank fusion** | **0.3352** | **0.5477** | **0.6086** |

C9−A concordance was +0.0508 [0.0082, 0.0952], C10−A +0.0513 [−0.0013, 0.1069], and C11−A **+0.0571 [0.0091, 0.1066]**. C11−B2 was +0.0110 [−0.0088, 0.0311]. C11 exceeded A in 5/5 folds, B2 in 2/5, and C5 in 3/5. At ≤30 days, C11 concordance was **0.6018** and C11−A was **+0.0616 [0.0051, 0.1215]**. This is statistically positive exploratory evidence, not a fresh confirmatory test.

## 12. Step 30 — frozen C11 robustness

- Frozen config: `configs/c11_frozen.yaml`, SHA-256 `edc83e355ac1bdf04a82980c27e4c47b3b4a69d8169eab2b9b3a8fd25443a1ed`.
- Frozen C11 OOF SHA-256: `4fb40fad4660a3581a73e716c5bb56be1432f2f9522341f6717ced856cc3b3eb`; exact three-seed ensemble replay maximum absolute difference: `0.0`.
- R1 C11 Top-1 / MRR / concordance: **0.3352 / 0.5477 / 0.6086**.
- Connected-event 10,000-bootstrap C11−A concordance: **+0.0571 [+0.0072, +0.1072]**, P(diff>0)=0.9874.
- C11−B2 concordance: **+0.0110 [-0.0086, +0.0304]**, P(diff>0)=0.8694.
- C11 exceeded A in 5/5 held folds and 5/5 leave-one-fold-out aggregates; it exceeded B2 in 2/5 held folds.
- Frozen-seed concordance was 0.6042 ± 0.0098; every seed exceeded A.

| Temporal gap (days) | A | B2 | C11 | C11−A (95% CI) |
|---|---:|---:|---:|---:|
| 0-15 | 0.5366 | 0.5000 | 0.5366 | +0.0000 [-0.1707, +0.1707] |
| 16-30 | 0.5443 | 0.5824 | 0.6053 | +0.0611 [+0.0052, +0.1180] |
| 31-45 | 0.5315 | 0.5871 | 0.5881 | +0.0566 [-0.0063, +0.1229] |
| 46-60 | 0.5639 | 0.6031 | 0.6148 | +0.0510 [-0.0161, +0.1155] |

| Year | Risk sets | Events | A | B2 | C11 |
|---:|---:|---:|---:|---:|---:|
| 2020 | 226 | 176 | 0.5803 | 0.6055 | 0.6217 |
| 2021 | 102 | 68 | 0.5090 | 0.5474 | 0.5561 |
| 2022 | 24 | 17 | 0.4610 | 0.7368 | 0.7076 |

Leave-one-year-out concordance was C11/A/B2 = 0.6141/0.5803/0.6055 for held 2020, 0.5345/0.5090/0.5474 for held 2021, and 0.7590/0.4610/0.7368 for held 2022 (only 24 sets).

The R1 C11 permutation null was **0.5002 ± 0.0204**, versus observed 0.6086, one-sided p=0.00020. GEO remained exactly 0.5000. The predeclared classification is **ROBUST EXPLORATORY GAIN**. This is robustness of an exploratory result, not independent external confirmation.

# Current Best Models

- **Best tabular:** A under R1 event-grouped OOF, Top-1 0.3077, MRR 0.5205, concordance 0.5515. CAL has the higher R1 concordance point estimate (0.5627) but A is the named approved dynamic-tabular benchmark used in all paired fusion claims.
- **Best EO:** B2 pooled Prithvi + learned EO head under R1, Top-1 0.3040, MRR 0.5279, concordance 0.5976. B5's 0.5984 is statistically tied and more complex.
- **Best exploratory multimodal:** C11 rank fusion under R1, Top-1 0.3352, MRR 0.5477, concordance 0.6086; C11−A concordance is positive under the Step 29 and Step 30 connected-event bootstraps.

# Defensible Scientific Conclusions

## Supported primary-study claims

- The Step 22 same-location temporal formulation neutralized static geography and detected temporal ranking signal in dynamic tabular and frozen EO representations.
- On the frozen 23-set 2022 TEST, validation-frozen multimodal C improved over pooled Prithvi B on all three primary ranking metrics, with all C−B intervals above zero.
- These are bounded primary-study claims; the small TEST cohort is an explicit limitation.

## Supported exploratory claims

- Event-grouped R1/R0 analyses confirm that geography stays at chance while calendar/tabular temporal signal persists.
- A learned low-capacity head materially improves the original pooled Prithvi baseline; increasingly complex token/temporal EO architectures do not reliably beat the simple learned pooled head.
- C11 provides a fold-stable, seed-stable exploratory concordance gain over A under the existing R1 cohort, including a positive ≤30-day estimate and a clean permutation null.

## Not yet supported

- A paper-level claim that C11 adds incremental EO information beyond tabular A on a genuinely independent external/fresh cohort.
- Generalization outside Morocco, beyond 2020–2022, or to operationally sampled prospective risk sets.
- Superiority of richer spatial-token architectures over the simpler B2 EO head.
- Causal attribution of model signal to short-term biophysical wildfire precursors rather than all remaining temporal/data-collection structure.

# Negative / Null Findings

- Naive early fusion in the row-classification task sharply underperformed A/B.
- The fresh Step 23 replication was limited to 13 sets and did not reproduce the Step 22 C−B advantage.
- Step 24's original pooled Prithvi model was weak under event-grouped OOF.
- Step 26's fixed richer per-frame representation and Step 27's B3 did not improve the pooled learned head; B4 did not beat B2.
- Step 28 B6/B7/B8 and their fusions did not establish gains; B5 tied rather than surpassed B2.
- C10 did not establish a C10−A interval above zero; C11 did not establish a concordance gain over B2.
- The tightest 0–15-day Step 30 bucket was small (41 sets / 45 comparisons) and C11−A was exactly 0.0000 with a wide interval.
- Geography repeatedly remained at concordance 0.5000 in matched risk sets, as intended; permutation nulls centered near chance.

# Limitations

- The primary exploratory R1 evidence contains only 261 connected events and 352 risk sets; event dependence and reused controls require grouped uncertainty.
- Data are Morocco-only. Archive/sensor era, year, season, and observed-control construction can still limit transportability.
- Step 22 TEST was small; Step 23 independent replication was severely underpowered.
- Architecture development from Steps 23–30 was post-hoc. C11 has not been tested on a genuinely untouched external or prospective holdout.
- Year support is imbalanced (226/102/24 R1 sets for 2020/2021/2022); 2022 and 0–15-day estimates are especially uncertain.
- Recorded no-fire rows follow the dataset definition but are not a universal absence-of-fire guarantee outside that observation process.
- Frozen Prithvi was not fine-tuned; results concern the specified HLS/T4 representation and downstream heads, not all possible EO encoders.

# Artifact / Report Index

| Stage | Canonical report/config/artifact |
|---|---|
| Steps 1–5 data and EO design | `reports/step1_data_audit.md`; `reports/step2_data_contract_and_splits.md`; `reports/step3_prithvi_smoke_test.md`; `reports/step4_eo_contract.md`; `reports/step5_authenticated_fmask_pilot.md` |
| Step 6 production migration | `reports/step6_planetary_computer_benchmark.md`; `configs/eo_contract_v2.yaml`; `artifacts/step9/v2_full_embeddings.parquet` |
| Early shortcut audit | `reports/bounded_leakage_bias_overfitting_audit.md` |
| Step 21 | `reports/step21_temporal_panel_revised_gate.md`; `artifacts/step21_revised/` |
| Step 22 frozen primary | `PRIMARY_STUDY_STEP22.md`; `reports/step22_temporal_panel_models.md`; `artifacts/step22/` |
| Step 23 | `reports/step23_expanded_temporal_replication.md`; `artifacts/step23/` |
| Step 24/24A | `reports/step24_event_grouped_exploratory.md`; `reports/step24a_temporal_sampling_audit.md`; `artifacts/step24/`; `artifacts/step24a/` |
| Step 25 | `reports/step25_prithvi_architecture_experiments.md`; `artifacts/step25/` |
| Step 26 | `reports/step26_richer_prithvi_pilot.md`; `reports/step26_richer_prithvi_fullscale.md`; `artifacts/step26/` |
| Step 27 | `reports/step27_fullscale_prithvi_evaluation.md`; `artifacts/step27/` |
| Step 28 | `reports/step28_b5_residual_results.md`; `reports/step28_b6_delta_results.md`; `reports/step28_b7_ttransformer_results.md`; `reports/step28_b8_hierarchical_results.md`; `artifacts/step28/` |
| Step 29 | `reports/step29_complementarity_audit.md`; `reports/step29_c9_fixed_results.md`; `reports/step29_c10_gate_results.md`; `reports/step29_c11_rankfusion_results.md`; `artifacts/step29/` |
| Step 30 | `configs/c11_frozen.yaml`; `reports/step30_c11_robustness.md`; `artifacts/step30/` |

The exact SHA-256 values of all 28 Markdown sources incorporated here are stored in `artifacts/step30/results_source_reports.json`; 27 of those sources predate the new Step 30 report.

# Errata / Clarifications After Research Gauntlet

This append-only section corrects documentation without rewriting the historical
record above. Full provenance is in `reports/DOCUMENTATION_ERRATA.md`.

1. The Fmask description in the opening EO summary applies to the bounded
   `eo_contract_v1` pilot. Production `eo_contract_v2` did **not** retrieve or
   apply Fmask; it used granule-level cloud metadata and six-band spectral
   validity/nodata masking while preserving the pre-event timing rule.
2. The verified SHA-256 of
   `artifacts/step9/v2_full_embeddings.parquet` is
   `86600556533aa183e14431a410d84ced544d4260510cf0d380cbf7f78a152402`,
   not the value printed in the opening summary.
3. The verified Prithvi checkpoint SHA-256 is
   `d47326db9bad502b611f73e3e3f3a0e68b7b82640d67c22c795417f7209f8d70`.
   The differing value in `PRIMARY_STUDY_STEP22.md` is a historical typo; model
   identity, revision, and predictions are unchanged.
4. The Step 28 and Step 29 master launch manifests retain stale `LAUNCHED`
   statuses. The jobs completed and their result artifacts/reports are present;
   the launch manifests were preserved rather than rewritten.

## Step 22 overlap-component inference repair

The historical Step 22 point estimates remain unchanged. The append-only
reanalysis mapped all 23 TEST risk sets unambiguously to 16 connected events.
Four reused controls join two event IDs, yielding 15 conservative event-plus-
shared-row overlap components. A deterministic 20,000-replicate component
bootstrap gives, for C−B:

| Metric | Point difference | Historical risk-set 95% CI | Overlap-component 95% CI | Repaired status |
|---|---:|---:|---:|---|
| Top-1 | +0.1051 | [0.0217, 0.2101] | [0.0000, 0.2375] | touches zero |
| MRR | +0.0623 | [0.0127, 0.1226] | [0.0059, 0.1369] | survives narrowly |
| Concordance | +0.0580 | [0.0036, 0.1214] | [−0.0052, 0.1412] | inconclusive |

All B−A and C−A component intervals cross zero. The historical statement that
all three C−B intervals exclude zero is therefore not dependence-robust. The
repair respects both connected events and shared-row overlap, but remains based
on only 15 components and an already-opened TEST. Source:
`reports/step22_event_clustered_reanalysis.md`.

## Fine-scale geography repair

R1 matches candidates within a nominal 10-km cell, not at an identical point.
None of 352 sets and none of 1,656 case-control pairs shares an exact coordinate;
median case-control distance is 5.3835 km. An initial all-pair similarity signal
was dominated by pairs in the same row-overlap component. Among the 330 clean
cross-component pairs in six cells, pooled/richer similarity-versus-distance
Spearman was −0.0797/−0.0624; these are descriptive only because no valid
dependence-preserving permutation was available for just six contributing cells.
Exact residual-coordinate decoding did not beat the centroid, and a post-hoc
≤5-km subset retained B2 concordance 0.6120 across only 53 sets/46 events.
Verdict: **FINE-GEOGRAPHY CONTROL PARTIAL**. Fine geography remains uncontrolled
and confounding is plausible but not demonstrated; EO rankings still cannot be
identified as purely temporal or biophysical. Source:
`reports/fine_scale_geography_audit.md`.

## Nested fusion selection and CAL repair

Fusion-layer selection among the predeclared C9/C10/C11 family was nested inside
the five existing overlap-safe outer folds. C11 was selected in 5/5 folds, so the
nested pooled point predictions equal C11. Primary paired intervals resample the
160 row-overlap components:

| Contrast | Concordance difference | 95% overlap-component CI | Status |
|---|---:|---:|---|
| Nested fusion − A | +0.0571 | [0.0145, 0.0961] | positive exploratory association |
| Nested fusion − B2 | +0.0110 | [−0.0103, 0.0342] | inconclusive |
| Nested fusion − CAL | +0.0459 | [−0.0226, 0.0989] | inconclusive |
| C11 − CAL | +0.0459 | [−0.0226, 0.0989] | inconclusive |

At ≤30 days, nested fusion − A is +0.0617 [0.0061, 0.1082], while nested fusion
− CAL is +0.0294 [−0.0415, 0.0889]. This is a partial internal repair, not full
confirmation: saved A/B2 inputs are globally OOF, so upstream base learners were
not regenerated under an outer-nested scheme. Source:
`reports/step29_nested_selection_reanalysis.md`.

# Claim Status After Research Gauntlet

| Claim | Status | Safe wording | Reason | Required future evidence |
|---|---|---|---|---|
| Original row task was geographically confounded | **STRONGLY SUPPORTED** | Coordinate-only performance nearly matched the early models, demonstrating a strong geographic shortcut. | Coordinate-only ROC-AUC 0.895315 and 98.05% nearest-neighbor label agreement | Independent replication is useful but not required for this diagnostic |
| Same-cell design neutralizes coarse geography | **SUPPORTED WITH CAVEAT** | The shared cell-centroid GEO baseline is exactly chance within risk sets. | GEO concordance 0.5000, but exact coordinates vary within every R1 set | Exact-point or fixed-center temporal comparisons |
| Step 22 fusion improves over Prithvi | **SUPPORTED WITH CAVEAT** | C has positive held-out point differences over B; only MRR retains an overlap-component CI above zero. | 23 sets/16 events/15 overlap components; repaired Top-1 touches zero and concordance crosses zero | Larger independent component-clustered TEST |
| Prithvi contains temporal wildfire information | **EXPLORATORY ONLY** | Prithvi-derived features rank dates in geography-conditioned R1 comparisons. | Fine-scale geography differs between candidates and remains uncontrolled; clean cross-component similarity evidence is inconclusive | Fixed-location/fixed-chip-center EO evaluation without new shortcut pathways |
| EO head improves pooled Prithvi decoding | **SUPPORTED WITH CAVEAT** | A compact pooled EO head improves B0 on post-hoc R1. | B2−B0 event-bootstrap result is positive, but architecture/regime selection and overlap dependence remain | Predeclared independent cohort with component-clustered inference |
| C11 improves over A | **EXPLORATORY ONLY** | Fusion-layer-nested C11 shows an R1 concordance association over A. | +0.0571 [0.0145, 0.0961], but base predictions are not fully outer-nested and C11 is R1-conditional | Fully nested base models and untouched confirmatory data |
| C11 improves over CAL | **NOT SUPPORTED** | C11's point estimate exceeds CAL, but the paired interval is inconclusive. | +0.0459 [−0.0226, 0.0989] | Predeclared independent paired evaluation |
| C11 improves over B2 | **NOT SUPPORTED** | No concordance gain over B2 is established. | +0.0110 [−0.0103, 0.0342] | Predeclared independent paired evaluation |
| Multimodal fusion beats tabular prediction broadly | **NOT SUPPORTED** | The selected fusion beats A in this exploratory analysis but not the stronger CAL baseline with statistical support. | Nested−CAL interval crosses zero | Fully nested, predeclared, independent comparison against both A and CAL |
| EO helps at the closest temporal distances | **EXPLORATORY ONLY** | The reported benefit is concentrated at 16–30 days; 0–15 days is inconclusive. | C11−A is exactly zero in the 0–15-day bucket | Larger predeclared short-horizon cohort |
| Results generalize across years | **NOT SUPPORTED** | Year-specific estimates are descriptive only. | Fusion-layer-only LOYO and only 24 sets/17 events in 2022 | End-to-end year-heldout base and fusion evaluation |
| Results generalize beyond Morocco | **NOT SUPPORTED** | No external-geography claim is made. | No independent geographic cohort | Untouched external validation |
| Production v2 used real local Fmask | **NOT SUPPORTED** | Fmask applies to the v1 pilot; production v2 used metadata cloud and spectral validity. | Frozen v2 config and production report | None; documentation corrected here |
| Richer spatial/temporal representations beat B2 | **NOT SUPPORTED** | B3–B8 did not reliably improve over canonical B2. | Paired intervals cross zero or favor B2 | A distinct predeclared hypothesis, not further adaptive sweeping |
| Absolute wildfire risk is calibrated | **NOT SUPPORTED** | Results concern conditional ranking against dataset-defined recorded-no-fire controls. | Control ascertainment does not identify population prevalence | Population sampling and prospective calibration study |

The authoritative significance classifications are maintained in
`reports/STATISTICAL_INFERENCE_LEDGER.md`; poster-safe language is maintained in
`reports/POSTER_SAFE_RESULTS.md`.
