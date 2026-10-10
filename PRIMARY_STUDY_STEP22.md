# Primary Study Freeze Through Step 22

**Canonical scientific endpoint:** end of Step 22  
**Status:** frozen primary study  
**Scope:** Steps 1–22 only  

This document is the canonical record of the wildfire–Prithvi primary study as it stood when Step 22 finished. It supersedes no underlying report or artifact; instead, it binds the final scientific interpretation to the exact data, EO contract, temporal-panel construction, frozen models, and one-time 2022 evaluation that existed at that point. Results or hypotheses produced after Step 22 are outside this primary-study record and must not be used to revise its conclusions.

## 1. Scientific objective and progression

The project began as a row-level wildfire classification study asking whether leakage-safe tabular information and frozen Prithvi EO representations could predict `is_fire`. The source data contained strong spatial structure, and the early matched-cohort models achieved high held-out scores. Diagnostic shortcut models then showed that latitude and longitude alone nearly reproduced those scores. The primary question therefore changed from “can fire and no-fire rows be separated?” to the scientifically narrower and harder question:

> At a fixed local geographic forecasting unit, can calendar timing and pre-event Prithvi EO information rank a recorded fire date above recorded no-fire dates?

Steps 21–22 reconstructed the task as a label-blind spatial-cell × time panel and evaluated conditional within-cell temporal ranking. This removed static geography from the comparison by construction. Step 22 is the endpoint of the primary study.

## 2. Source data and target semantics

- Source: `fire_dataset_v1.0.0.parquet`
- Rows: **934,586**
- Columns: **241**
- Date range: **2013-01-31 through 2022-12-23**
- Class counts: **467,293 recorded fire** and **467,293 recorded no-fire** rows
- Target: `is_fire`
  - `is_fire = 1`: a fire was recorded at the row's associated location/date.
  - `is_fire = 0`: no fire was recorded at the row's associated location/date, according to the dataset definition.
- Source SHA-256: `266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`

These controls support the conditional same-area temporal comparison used in Step 22. They do not establish population fire prevalence, and the study does not make a population-calibration claim.

## 3. EO contract and frozen Prithvi representation

The production EO cohort used the unchanged `eo_contract_v2` design for 2020+ observations:

- Provider: Microsoft Planetary Computer HLS v2 collections
- Sensor policy: HLS S30 preferred, HLS L30 fallback; mixed sequences permitted
- Temporal window: **`[D-90, D)`**
- Frames: exactly **T4**, four distinct pre-event acquisitions
- Separation: at least **5 days** between selected acquisitions
- Causality: no acquisition on target day `D`; no post-`D` imagery
- Chip: **224 × 224** pixels in the native 30 m HLS tile CRS, without reprojection or resampling
- Canonical six-band order: **Blue, Green, Red, Narrow NIR, SWIR1, SWIR2**
  - S30 assets: B02, B03, B04, B8A, B11, B12
  - L30 assets: B02, B03, B04, B05, B06, B07
- Scene eligibility: finite granule cloud metadata at or below 10% and all six spectral assets present
- Pixel validity in production v2: all six spectral values finite and non-nodata; invalid normalized pixels set to zero
- Production v2 did **not** retrieve or apply Fmask. The earlier authenticated Fmask work remained a high-rigor reference, but population production used the frozen v2 metadata-cloud and spectral-validity rules.
- Normalization mean: `[1087, 1342, 1433, 2734, 1958, 1363]`
- Normalization standard deviation: `[2248, 2179, 2178, 1850, 1242, 1049]`

The frozen encoder was:

- Model: `ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL`
- Revision: `335eadc2c45ad5abe7bd307223e1c48c5b60c41b`
- Checkpoint: `Prithvi_EO_V2_tiny_TL.pt`
- Checkpoint SHA-256: `d47326db57bbbd8033284070719b0b61f8adf083ac0f7f22dc3f52db77af8d70`
- Input tensor: `[B, C, T, H, W] = [1, 6, 4, 224, 224]`
- Temporal metadata: acquisition year and day-of-year for each frame
- Geographic metadata: row latitude and longitude
- Inference: evaluation mode with gradients disabled
- Pooling: mean of valid final-layer spatiotemporal patch tokens, excluding CLS
- Output: one finite **192-dimensional float32** embedding per eligible row

Frames were normalized individually, kept in chronological order, and concatenated along the temporal axis. Patch validity used a minimum 50% valid-pixel fraction. Labels were not inputs to EO retrieval, preprocessing, temporal selection, or the encoder.

## 4. Compute, data access, and production provenance

Planetary Computer was adopted after an exact bounded comparison passed for **84/84 raster windows across 12 known HLS products**. The measured raster-access benchmark was:

| Backend/configuration | Rows/hour |
|---|---:|
| NASA rasterio, 1 worker | 126.21 |
| Planetary Computer, 1 worker | 2,052.60 |
| Planetary Computer, 8 workers | 8,973.13 |

The 8-worker Planetary Computer result was **71.09×** the NASA baseline in that bounded benchmark, with no benchmark errors or throttling.

The frozen 2020+ population contained **108,881** rows. EO selection found **104,068 eligible** rows and **4,813 terminally ineligible** rows, with **416,272 selected acquisitions** drawn from **4,139 unique products**. Production used the existing row–product associations rather than rebuilding CMR discovery.

The resumable production runner used:

- SQLite WAL checkpoint state
- idempotent row claims and restart-safe skipping of completed work
- terminal versus retryable row states
- bounded raster caching rather than permanent population raster retention
- atomic embedding and provenance commits
- eight bounded I/O workers

The completed run recorded **104,068 embeddings**, **2,038,824 requests**, **624,223,902,616 transferred bytes**, and **zero errors, throttles, and retries** in its final progress record. Its realized aggregate throughput was **4,694.68 rows/hour**. The complete embedding artifact contained 104,068 rows, occupied 88,313,031 bytes, and had SHA-256 `86600556533aa183e14431a410d84ced544d4260510cf0d380cbf7f78a152402`.

## 5. Original row-level models and the geographic shortcut discovery

The early matched row-level benchmark used **19,117** EO-eligible rows: 14,314 TRAIN, 2,944 VALIDATION, and 1,859 TEST. Its held-out results were:

| Model | Representation | TEST PR-AUC | TEST ROC-AUC |
|---|---|---:|---:|
| A | Approved tabular features | 0.888164 | 0.903101 |
| B | Frozen 192-D Prithvi embedding | 0.893739 | 0.928278 |
| C | Naive early fusion | 0.748253 | 0.853246 |

These high row-level scores were not accepted as evidence of temporal hazard prediction. A latitude/longitude-only diagnostic reached TEST PR-AUC **0.881665** and ROC-AUC **0.895315**. Calendar-only performance was much lower (PR-AUC **0.655446**, ROC-AUC **0.671914**), while coordinates plus calendar reached PR-AUC **0.869102** and ROC-AUC **0.898422**. Additional diagnostics found station/spatial-group association with the label (Cramér's V **0.789425**), a latitude standardized mean difference of **1.516089**, and **98.05%** nearest-neighbor label agreement overall (**99.11%** within 1 km).

The resulting primary interpretation was that the original row-level task predominantly measured **where** fires were recorded, not **when** a fire occurred at a fixed place. This discovery motivated the Step 21 temporal-panel reconstruction.

## 6. Step 21 label-blind temporal-panel reconstruction

Step 21 used a fixed-origin, label-blind 10 km spatial grid based on an equirectangular approximation anchored at 32° N. It did not require exact coordinate repetition. Its source audit found:

- **0** cross-label coordinate/date contradictions in the full source
- **0** cross-label coordinate/date contradictions in the existing embedded 2020+ cohort
- **247** spatial cells containing both recorded fire and recorded no-fire dates
- **349** valid temporal event-cell sets across all audited matching tiers
- **1,274** fire-to-control links across all audited tiers
- Mean controls per fire event: **3.6504**
- Median controls per fire event: **3**
- Range: **1–9**

Fire-event components were constructed using a ≤10 km and ≤14 day spatiotemporal connection rule. Candidate controls were recorded no-fire observations in the same spatial cell, with observations within ±14 days of known fires excluded. For modeling, the same-year requirement yielded **347 risk sets** and **1,266 control links**; eight adjacent-year links were excluded.

Each modeled risk set therefore contained:

- one recorded fire row (the case date), and
- one or more same-cell, same-year recorded no-fire rows (control dates).

The full reconstructed modeling panel contained **1,613 rows: 347 cases and 1,266 controls**. Each case received total weight 1, and the controls within its risk set shared total weight 1. All rows from a risk set remained in one temporal split.

The geography-only diagnostic collapsed under this formulation: the earlier coordinate-only ROC-AUC of **0.895315** became weighted ROC-AUC **0.500000** (unweighted ROC-AUC **0.489918**) and Step 22 within-risk-set concordance **0.500000**. Because all candidates in a risk set share the same spatial-cell centroid, static geography cannot rank their dates.

## 7. Frozen Step 22 models

All Step 22 selection was completed on 2020 TRAIN and 2021 VALIDATION before the 2022 TEST set was opened once.

### Baselines

- **Random:** chance ranking within each risk set.
- **GEO:** the frozen Step 21 cell-centroid latitude/longitude model. Its inputs are constant within a risk set, making it an exact static-geography negative control for conditional ranking.
- **CAL:** logistic regression using only day of week, day of year, holiday indicator, weekend indicator, month, season, and year. Its frozen regularization was `C = 0.01`.

### Primary models

- **A — calendar/tabular temporal hazard:** XGBoost `rank:pairwise`, using the same seven timing-safe calendar features as CAL. Frozen parameters: `max_depth=4`, `eta=0.05`, `min_child_weight=1`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.05`, `reg_lambda=3`; selected trial 20, best iteration 0, hence one boosting round.
- **B — Prithvi EO temporal hazard:** the same frozen one-round XGBoost ranking configuration applied only to the 192-D frozen Prithvi embeddings.
- **C — multimodal temporal blend:** the validation-frozen blend `0.4 × p_A + 0.6 × p_B`, where each input is a within-risk-set conditional probability. No TEST-dependent adjustment was permitted.

Static geography and timing-uncertain weather variables were absent from A, B, and C.

```text
Recorded fire/no-fire rows
          │
          ▼
Label-blind 10 km cell × same-year risk sets
          │
          ├── calendar features ──► A ──┐
          │                             ├──► C = 0.4 pA + 0.6 pB
          └── frozen T4 EO ─► Prithvi ─► B ──┘
                                192-D
```

## 8. Frozen temporal split and one-time TEST opening

| Split | Year | Risk sets | Rows |
|---|---:|---:|---:|
| TRAIN | 2020 | 224 | 1,042 |
| VALIDATION | 2021 | 100 | 479 |
| TEST | 2022 | 23 | 92 |
| **Total** | 2020–2022 | **347** | **1,613** |

The Step 22 TEST was evaluated once as the primary held-out evaluation available at that stage of the project. The contemporaneous TEST marker records `TEST_2022_EVALUATED_ONCE`, 23 TEST risk sets, 92 TEST rows, and the frozen verdict `MULTIMODAL TEMPORAL SIGNAL`.

## 9. Step 22 frozen TEST results

Primary evaluation was within-risk-set ranking. Top-1 is the weighted fraction of risk sets in which the case received the highest score; MRR is mean reciprocal rank of the case; concordance is the within-risk-set pairwise case-versus-control ordering rate.

| Model | TEST top-1 | TEST MRR | TEST concordance |
|---|---:|---:|---:|
| Random | 0.295704 | 0.554233 | 0.500000 |
| GEO | 0.295704 | 0.554233 | 0.500000 |
| CAL | 0.478261 | 0.680435 | 0.601760 |
| A | 0.438820 | 0.647494 | 0.611025 |
| B | 0.409420 | 0.640580 | 0.627329 |
| **C** | **0.514493** | **0.702838** | **0.685300** |

The headline result is that validation-frozen multimodal model C ranked the recorded fire date first in **51.45%** of weighted 2022 risk sets and achieved concordance **0.6853**, while static geography remained exactly at chance concordance.

## 10. Predeclared paired uncertainty and permutation controls

Paired grouped bootstrap intervals used **2,000 resamples of TEST risk sets**.

### C minus B

| Metric | Difference | 95% CI |
|---|---:|---:|
| Top-1 | +0.105072 | [0.021739, 0.210145] |
| MRR | +0.062258 | [0.012665, 0.122585] |
| Concordance | +0.057971 | [0.003623, 0.121377] |

All three paired C−B intervals excluded zero.

### C minus A

| Metric | Difference | 95% CI |
|---|---:|---:|
| Top-1 | +0.075673 | [-0.063173, 0.218041] |
| MRR | +0.055345 | [-0.048825, 0.153525] |
| Concordance | +0.074275 | [-0.079801, 0.224638] |

The C−A point estimates were positive, but their intervals included zero.

Permutation controls used 50 deterministic permutations. TRAIN case labels were shuffled within the fixed risk-set design; the frozen model was refit and evaluated against unchanged 2021 VALIDATION labels.

| Model | Statistic | Real validation | Null mean | Empirical p |
|---|---|---:|---:|---:|
| A | Top-1 | 0.356714 | 0.287516 | 0.078431 |
| A | MRR | 0.570633 | 0.524654 | 0.058824 |
| A | Concordance | 0.574744 | 0.506297 | 0.019608 |
| B | Top-1 | 0.365444 | 0.262710 | 0.039216 |
| B | MRR | 0.596533 | 0.512552 | 0.019608 |
| B | Concordance | 0.614899 | 0.506617 | 0.039216 |

The null concordance distributions centered close to 0.5, while both real models exceeded their nulls. This supports non-random temporal ranking signal under the frozen panel design.

## 11. Frozen scientific interpretation

The Step 22 verdict is:

> **MULTIMODAL TEMPORAL SIGNAL**

Within label-blind 10 km same-year risk sets, static geography could not rank dates and remained at chance. Calendar timing and pre-event Prithvi EO each carried temporal information. Their validation-frozen combination produced the strongest 2022 results and improved significantly over Prithvi alone under all three predeclared paired ranking metrics. The study therefore found evidence that calendar and EO information were complementary for ranking a recorded fire date against observed no-fire dates at the same local geographic forecasting unit.

This interpretation is deliberately bounded:

- It is a conditional ranking result, not a population incidence or calibrated-probability result.
- TEST contained only 23 risk sets and 92 rows, so uncertainty remains material.
- The panel used dataset-defined recorded no-fire controls; it does not prove complete fire ascertainment.
- Static geography was controlled at the 10 km cell level, not eliminated at every finer spatial scale.
- Production v2 EO eligibility used granule cloud metadata plus spectral nodata validity, not pixel-level Fmask.
- The result does not establish operational generalization outside the 2020–2022 cohort or the represented geography.

# PRIMARY STUDY FREEZE BOUNDARY

The primary study is frozen at the end of Step 22.

- **Steps 23 and later are POST-HOC / EXPLORATORY EXTENSIONS.**
- No Step 23 or Step 24 result, architecture, hypothesis, cohort expansion, or audit outcome is part of this canonical conclusion.
- Later work must be labeled exploratory, replication, sensitivity analysis, extension, or a new confirmatory study.
- The frozen source hash, `eo_contract_v2`, panel construction, temporal split, model definitions, validation choices, blend weights, TEST metrics, bootstrap procedure, and interpretation above must not be retroactively changed.
- The 2022 TEST outcome has been opened and must not be treated as pristine for selecting or tuning later methods.
- Changes motivated by later evidence require a separately versioned study record rather than edits to this endpoint.

**Freeze boundary respected in this document: YES.**

## 13. Reproducibility and provenance inventory

Primary Step 22 evidence:

- `reports/step22_temporal_panel_models.md`
- `configs/step22_temporal_models_frozen.yaml`
- `artifacts/step22/matched_metrics.csv`
- `artifacts/step22/bootstrap.csv`
- `artifacts/step22/result_summary.json`
- `artifacts/step22/test_2022_opened_once.json`

Panel reconstruction evidence:

- `reports/step21_temporal_panel_revised_gate.md`
- `configs/step21_temporal_panel_revised.yaml`
- `artifacts/step21_revised/contradiction_audit.json`
- `artifacts/step21_revised/gate_summary.json`

EO and production evidence:

- `configs/eo_contract_v2.yaml`
- `reports/step6_planetary_computer_benchmark.md`
- `reports/step6_eo_contract_v2_validation.md`
- `artifacts/step9/v2_full_progress.json`
- `BACKUP_RECOVERY.md`
- `artifacts/recovery_manifest.json`

Shortcut-audit evidence:

- `reports/step6_matched_model_benchmark.md`
- `reports/bounded_leakage_bias_overfitting_audit.md`

Version-control anchors:

- Primary Step 22 snapshot commit: `3cc3f7006818b5a4bf2d0e32080ffb2e2cd76319`
- Recovery-manifest binding commit: `1671827c99bfb7e0e956e893aa4fbd3dd8fcd291`
- Repository remote: `https://github.com/FlowerYes/ricer.git`

The source checksum, encoder identity and checksum, full embedding checksum, frozen configs, metrics, bootstrap results, one-time TEST marker, production state, and recovery inventory are recorded. The only requested historical value that could not be recovered from contemporaneous Step 22 evidence is the **numerical full-test-suite pytest pass count at the freeze point**. Test source and reproduction commands exist, but a later test count must not be presented as the historical Step 22 count.

**Provenance completeness:** complete for the scientific claims and primary artifacts, with the single explicitly documented historical test-count gap above.
