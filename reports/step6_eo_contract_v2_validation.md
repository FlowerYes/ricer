# Step 6 EO Contract v2 Validation

## Decision

**V2 APPROVED FOR 2020+ POPULATION.** The decision was made only after applying the predeclared representation bands (strong: median cosine >=0.95; moderate: 0.90–0.95; weak: <0.90) and completing the fixed 24-row end-to-end benchmark. No population retrieval or model training was launched.

`eo_contract_v1` remains unchanged and is the high-rigor pixel-Fmask reference. Steps 1–4 remain unchanged, and Step 5 remains the real pixel-level QA validation study. `eo_contract_v2` is the explicitly approximate, scalable production contract.

## Preserved state and safe pause

The Planetary Computer production process was stopped between row checkpoints. The preserved 2020+ checkpoint contains 423 `embedding_complete`, 544 `terminal_ineligible`, 107,914 `pending_fmask`, and zero `processing` rows (967 assessed). Existing SQLite WAL state, 503,143-row materialization, 13,874,748 row-product associations, caches, embeddings, provenance, NASA/Planetary Computer backends, and v1 artifacts were not reset or invalidated.

## Why v1 production expanded

The root cause is **E: a combination of exhaustive candidate-level Fmask qualification (B) and six-band retrieval for each Fmask-acceptable candidate before the temporal selector reaches T4 (C)**. It is not a duplicate post-T4 reread bug. The code stops once an exact T4 result is established; terminal rows exhaust their candidates.

The 961 completed production rows recorded in the preserved database had 10.47 candidate products per row on average (median 9, p90 21, maximum 51). They performed 6,741 Fmask logical reads and 21,342 six-band logical reads (3,557 six-band candidate bundles), for 28,083 logical remote asset opens: 29.2227 per completed row. Recorded traffic was 52,023,860,286 bytes, or 54,135,130 bytes (54.14 MB decimal) per completed row. Approximate attribution was 4.51 GB to Fmask and 47.52 GB to the spectral reads. The useful uncompressed 224×224 payload was 2.48 GB, versus 52.02 GB recorded on the host. Because host RX deltas overlap under concurrency, byte totals are approximate and may be inflated.

Terminal rows evaluated 5.99 Fmask candidates on average (median 5); eligible rows evaluated 8.34 (median 8). STAC/item-resolution requests were zero because deterministic Planetary Computer paths were used. Exact-chip cache hits were zero, consistent with predominantly unique product/window identities.

The user-observed production snapshot was 49.7 rows/hour (about 2,190.8 hours for 108,881 rows). Timestamps for the later preserved 961-row checkpoint imply 3,192 rows/hour, so short checkpoint-derived throughput is inconsistent with the long-run snapshot and is not used as the operational v1 projection.

## Scalable v2 design

V2 consumes the existing materialized row–product associations and performs no new CMR discovery:

`materialized candidates → finite granule cloud metadata <=10% and six spectral assets present → frozen S30-first/L30-fill selector → exact T4 locally → retrieve only 4×6 selected spectral windows → unchanged normalization and frozen Tiny-TL encoder`.

V2 preserves `[D-90,D)`, excludes D/post-D imagery, requires four unique acquisitions separated by at least five days, retains S30 preference with L30 fallback, uses native 224×224 HLS chips and the canonical six bands, and returns the same 192-D final-token mean representation. Labels are not inputs to selection, retrieval, preprocessing, or encoding.

The exact scientific difference is that v2 replaces local pixel-Fmask scene acceptance with pre-retrieval granule cloud metadata and, because no Fmask raster is fetched, replaces Fmask invalid-pixel masking with six-band spectral-nodata-only masking. It retrieves no candidate Fmask windows and no spectral windows beyond the final four metadata-selected acquisitions.

## Paired v1-v2 Step 5 validation

The full 480-row Step 5 sample was reconstructed from the preserved complete SQLite row-product associations (10,024 candidates across 468 rows), not the truncated candidate-audit table that stops after v1 finds T4.

| Metric | Result |
|---|---:|
| v1 eligible | 343 / 480 |
| v2 eligible | 295 / 480 |
| Eligibility agreement | 80.00% |
| False eligible under v2 relative to v1 | 24 / 480 (5.00%) |
| False ineligible under v2 relative to v1 | 72 / 480 (15.00%) |
| Both eligible | 271 |
| Exact sequence agreement among both eligible | 29.1513% |
| Mean shared frames among both eligible | 2.7306 / 4 |
| Median shared frames among both eligible | 3 / 4 |

Among both-eligible rows, the shared-frame distribution was: 0 frames (12), 1 (29), 2 (58), 3 (93), and 4 (79). This is an approximation at the cohort and sequence levels and is disclosed as such.

Step 5’s original evidence remains unchanged: proxy design-weighted T4 coverage 68.36%; real Fmask design-weighted coverage 74.25% (95% CI 69.81–78.24%); proxy/Fmask candidate agreement 78.74%; and +1.77 percentage points fire-minus-background retention.

## Frozen representation sensitivity

Thirty-six existing Step 5 pilot rows had a stored v1 embedding and a valid v2 T4. The comparison reused 101 cached spectral frames and fetched only 43 missing bounded frames (258 spectral assets). Every output was finite and 192-D.

| Metric | Result |
|---|---:|
| Mean cosine similarity | 0.998601 |
| Median cosine similarity | 0.999704 |
| p10 / p90 cosine similarity | 0.995671 / 1.000000 |
| Mean / median L2 distance | 0.447426 / 0.308939 |
| Mean Pearson correlation | 0.998600 |
| Predeclared interpretation | Strong |

Median cosine by shared-frame count was 0.997293 (0/4, n=1), 0.999606 (1/4, n=3), 0.998973 (2/4, n=8), 0.999689 (3/4, n=14), and 1.000000 (4/4, n=10). The low-overlap strata are small and are reported descriptively rather than treated as precise population estimates.

## Full local 2020+ selection and projected work

The selector processed all 108,881 materialized 2020+ rows locally in 11.11 seconds (35.27 million rows/hour). It found 104,068 v2-eligible rows and 4,813 terminally ineligible rows. Eligible counts were 77,916 TRAIN, 16,030 VALIDATION, and 10,122 TEST. TEST labels/performance were not accessed.

The eligible cohort contains 416,272 selected acquisitions and 4,139 unique selected products. It requires exactly 2,497,632 spectral window opens (24 per eligible row; 22.939 per total 2020+ row) and no Fmask raster requests. The earlier known-window measurement projects 808.52 GB. The complete-row 8-worker benchmark observed 8.707 MB/eligible row, projecting approximately 906.12 GB of network traffic; this figure includes actual COG range overhead and is preferred for operations planning.

Relative to observed v1 completed rows, v2 reduces average logical asset opens per total scoped row by 21.50% (29.2227 to 22.9391) and measured bytes per processed eligible row by about 6.22× (54.14 MB to 8.71 MB), while eliminating candidate QA latency and all population Fmask reads.

## Complete-row Planetary Computer benchmark

The same deterministic 24-row 2020+ TRAIN-only sample was used for every configuration. Each run began with materialized metadata, constructed local v2 T4, read exactly 576 spectral windows, performed spectral-only preprocessing, and produced 24 distinct finite 192-D embeddings. No Fmask raster was opened and the population state database was read-only.

| Workers | Rows/hour | Wall seconds | Approx. bytes | MB/s | CPU process % of one core | GPU mean % | Errors/throttles/retries |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 632.85 | 136.53 | 208,677,670 | 1.53 | 4.96 | 0.05 | 0 |
| 2 | 1,229.20 | 70.29 | 208,641,984 | 2.97 | 8.92 | 0.10 | 0 |
| 4 | 2,467.00 | 35.02 | 208,733,203 | 5.96 | 19.81 | 0.15 | 0 |
| 8 | 3,822.33 | 22.60 | 208,967,643 | 9.24 | 28.93 | 0.28 | 0 |

The best healthy complete-row rate is 3,822.33 rows/hour. Processing the 104,068 eligible rows projects to 27.23 hours; local selection of all 108,881 rows is negligible by comparison. This projection is based on a bounded sample and should be monitored during any later production launch.

## Decision rationale and limitations

V2 passes both gates: representational agreement is strong under the predeclared band, and full-row throughput is operationally practical. Eligibility agreement is only 80%, and exact T4 sequence agreement is 29.15%; these are material approximation limits, not hidden equivalence. Future analysis must identify production representations as `eo_contract_v2`, retain v1/Step 5 as the validation reference, and use identical EO-eligible rows across direct representation comparisons.

No 2020+ population process was launched, no pre-2020 processing was performed, and no classifier was trained or evaluated.

## Reproducible outputs

- `configs/eo_contract_v2.yaml`
- `reports/eo_contract_v1_to_v2_migration.md`
- `artifacts/step6/v1_production_diagnostic.json`
- `artifacts/step6/v1_vs_v2_t4_comparison.csv`
- `artifacts/step6/v1_vs_v2_embedding_comparison.csv`
- `artifacts/step6/v1_vs_v2_embedding_summary.json`
- `artifacts/step6/v2_2020_selection.parquet`
- `artifacts/step6/v2_population_projection.json`
- `artifacts/step6/v2_end_to_end_sample.csv`
- `artifacts/step6/v2_end_to_end_benchmark.json`
