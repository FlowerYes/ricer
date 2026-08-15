# Step 5 — Authenticated pixel-level Fmask pilot

## Executive summary

Earthdata authentication succeeded non-persistently. The repaired, Step-5C-validated
target-year × spatial-group BBox discovery completed for all 480 frozen TRAIN rows,
then exact local Point/`[D-90,D)` filtering restored the scientific query. The
population pass made real authenticated 224×224 HLS Fmask reads only until each
deterministic T4 outcome was fixed; the separate bounded pilot performed all six-band
reads and full spectral/grid validation.

- Step 4 proxy T4 coverage: **68.36%**
- Step 5 design-weighted Fmask-qualified T4 coverage: **74.25%**
- absolute difference: **+5.89 percentage points**
- relative difference: **+8.61%**
- unweighted bounded-sample result: **343/480 (71.46%)**
- approximate weighted 95% interval: **[69.81%, 78.24%]**
- proxy/Fmask agreement across 4,774 operationally evaluated candidates: **78.74%**
- fire minus background weighted coverage: **+1.77 percentage points**
- full-chip/Prithvi pilot: **48 rows, 192-D**
- EO contract decision: **APPROVED**

The 480 rows are a bounded, stratified validation sample; these estimates are not
exact outcomes for all 934,586 source rows.

## Authentication status

**Earthdata authentication: SUCCESS.** Earthaccess used an in-memory environment
strategy with `persist=False`. No `.netrc`, project credential file, token, cookie,
authorization header, or sensitive signed URL was retained. The temporary mode-0600
GDAL header file was removed after each authenticated process.

## 480-row sample design

The unchanged deterministic sample has 480 unique primary-TRAIN rows: 227
fire and 253 background rows, all years 2013–2020,
all seasons, 20 spatial groups, all three frozen sensor eras, and both Step-4 proxy
outcomes. The immutable source SHA-256 remained
`266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`.

## NASA access behavior

The full repaired cache completed 139/139
groups and materialized 480 exact row caches.
It used one worker, a reusable session, atomic resumable pages, stable public metadata,
and a 10-second minimum request cadence. No endpoint or identity rotation occurred.

## HTTP 429/backoff statistics

The full repaired run made 441 requests / 441
pages, with **0 HTTP 429 responses**, **0
retries**, 0.000s backoff, and
4397.369s deliberate throttle wait.

## Actual local Fmask method

Each relevant candidate used an authenticated native-grid 224×224 Fmask COG window.
Fill=255 and bits 0–4 (cirrus, cloud, adjacent, shadow, snow/ice) were rejected; water
bit 5 remained eligible. The frozen limits were valid fraction ≥0.90 and local cloud
fraction ≤0.10, with identical logic for both labels and both sensors. Evaluation
stopped only when later candidates could no longer change the deterministic T4 result.
The full-chip pilot then required all six canonical bands, shared native grid, and
spectral non-nodata validity under the unchanged v1 contract.

## Proxy vs Fmask comparison

| Proxy | Fmask ACCEPT | Fmask REJECT |
|---|---|---|
| ACCEPT | 1388 | 384 |
| REJECT | 631 | 2371 |

## Proxy agreement rate

**78.74%** across 4,774 comparable candidate frames.

## Proxy false-accept rate

**21.67%** among proxy-accepted evaluated frames.

## Proxy false-reject rate

**21.02%** among proxy-rejected evaluated frames.
Granule/local cloud Pearson and Spearman correlations were
0.768 and 0.781;
granule cloud metadata remains a planning proxy, not truth.

## Step 4 proxy T4 coverage

**68.36%.**

## Step 5 actual Fmask T4 coverage

**74.25% design-weighted** and **71.46%
unweighted (343/480)**. The weighted estimate
restores the Step-4 1,002-row design-stratum mixture after deliberate oversampling of
proxy-rejected cases.

## Statistical uncertainty

Approximate weighted Wilson 95% interval: **[69.81%, 78.24%]**;
Kish effective sample size 411.2. It quantifies bounded-sample
uncertainty, not archive-wide certainty.

## Coverage by target class

| value | sample_rows | t4_successes | weighted coverage | 95% CI |
|---|---|---|---|---|
| 0 | 253 | 177 | 73.49% | [67.24%, 78.92%] |
| 1 | 227 | 166 | 75.26% | [68.82%, 80.75%] |

Fire minus background weighted coverage is **+1.77 percentage points**.
This is the measured class-retention difference; no target-specific correction was applied.

## Coverage by year

| value | sample_rows | t4_successes | weighted coverage | 95% CI |
|---|---|---|---|---|
| 2013 | 68 | 29 | 32.71% | [22.20%, 45.30%] |
| 2014 | 76 | 45 | 53.54% | [41.81%, 64.89%] |
| 2015 | 75 | 36 | 42.03% | [31.12%, 53.79%] |
| 2016 | 64 | 49 | 77.82% | [65.11%, 86.83%] |
| 2017 | 55 | 51 | 96.83% | [87.42%, 99.26%] |
| 2018 | 52 | 46 | 92.50% | [81.08%, 97.26%] |
| 2019 | 42 | 41 | 99.20% | [89.92%, 99.94%] |
| 2020 | 48 | 46 | 98.52% | [89.43%, 99.81%] |

## Coverage by season

| value | sample_rows | t4_successes | weighted coverage | 95% CI |
|---|---|---|---|---|
| autumn | 123 | 97 | 81.98% | [73.55%, 88.16%] |
| spring | 120 | 79 | 65.75% | [56.13%, 74.22%] |
| summer | 123 | 88 | 75.06% | [66.04%, 82.32%] |
| winter | 114 | 79 | 73.98% | [64.50%, 81.64%] |

## Coverage by spatial group

| value | sample_rows | t4_successes | weighted coverage | 95% CI |
|---|---|---|---|---|
| station_00 | 25 | 14 | 58.02% | [37.35%, 76.22%] |
| station_01 | 11 | 11 | 100.00% | [72.64%, 100.00%] |
| station_02 | 14 | 10 | 76.86% | [47.61%, 92.39%] |
| station_04 | 40 | 36 | 92.07% | [78.22%, 97.40%] |
| station_08 | 23 | 18 | 76.30% | [54.70%, 89.56%] |
| station_10 | 27 | 21 | 75.60% | [55.99%, 88.29%] |
| station_11 | 33 | 27 | 83.85% | [66.66%, 93.09%] |
| station_12 | 33 | 24 | 74.88% | [56.72%, 87.14%] |
| station_13 | 5 | 2 | 30.68% | [6.93%, 72.44%] |
| station_14 | 27 | 24 | 90.49% | [72.11%, 97.22%] |
| station_15 | 25 | 18 | 74.54% | [53.29%, 88.26%] |
| station_16 | 34 | 18 | 52.44% | [34.83%, 69.47%] |
| station_19 | 19 | 12 | 63.13% | [39.39%, 81.85%] |
| station_20 | 30 | 24 | 84.42% | [66.74%, 93.60%] |
| station_21 | 20 | 9 | 52.74% | [30.61%, 73.85%] |
| station_23 | 6 | 3 | 37.38% | [10.71%, 74.82%] |
| station_25 | 22 | 14 | 72.73% | [50.30%, 87.54%] |
| station_26 | 30 | 20 | 69.93% | [50.56%, 84.09%] |
| station_27 | 34 | 20 | 61.31% | [43.31%, 76.67%] |
| station_28 | 22 | 18 | 88.26% | [66.84%, 96.56%] |

## Coverage by sensor era

| value | sample_rows | t4_successes | weighted coverage | 95% CI |
|---|---|---|---|---|
| l30_dominant | 209 | 107 | 43.58% | [36.66%, 50.77%] |
| s30_available | 197 | 184 | 96.84% | [93.10%, 98.58%] |
| transition | 74 | 52 | 71.73% | [59.62%, 81.34%] |

## S30/L30 usage

Among 343 successful sample rows: S30-only=207,
L30-only=107, mixed=29;
136 (39.65%) required L30 fallback. Unavailable
rows=137. Selection remained S30-first with L30 used
only to fill an incomplete stack.

## Sensor-era confounding assessment

The weighted era coverage range is **53.25 percentage points**. This is
direct evidence that acquisition era must remain an explicit cohort descriptor and
potential confound in future EO modeling; it was not corrected through labels or QA.

## Catalog latency

Controlled Step-5C catalog requests with recorded numeric timings: median 0.650s; p90 0.928s; p95 0.952s.
The full cache's dominant intentional overhead was the 10-second cadence
(4397.4s total). All 480 population rows were
metadata-cache hits, so their row-level catalog query latency was zero.

## Raster retrieval latency

Population Fmask per-row: median 29.291s; p90
65.066s; p95 85.747s.
Bounded full-chip Fmask: median 0.002s; p90 0.002s; p95 0.002s.
Bounded six-band reads: median 50.013s; p90 52.381s; p95 52.930s.

## QA latency

Population per-row QA: median 0.002464s; p90
0.005540s; p95 0.006898s.

## Preprocessing latency

median 0.035s; p90 0.057s; p95 0.058s across 48 T4 rows.

## Prithvi latency

median 0.003s; p90 0.003s; p95 0.003s end-to-end frozen encoder inference per T4 row.
Embedding serialization took 0.001s.

## Cache behavior

Population metadata cache: 480 hits,
0 misses. Persistent Fmask window cache:
0 hits and
4774 misses. Fmask window traffic was
254.85 MiB; bounded full-chip traffic
was 422.37 MiB.
Stable product IDs and checksums, rather than signed URLs, anchor reproducibility.

## Original storage estimate

Step 4 estimated **565.02 GiB**
(approximately 607 GB decimal) for a permanent raster cache.

## Revised storage estimates

| strategy | estimated_permanent_bytes | estimated_peak_working_bytes | estimated_initial_network_bytes | estimated_files |
|---|---|---|---|---|
| A_naive_uncompressed_per_row_rasters | 899.15 GiB | 899.15 GiB | 3.11 TiB | 2960200 |
| B_lossless_compressed_chip_cache | 610.94 GiB | 610.94 GiB | 3.11 TiB | 2960200 |
| C_temporary_rasters_permanent_embeddings | 271.01 MiB | 1.69 MiB | 3.11 TiB | 1 |
| D_shared_exact_product_window_cache | 610.94 GiB | 610.94 GiB | 3.11 TiB | 2960200 |
| E_bounded_LRU_plus_embeddings | 271.01 MiB | 1.69 MiB | 3.11 TiB | 1 |

Under observed compression, the original estimate is **realistic** for a
permanent compressed-cache strategy (revised Strategy B
610.94 GiB), but it is
**avoidable as permanent storage** with verified temporary rasters plus permanent
embeddings/provenance or a bounded LRU. Network retrieval and recomputation are only
partially avoidable.

## Reuse opportunities

The 480-row selected manifest has 1372 frame requests,
1248 unique granules, 111
granules shared by multiple rows, 19
approximate overlapping same-granule pairs, and 1029
repeated centers. Across all primary-TRAIN rows, the cheap location-only analysis found
476,959 unique centers among
476,978 rows
(0.00% exact-center reuse potential).

## End-to-end T4 pilot

The deterministic pilot completed 48 TRAIN rows from source
row through cached metadata, frozen Fmask T4 selection, four full six-band native chips,
preprocessing, Tiny-TL inference, spatial-token mean pooling excluding CLS, and
provenance serialization. It attempted 48
rows and recorded 0 full-chip failures.

## Embedding validation

Output dimension=192; all finite=True;
all row variances positive=True; unique
embeddings=48/48;
repeat max absolute difference=0.
No label was passed into retrieval, preprocessing, or encoder inference, and no
separability or classifier metric was computed.

## Reproducibility results

Repeated rows=8; product IDs, acquisition dates, frame order,
QA selection, chip/Fmask checksums, and preprocessing all matched:
True.
Maximum repeat/stored embedding differences were
0 and
0.

## EO contract decision

**APPROVED.** The unchanged v1 policy produced a complete bounded Fmask study, at least 32 fully validated T4 rows, finite 192-D embeddings, and a successful repeat run. `configs/eo_contract_v1.yaml` was not modified.

## EO eligibility rule

`configs/eo_eligibility_v1.yaml` requires split membership, valid coordinates/date,
archive coverage, strict pre-D timing, frozen sensor preference/fallback, frozen QA,
four unique ≥5-day-spaced frames, all required assets on one grid, and chronological
order. It forbids dependence on `is_fire`, predictions, embedding values, or downstream
performance.

## Proposed matched Step 6 experiment

Design only; not run. Models A (approved tabular → XGBoost), B (frozen 192-D T4
embedding → XGBoost), and C (their combination → XGBoost) must use exactly the same
EO-eligible source rows and unchanged primary split assignments. Model D may use all
leakage-safe tabular rows only to quantify the EO-eligibility cost; it is not a direct
representation comparator. No classifier was trained in Step 5.

## Remaining blockers

No blocker remains for this bounded Step 5 decision. Full TRAIN/validation/test raster
retrieval, classifier training, and any Step 6 execution remain intentionally outside
scope and require explicit approval.

## Files created/modified

Key outputs include `artifacts/proxy_vs_fmask.csv`,
`artifacts/step5_true_t4_availability.csv`, `artifacts/step5_true_t4_frames.csv`,
`artifacts/step5_t4_embeddings.parquet`, `artifacts/step5_reproducibility.json`,
latency/reuse/storage/bias summaries, the full repaired metadata caches, the two
supporting analysis reports, this report, the staged runners, tests, and the approved
eligibility specification. Historical invalid MultiPoint caches remain preserved and
explicitly marked invalid for auditability.
