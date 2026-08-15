# Step 4 — Frozen Earth-observation contract

## Executive summary

Step 4 resolves the scale-critical EO choices without training a classifier or
retrieving full partitions. The frozen v1 contract uses authoritative NASA CMR STAC
discovery and authenticated LP DAAC Earthdata Cloud COG range reads, prefers HLS S30
and fills incomplete stacks with HLS L30, and represents each row with four strictly
pre-event frames (T4) selected inside a 90-day lookback with at least five days between
frames. Chips remain native 224×224×6 HLS pixels at 30 m. The frozen Prithvi
representation remains Tiny-TL revision
`335eadc2c45ad5abe7bd307223e1c48c5b60c41b`, final block 11, mean pooling of valid
spatiotemporal patch tokens excluding CLS, 192 float32 values.

A 1,002-row deterministic TRAIN-only CMR study found four spaced product-level clear
proxy frames for 68.36% of sampled strata. Availability is strongly year-dependent:
23.26% in 2013 versus 94.07% in 2020. A separate 12-row TRAIN-only raster experiment
validated actual T1 `(1,6,1,224,224)` and T4 `(1,6,4,224,224)` inference, finite
192-dimensional embeddings, chronological metadata, exact repeated determinism, and
the no-padding rule. No classifier, validation/test development imagery, or large-scale
job was run.

## Source integrity

The immutable source remains 934,586 rows with SHA-256
`266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`.
It was read only. All Step 2 and Step 3 samples, mappings, chips, manifests, embeddings,
configs, and reports were preserved.

## Historical HLS access findings

The official NASA CMR STAC provider catalog at
`https://cmr.earthdata.nasa.gov/stac/LPCLOUD` exposes the full HLS v2 collections and
per-granule assets. Metadata search is public. Reflectance/Fmask assets use protected
LP DAAC Earthdata Cloud HTTPS or S3 paths and require NASA Earthdata Login.
HLS bands are individual COGs, permitting authenticated block/range reads of a small
window without whole-scene download.

Exact findings, alternatives, authentication, rate behavior, and official sources are
documented in `reports/historical_hls_access_analysis.md`.

## Historical archive selected

- provider: NASA EOSDIS LP DAAC Earthdata Cloud
- discovery: CMR STAC `LPCLOUD`
- S30: `HLSS30_2.0`, concept `C2021957295-LPCLOUD`
- L30: `HLSL30_2.0`, concept `C2021957657-LPCLOUD`
- off-cloud asset method: authenticated HTTPS COG range reads
- in-region method: temporary Earthdata S3 credentials in AWS `us-west-2`

Planetary Computer remains a diagnostic mirror for 2020-forward HLS, not the historical
scale source. No Earthdata secret was present on the VM and none was created or stored.

## S30 temporal coverage

Official CMR STAC start: 2015-11-28. The 2013 and 2014 train years have no possible S30;
only 4,885 of 51,164 primary-train rows in 2015 have target dates after the S30 start.
All primary-train rows from 2016 onward are temporally after the collection start.
Public CMR point/time queries verified historical S30 items over Morocco.

## L30 temporal coverage

Official CMR STAC start: 2013-04-11. Of 47,734 primary-train rows in 2013, 40,187 have
target dates after that start; 2014 onward is fully after the collection start. Early
2013 has neither HLS source. Public CMR queries verified Morocco L30 items in 2017.

`artifacts/eo_archive_coverage_by_year.csv` contains exact train counts, class counts,
temporal eligibility, and full/partial/none flags for 2013–2020.

## S30/L30 policy decision

### Policy A — S30 only

This provides the cleanest Sentinel-derived domain and satisfies the explicit Sentinel
objective, but removes 2013–2014 and most of 2015. It would change the historical
benchmark and concentrate the EO cohort in later years.

### Policy B — S30 preferred, L30 fallback

This retains Sentinel information whenever available and extends potential coverage to
April 2013. Both products are HLS v2, 30 m, BRDF-adjusted/harmonized surface reflectance
with common canonical bands and Fmask. Remaining risks are sensor-domain effects and
mixed-sensor T4 stacks, so every frame retains collection/sensor identity.

### Policy C — S30-era EO benchmark only

This offers consistent Sentinel-derived inputs but defines a different temporal cohort
and cannot support claims across the full 2013–2020 training history.

Decision: Policy B is primary. The deterministic algorithm selects acceptable S30
frames first, then fills unoccupied T4 positions with acceptable L30 frames under the
same cutoff, QA, ranking, and spacing rules. Policy C is frozen as a future ablation;
it is not substituted silently for the main benchmark.

## Single versus multi-temporal analysis

| Factor | T1 | T4 |
|---|---|---|
| Scientific content | nearest pre-event surface state | short pre-event trajectory/context |
| Pretraining consistency | supported but different from four-frame published config | matches published four-frame temporal dimension |
| Cloud robustness | one acceptable acquisition required | four acceptable acquisitions required |
| Early historical coverage | higher | substantially lower in L30-only era |
| Storage/range reads | 1× | approximately 4× |
| Encoder tokens | 197 | 785 |
| Missing-frame handling | unavailable only if zero | unavailable if fewer than four |
| Engineering complexity | lower | frame identity/spacing/order required |

Decision: T4 is primary because it restores the documented four-frame temporal context
and encodes pre-event evolution without labels. T1 remains a frozen engineering and
future modeling ablation. Variable T is technically possible in the encoder, but a
variable-width scientific feature definition would entangle representation with image
availability. Primary v1 therefore requires exactly four real frames.

## Tiny T1/T4 engineering experiment

The source pool was the preserved Step 3 operational training-only sample, ordered by
SHA-256 of `(seed, source_row_id)`. Rows were evaluated until twelve had four acceptable
frames. Two earlier candidates had fewer than four and were marked unavailable; their
frames were not padded or saved as complete observations.

Actual results:

- 12 rows, 7 spatial groups, 7 fire and 5 control rows
- 48 unique frames/products, all S30 in this 2020 diagnostic
- acquisitions 1–54 days before D
- minimum observed within-row spacing: 5 days
- usable pixel fraction: 0.91460–1.00000 (mean 0.99028)
- cloud fraction: 0.00000–0.07651 (mean 0.00504)
- diagnostic cache: 21,159,610 bytes
- T1 input/tokens: `(1,6,1,224,224)` / `(1,197,192)`
- T4 input/tokens: `(1,6,4,224,224)` / `(1,785,192)`
- both outputs: finite 192-dimensional float32 embeddings with positive variance
- repeated maximum absolute difference: 0.0 for three samples in each mode
- median latency: T1 1.981 ms, T4 3.005 ms; T4/T1 1.517×
- peak allocated CUDA memory: T1 60,955,648 bytes, T4 75,406,336 bytes; 1.237×

The T1 arithmetic mean includes a 0.187 s first-call warm-up, so the contract compares
median row latency. Runtime measurements are engineering diagnostics, not throughput
benchmarks or predictive comparisons.

## Frozen temporal selection rule

For target calendar date D:

1. Candidate acquisition is in `[D-90 days, D)`; acquisition date D or later is
   forbidden.
2. For S30, order by acquisition timestamp descending and product ID ascending.
3. Evaluate sample-local Fmask/spectral QA. Accept the nearest candidate at least five
   calendar days from every already selected frame.
4. Continue until four S30 frames exist or S30 is exhausted.
5. If fewer than four, repeat the identical process with L30 to fill only the remaining
   positions.
6. Sort selected frames chronologically before preprocessing/model input.
7. If fewer than four exist after both collections, mark EO unavailable. Do not pad,
   duplicate, interpolate, widen the window, or use D/post-D imagery.

`is_fire` is not an argument to the selection function.

## Frozen prediction cutoff

The operational rule remains the Step 2 conservative calendar contract: EO acquisition
calendar date must be strictly earlier than target date D; latest allowed is D-1. The
source has no event timestamp/timezone, so no timezone conversion is permitted.

NASA HLS v2 is a currently reprocessed historical product. Contract v1 therefore
supports a retrospective EO-enhanced benchmark and does not claim that current v2
files were operationally published by historical D-1. The imagery information itself
must be from a pre-D acquisition. This distinction resolves the processing-latency
conflict explicitly rather than hiding it.

## QA/cloud policy

- QA source: HLS v2 `Fmask`
- fill 255: invalid
- reject bit 0 cirrus, bit 1 cloud, bit 2 adjacency, bit 3 shadow, bit 4 snow/ice
- bit 5 water: allowed when otherwise valid
- spectral validity: finite and non--9999 in all six channels
- accept chip only when usable fraction ≥0.90 and cloud-like bits 0–3 fraction ≤0.10
- partially invalid pixels: zero after normalized-space mean imputation
- pool a patch token only when ≥50% of its 16×16 pixels are valid

The same thresholds apply to every label, year, station, season, split, collection, and
frame. Missing asset, grid mismatch, failed range read, or failed threshold produces a
recorded rejection reason.

## Spatial chip policy

The Step 3 geometry is frozen: native HLS 224×224 pixels × six bands at 30 m, a
6.72 km × 6.72 km footprint. Input coordinates are frozen as EPSG:4326 longitude/
latitude for search; each chip remains in its HLS MGRS UTM tile grid. No reprojection,
resampling, or cross-tile mosaic is allowed. The nearest native pixel anchors the even
window (112 pixels before and 111 after). Out-of-tile pixels are fill and count invalid.
Each frame has a 14×14 patch-validity mask aligned to the 16×16 spatial patch grid.

## Bounded availability-study design

One deterministic hash-minimum primary-TRAIN row was selected for every populated
`(year, is_fire, season, spatial_group)` stratum: 1,002 rows across 2013–2020, both
classes, four seasons, 20 groups, and sixteen 2° diagnostic geographic cells.

One combined S30/L30 CMR STAC query per row covered the frozen 90-day interval. The
client used four workers, pagination, bounded retries, `Client-Id`, and CMR
`retry-after`; all 1,002 rows resolved with zero final catalog errors. It did not
download the 1,002 raster stacks.

Because Earthdata asset authentication was absent, candidate QA in this study is the
required-assets plus granule `eo:cloud_cover <=10%` proxy. This limitation is explicit
in every row and prevents overclaiming a final local-Fmask success rate.

## EO availability statistics

- T4 proxy available: 685/1,002 (68.36%)
- fewer than four spaced proxy frames: 260 (25.95%)
- candidates but none passed clear/asset proxy: 24 (2.40%)
- archive unavailable/no catalog imagery: 33 (3.29%)
- median nearest proxy frame: 7 days
- median usable proxy timestamps: 7

Year-specific T4 proxy success rises from 23.26% in 2013, 36.92% in 2014, and 37.29%
in 2015 to 78.99% in 2016, 88.10% in 2017, 90.00% in 2018, 98.40% in 2019, and
94.07% in 2020.

## Availability bias analysis

Controls had 66.78% proxy success and fire rows 70.47%; both had median nearest frame
7 days before D. Spring was lowest at 59.11% and autumn highest at 76.38%.
Station proxy success ranged from 25.00% to 96.67%, although extremes include small
stratum counts. Material 2° cells ranged from 46.30% to 93.10%.

The missingness is dominated by sensor era and cadence, not target class, but is not
missing completely at random. Full interpretation and sample-size caveats are in
`reports/eo_availability_bias_analysis.md`.

## Expected scale coverage

Estimates apply the bounded sample's year-specific proxy rates to train-year row counts.
Years 2021–2022 are not queried; their estimates use the mean 2016–2020 training proxy
rate, 89.91%.

| Scope | Candidate rows | Expected served | Expected proxy rate | T4 timestamp chips | Catalog queries |
|---|---:|---:|---:|---:|---:|
| A: primary train | 476,978 | 344,061 | 72.13% | 1,376,244 | 476,978 |
| B: primary train+validation+test | 503,143 | 367,587 | 73.06% | 1,470,348 | 503,143 |
| C: all source rows after L30 start | 922,586 | 691,098 | 74.91% | 2,764,392 | 922,586 |

These are planning estimates, not authorization or final Fmask-served counts.

## Storage estimates

The T4 diagnostic's mean compressed frame was 437,751 reflectance bytes plus 3,074
Fmask bytes. Applying those observed sizes:

| Scope | Reflectance | QA | Total range/download payload proxy | Raw float32 embeddings |
|---|---:|---:|---:|---:|
| A | 602.45 GB | 4.23 GB | 606.68 GB | 264.24 MB |
| B | 643.65 GB | 4.52 GB | 648.17 GB | 282.31 MB |
| C | 1.210 TB | 8.50 GB | 1.219 TB | 530.76 MB |

Actual authenticated COG range transfer is block-aligned and may differ. A cache that
stores all six-band TIFFs dominates cost; embeddings are small. Content reuse across
identical product/window keys may reduce totals, while filesystem/Parquet overhead may
increase them.

## Compute/GPU estimates

Using the measured T4 median of 3.005 ms per row on the RTX 5090:

| Scope | Inference seconds | GPU hours | Asset range streams (6 bands + Fmask/frame) |
|---|---:|---:|---:|
| A | 1,034 | 0.287 | 9,633,708 |
| B | 1,104 | 0.307 | 10,292,436 |
| C | 2,076 | 0.577 | 19,350,744 |

These exclude catalog latency, authentication, remote range I/O, preprocessing,
checksum, retries, serialization, and orchestration; wall time will be network-bound.
They must not be treated as end-to-end job-duration promises.

## Cache/provenance design

Cache v1 uses SHA-256 of canonical sorted JSON containing provider, collection,
product ID, acquisition timestamp, center, geometry, native CRS, band assets, QA asset,
and contract version. Proposed path:

`artifacts/eo_cache_v1/{collection}/{product_id}/{cache_key}/{asset_role}.tif`

The manifest is one row per source row and frame index, while identical cache objects
may be shared. Every row retains source ID, frame index, stable STAC item, sensor,
timestamp, bounds/transform/CRS, band list, Fmask identity, local paths, checksums, and
preprocessing version. Valid immutable hits resume immediately; failed/missing objects
retry with bounded backoff; expiring credentials/URLs are never persisted. Writes must
be atomic and checksum-validated before promotion.

The 48-frame diagnostic implemented the content key and checksum mapping in
`artifacts/eo_step4_temporal_cache/`.

## Frozen Prithvi representation

- model: `ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL`
- revision: `335eadc2c45ad5abe7bd307223e1c48c5b60c41b`
- checkpoint SHA: `d47326db9bad502b611f73e3e3f3a0e68b7b82640d67c22c795417f7209f8d70`
- final encoder block: 11
- mode: eval + inference mode; gradients disabled
- input: `(1,6,4,224,224)`
- temporal metadata: chronological per-frame `[year, day_of_year]`
- location metadata: immutable source `[latitude, longitude]`
- pooling: mean valid final-layer spatiotemporal patch tokens, CLS excluded
- output: 192 float32 values

This is the Step 3 representation extended over four real temporal frames; neither CLS
nor model scale was changed.

## `eo_contract_v1.yaml` summary

`configs/eo_contract_v1.yaml` contains no hidden selection defaults. It freezes archive
IDs/endpoints/authentication, calendar cutoff and retrospective scope, collection
preference, 90-day T4 selection, spacing and missing rules, Fmask thresholds, native
geometry, six-band mappings, normalization, model revision/block/metadata/pooling, and
cache identity/retry/checksum policy.

## Remaining uncertainties

1. Historical sample-local Fmask availability rates and actual COG transfer bytes need
   an authenticated bounded pilot; current 1,002-row results are catalog proxies.
2. Source timezone/event timestamp, coordinate CRS provenance, point footprint, and
   label/negative-control provenance remain absent. Contract v1 makes explicit
   conservative operational assumptions but cannot restore missing provenance.
3. Current HLS v2 reprocessing was not necessarily published at historical D-1; this is
   a retrospective benchmark, not a historical live-forecast simulation.
4. Mixed S30/L30 sensor effects require the frozen future S30-only ablation; they were
   not assessed with labels in Step 4.
5. Scale estimates do not include rate throttling, cache duplication across nearby
   points, preprocessing wall time, or object-store fees.

## Recommendation for Step 5

Provision Earthdata authentication through secret management and run a separately
approved historical pilot on a small, fixed TRAIN-only subset. Verify local Fmask rates,
HTTPS versus in-region S3 range behavior, actual transferred bytes, cache atomicity,
and resume/retry behavior against contract v1. Do not begin full-partition retrieval
until that pilot reproduces the manifest/checksum and missingness rules. Validation/test
availability should then be measured without altering the frozen contract.

## Files created/modified

Created:

- `configs/step4_study.yaml`
- `configs/eo_contract_v1.yaml`
- `src/prithvi/multitemporal.py`
- `scripts/build_step4_coverage_and_availability.py`
- `scripts/run_step4_temporal_experiment.py`
- `scripts/analyze_step4_results.py`
- `tests/test_step4_eo_contract.py`
- `artifacts/eo_archive_coverage_by_year.csv`
- `artifacts/eo_availability_sample.csv`
- `artifacts/eo_availability_bias_summary.csv`
- `artifacts/step4_temporal_candidate_audit.csv`
- `artifacts/step4_temporal_frames.csv`
- `artifacts/step4_temporal_embeddings.parquet`
- `artifacts/step4_temporal_metrics.json`
- `artifacts/step4_summary_metrics.json`
- `artifacts/eo_scale_estimates.csv`
- `artifacts/eo_step4_temporal_cache/` (48 six-band + 48 Fmask diagnostic files)
- `reports/historical_hls_access_analysis.md`
- `reports/eo_availability_bias_analysis.md`
- `reports/step4_eo_contract.md`

Modified, backward-compatibly:

- `src/prithvi/encoder.py` (explicit `num_frames`, default still derived from config)
- `requirements.txt` (direct `requests` pin already present in the tested lock)

Preserved unchanged: source parquet, all Step 1–3 artifacts/configs/reports, and
`requirements-lock.txt` because no installed package changed.

Step 4 stops here. No classifier, predictive metric, Prithvi tuning, full-train EO job,
validation/test development retrieval, benchmark modification, or Step 5 work occurred.
