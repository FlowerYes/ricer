# Step 5 — Authenticated Fmask pilot (grouped CMR response failed validation)

## Executive summary

Earthdata authentication previously succeeded non-persistently, and a real protected
HLS Fmask window plus all six matching 224×224 band windows were retrieved
successfully. This continuation replaced the one-query-per-row catalog design with
eight resumable annual MultiPoint groups. Offline planning reduced expected catalog
requests from 480 to 13 (97.29%). Exact per-row point-footprint intersection and
`[D-90,D)` filtering occur locally before the unchanged selector, so eligibility is
not broadened.

After the cooldown, the two required single-request probes returned HTTP 200 in 1.219
and 1.850 seconds, with exactly 10 seconds between them. Neither exposed a
`Retry-After` or rate-limit header, and both returned zero results. The grouped job
then resumed with those two results cached and made six new sequential requests at a
10-second minimum cadence. All six returned 200, with zero 429s and zero retries.

All eight annual groups nevertheless returned zero records, contradicting 10,021
S30/L30 candidates preserved in the Step 4 sample columns. The empty response was
therefore rejected by a scientific validation gate rather than interpreted as
archive absence. Catalog access stopped without starting Fmask retrieval.

Consequently, none of the 480 frozen TRAIN rows has a complete CMR-discovered
candidate set. Proxy error rates, real T4 coverage, availability bias, the 32–64 row
embedding pilot, and a final EO contract decision cannot be produced without
fabricating missing evidence. Step 5 is not complete, `eo_contract_v1` is unchanged,
and Step 6 has not started.

## Authentication status

**Earthdata authentication: SUCCESS.** The official Earthaccess environment strategy
was used with `persist=False`. No `.netrc` was created, no credential was written to a
project file, and no token, cookie, authorization header, or sensitive URL was
logged. The transient environment was cleared after the final attempt. The temporary
mode-0600 GDAL header file was deleted; zero Step-5 header files remained in `/tmp`.

## 480-row sample design

The existing deterministic sample remains unchanged and contains only primary-TRAIN
rows:

- 480 rows and 480 unique source IDs;
- 253 controls and 227 fire rows;
- all years 2013–2020, all four seasons, and all 20 spatial groups;
- 209 L30-dominant, 74 transition, and 197 S30-available rows;
- 295 Step-4 proxy-qualified and 185 proxy-rejected rows;
- SHA-256 `002b0521e1134d0589ed9ccaa39144f26122be03adfbf1687a459c5554b44696`.

The immutable source SHA-256 was reverified as
`266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`.
`configs/eo_contract_v1.yaml` still parses with the frozen policy.

## NASA access behavior

Protected LP DAAC asset access succeeded. Public CMR STAC was no longer rate-limited
in this continuation, but returned scientifically inconsistent empty results. The
replacement design uses one reusable session, one worker, ten seconds between grouped
requests, 1,000-item pages, page-level atomic checkpoints,
exponential backoff with jitter, bounded retries, and stable non-secret metadata.
There are eight annual groups; each query is limited to that year's sample points and
the union of their frozen lookback intervals. No identity or endpoint was rotated.

## Old versus grouped CMR request estimate

| Design | Expected requests | Immediate root groups | Estimated reduction |
|---|---:|---:|---:|
| Independent row searches | 480 | 480 | — |
| Annual MultiPoint groups with pagination | 13 | 8 | 467 requests / 97.29% |

The estimate was calculated and saved before contacting CMR. The service returned one
empty page for each group. Those pages are cached but invalid for scientific use.

## HTTP 429/backoff statistics

| Attempt | Requests | HTTP 429 | Retries | Pages | Backoff |
|---|---:|---:|---:|---:|---:|
| Initial conservative attempt | 6 | 6 | 6 | 0 | about 32.89 s |
| Final cooldown attempt | 8 | 8 | 8 | 0 | 93.8716 s |
| Grouped-design attempt | 8 | 8 | 8 | 0 | 93.4280 s |
| Cooldown probes | 2 | 0 | 0 | 2 empty | 10.0000 s cadence wait |
| Resumed uncached groups | 6 | 0 | 0 | 6 empty | 49.9962 s throttle wait |
| Earlier attempts only | 22 | 22 | 22 | 0 | about 220.19 s backoff |

Both probes used one worker, no concurrency, and no automatic retry. Probe 1 had
status 200, 1.219-second latency, and zero results; probe 2 had status 200,
1.850-second latency, and zero results. `Retry-After` and relevant rate-limit headers
were absent in both. The completed grouped run recorded eight cached groups, six new
successful requests, zero new 429s, zero retries, and zero candidates. A validation
artifact records the contradiction with the 10,021 Step 4 candidates.

## Actual local Fmask method

The protected-read validation used native GDAL `/vsicurl` byte ranges with a
short-lived authorization-header file outside the project. Fmask was read first on
the frozen native 224×224 grid. Fill=255 and HLS Fmask bits 0–4 were rejected; bit-5
water remained allowed. Spectral nodata was combined with Fmask validity, and the
unchanged acceptance thresholds were valid fraction ≥0.90 and cloud fraction ≤0.10.

One previously documented stable S30 product for TRAIN source row 591083 was used
only to validate the protected pixel path without issuing another catalog lookup. It
returned a 6×224×224 chip, valid fraction 1.0, cloud fraction 0.0, and an accepted QA
decision. This is a systems measurement, not a 480-row study result.

## Proxy vs Fmask comparison

Not measured. Candidate discovery failed before any frozen-sample row could be
compared. The output placeholder contains zero rows.

## Proxy agreement rate

Not measured; no valid comparison denominator exists.

## Proxy false-accept rate

Not measured; no valid comparison denominator exists.

## Proxy false-reject rate

Not measured; no valid comparison denominator exists.

## Step 4 proxy T4 coverage

**68.36%.** This remains a granule-cloud metadata planning estimate for the Step 4
1,002-row TRAIN study.

## Step 5 actual Fmask T4 coverage

Not measured. The requested absolute and relative differences from 68.36% therefore
cannot be calculated.

## Statistical uncertainty

No interval is reported because zero of the 480 rows has a complete actual-Fmask
outcome. An interval around a fabricated or partial denominator would be misleading.

## Coverage by target class

Not measured. The planned denominators are 253 background and 227 fire rows; no
class-level actual-Fmask numerator exists.

## Coverage by year

Not measured. Every year from 2013 through 2020 is represented in the sample.

## Coverage by season

Not measured. Autumn/spring/summer/winter denominators are 123/120/123/114.

## Coverage by spatial group

Not measured. All 20 primary-TRAIN spatial groups are represented.

## Coverage by sensor era

Not measured. L30-dominant/transition/S30-available denominators are 209/74/197.

## S30/L30 usage

Not measured. The frozen S30-first/L30-fallback selector remains implemented and
unit-tested, but it cannot run without catalog candidates.

## Sensor-era confounding assessment

Step 4's proxy evidence still flags a substantial year/sensor-era gradient. Actual
Fmask did not supply enough observations to confirm, attenuate, or amplify it. Sensor
era remains a likely unresolved confound.

## Catalog latency

The two controlled probe latencies were 1.219 and 1.850 seconds. The six remaining
requests succeeded, but their pages were empty and the complete response set failed
scientific validation; it is therefore not a valid discovery-throughput benchmark.

## Raster retrieval latency

For the single protected systems validation, Fmask took 4.281 seconds and the
two-worker six-band phase took 13.235 seconds. Total window-to-chip wall time was
17.517 seconds. Approximate host-interface receive traffic was 2,270,631 bytes. One
frame is insufficient for median, p90, or p95 population estimates.

## QA latency

Instrumented in the runner, but no frozen-sample latency distribution exists. The
single check was negligible relative to network reads and is not promoted to a
population statistic.

## Preprocessing latency

Not measured for a complete T4 sequence.

## Prithvi latency

Not measured in Step 5 because no CMR-discovered row reached T4.

## Cache behavior

All eight grouped pages were cached with zero granule records; two were probe cache
hits and six were cache misses. Because this contradicts Step 4, the runner now
requires a separate `validated` grouped-discovery artifact before authentication or
Fmask work and refuses these caches. The
The implementation writes each successful page atomically, resumes from the saved
pagination position, consolidates stable product/collection/time/geometry/asset
identity, rejects temporary or sensitive asset URLs, and deterministically generates
the existing per-row cache format after all eight groups complete. Cache determinism,
stable HLS tile identity, and grouped-versus-independent local filtering are tested.

## Original storage estimate

Step 4 estimated approximately 607 GB for compressed permanent chips across the
projected EO-served primary-TRAIN cohort. A raw per-row six-band-plus-Fmask T4 layout
would be about 898 GB. These remain planning estimates, not measured Step 5 totals.

## Revised storage estimates

| Strategy | Permanent storage | Peak working storage | Network/recompute implication |
|---|---:|---:|---|
| A — naive permanent raster cache | about 898 GB raw | about 898 GB | one retrieval, highest permanence |
| B — compressed chip cache | about 607 GB planning baseline | about 607 GB | one retrieval; compression assumptions remain unvalidated |
| C — temporary rasters + permanent embeddings | about 264 MB embedding payload plus provenance | bounded T4 workspace | raster retrieval repeats if provenance must be reverified |
| D — shared acquisition/tile cache | unknown until reuse is measured | policy-dependent | can reduce transfer and files when windows share blocks |
| E — bounded LRU + remote windows | bounded configurable cache plus about 264 MB embeddings | cache limit | lowest permanent disk, potentially repeated network cost |

The 607 GB estimate is clearly avoidable as permanent storage if validated embeddings
and provenance are retained, but Step 5 cannot determine how pessimistic it is for
network traffic or shared-block caching. A 192-D float32 embedding payload is 768
bytes per row before Parquet/provenance overhead.

## Reuse opportunities

Not measured for actual selected frames. The analysis code is ready to count product,
date, tile, location, identical-center, overlapping-window, and nearby-window reuse,
but no CMR candidate or selected-frame manifest was produced.

## End-to-end T4 pilot

Not run. `artifacts/step5_t4_embeddings.parquet` is absent. The successful single
frame cannot be hand-promoted into a deterministic 32–64 row T4 pilot.

## Embedding validation

No Step 5 embeddings exist, so 192-D finiteness, variance, distinctness, deterministic
repeat inference, and source mapping cannot be claimed for this pilot.

## Reproducibility results

Source/sample selection, Fmask decoding, and pure temporal selection are deterministic
under tests. Scientific retrieval/selection/embedding reproducibility was not run
because no successful T4 row exists.

## EO contract decision

**Decision gate not reached.** None of APPROVED, APPROVED WITH MINOR REVISION, or NOT
APPROVED is issued without the required 480-row actual-Fmask evidence. The v1 contract
is unchanged and is not cleared for Step 6 by this run. The successful authenticated
window shows no narrow contract defect and therefore does not justify a v1.1 change.

## EO eligibility rule

`configs/eo_eligibility_v1.yaml` defines the deterministic future rule. Eligibility
requires the named split, valid coordinate/date, archive coverage, candidates within
`[D-90,D)`, fixed S30 preference/L30 fallback, four distinct acquisitions separated
by at least five days, required six bands plus Fmask on a shared grid, and the frozen
QA thresholds. It never depends on `is_fire`, predictions, embeddings, or downstream
performance.

## Proposed matched Step 6 experiment

Design only; not run. On one frozen EO-eligible manifest, compare Model A (approved
tabular features → XGBoost), Model B (frozen 192-D Prithvi T4 embedding → XGBoost),
and Model C (their combination → XGBoost), with identical rows and identical primary
splits for A/B/C. Model D may be tabular-only on all leakage-safe rows to quantify the
EO-eligibility cost, but is not a direct representation comparator.

## Remaining blockers

1. Resolve the semantic mismatch between eight empty HTTP-200 grouped responses and
   the preserved 10,021 Step 4 per-row candidates without changing the grouped design.
2. Revalidate the grouped response before the checkpointed actual-Fmask run; do not
   restart or resample it.
3. Produce the proxy comparison, true availability/bias/reuse estimates, and timing
   distributions from completed rows.
4. Run the deterministic 32–64 row T4 embedding and reproducibility pilots.
5. Only then issue one final EO contract status and consider Step 6 approval.

## Files created/modified

Created or updated in this continuation:

- `artifacts/step5_rate_limit_blocker.json`
- `artifacts/step5_grouped_discovery_plan.json`
- `artifacts/step5_grouped_discovery_metrics.json`
- `artifacts/step5_grouped_discovery_validation.json`
- `artifacts/step5_grouped_cmr_probe_1.json`
- `artifacts/step5_grouped_cmr_probe_2.json`
- `artifacts/step5_cmr_group_cache/` (eight empty-response group checkpoints)
- `artifacts/step5_cmr_metadata_cache/` (480 invalidated empty row checkpoints)
- `artifacts/step5_grouped_rate_limit_blocker.json`
- `artifacts/step5_protected_window_benchmark.json`
- `configs/eo_eligibility_v1.yaml`
- `configs/step5_fmask_pilot.yaml`
- `reports/proxy_vs_fmask_analysis.md`
- `reports/step5_fmask_availability_bias.md`
- `reports/step5_authenticated_fmask_pilot.md`
- `scripts/analyze_step5_authenticated_results.py`
- `scripts/build_step5_grouped_metadata_cache.py`
- `scripts/run_step5_authenticated_pilot.py`
- `scripts/verify_step5_reproducibility.py`
- `src/prithvi/authenticated_hls.py`
- `src/prithvi/grouped_cmr.py`
- `src/prithvi/multitemporal.py`

Not created because of the hard stop: populated proxy/Fmask comparison data,
populated true-T4 availability, the candidate Fmask audit, selected-frame cache,
Step 5 embeddings, and retrieval/embedding reproducibility results.
