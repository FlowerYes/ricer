# Step 2 — Prediction-time data contract and leakage-safe splits

Completion date: 2026-08-15  
Project: `/home/rouardaouivm4677/wildfire-prithvi`  
Scope: prediction contract, negative-control investigation, feature policy, split manifests, quality diagnostics, and EO preparation only. No model was trained, no imagery was downloaded, and the source parquet was not modified.

## Executive summary

The immutable source remains **934,586 rows × 241 columns** with SHA-256 `266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`. A stable `source_row_id` was defined as DuckDB's zero-based physical parquet row index. It spans 0–934,585, is unique on every row, and equals the existing `row_id` on all 934,586 records. Its validity is explicitly tied to this exact immutable file hash.

The defensible task is not calibrated wildfire probability. It is **binary fire-vs-background classification: whether a sampled geographic point-date carries `is_fire=1` rather than an unverified sampled-control label**. Negative provenance is classified **PLAUSIBLE BUT UNVERIFIED**.

The provisional forecast is next-day classification: predict immediately before target day D using information available by the end of D-1, for a target window covering calendar day D. This is the strongest plausible horizon, but it is not yet operationally cleared: timezone/event time are absent and no generation record proves that `lag_1` means D-1. Consequently, only 7 calendar and 3 static spatial fields are approved. The 170 environmental/EO variables remain timing-uncertain.

Three deterministic manifests were created:

- the original 2013–2020 / 2021 / 2022 temporal split as a reference;
- a station-disjoint spatial holdout;
- a primary joint spatiotemporal benchmark with older training years and mutually unseen validation/test station groups.

All manifests carry every source ID exactly once and express exclusions rather than deleting source rows. Eighteen automated integrity tests pass.

## Prediction task definition

### Event

The observed label asks whether a sampled point-date is labeled fire (`is_fire=1`) or sampled background/control (`is_fire=0`). The positive catalogue/detection semantics and the negative absence definition are unresolved. It is therefore not justified to phrase the event as “a wildfire truly occurs” or to interpret the target as natural incidence.

### Spatial unit

The natural row unit is a **high-precision geographic sampling point associated with one of 29 weather stations**. It is not the weather station itself: 934,503 exact point coordinates exist across 934,586 rows, while station coordinates repeat heavily. No grid cell, footprint, CRS, named region, or event geometry is declared. Station is the most defensible blocking/grouping unit because weather covariates and severe class-rate structure repeat by station.

### Temporal unit

The row unit is a **calendar date** from `acq_date`. Time of day, timezone, acquisition time, and within-day fire-event time are absent.

## Prediction cutoff / forecast horizon

The provisional contract is:

- `t_predict`: immediately before the start of target calendar day D, operationally the end of D-1; timezone unresolved.
- `t_target`: calendar day D, provisionally `[start(D), start(D+1))`.
- horizon: provisional next-day D-1 → D classification.

Same-day nowcasting is not defensible because neither event time nor same-day feature availability is recorded. A multi-day forecast is unsupported by a verified target/feature alignment.

The 15-lag sequences are internally coherent. For each of average temperature, maximum temperature, minimum temperature, precipitation, wind speed, maximum sustained wind, wind gust, dew point, fog, and thunder, comparison of lag `k` on one station-day to lag `k+1` on the next station-day produced **829,766 matches and 0 mismatches**. This shows ordered history, but cannot prove whether `lag_1` is D-1, D, or another source convention. Dynamic environmental features remain excluded until that anchor is documented.

## Negative-control provenance findings

No generation script, notebook, README/data dictionary, fire-catalogue reference, negative-sampling log, exclusion rule, or useful parquet metadata was found in the project or plausibly related research paths.

The controls are not date- or point-paired: 3,539 dates contain negatives versus 2,764 containing positives; 775 dates are negative-only; only 11 dates have equal class counts; daily counts correlate 0.0351; and no coordinate is shared across classes. Twenty-seven of 29 stations contain both classes, but station rates range from 0% to 91.2596%. This is compatible with independently sampled background controls but does not establish observed absence.

There are no exact cross-class date-coordinate collisions. The proximity screen finds 36 negatives within 1 km of a positive on the same day, 445 within 5 km, and 1,693 within 10 km; within ±1 day these counts are 74, 1,107, and 3,999. They are reported as diagnostic candidates and were not relabeled or removed.

Classification: **PLAUSIBLE BUT UNVERIFIED**. Detailed evidence is in `reports/negative_control_validation.md`.

## Feature availability analysis

`artifacts/feature_availability.csv` contains one row per source feature with category, time variability, pre-prediction knowledge, availability status, evidence, recommended use, notes, and policy group.

- Calendar variables are known from the declared target date before D begins.
- Latitude, longitude, and `sea_distance` are static, though CRS and units remain unresolved.
- All weather lags/summaries, NDVI, and SoilMoisture lack source/acquisition/compositing timestamps or a verified lag anchor.
- Humidity and solar-radiation fields are absent; there are no same-day fields with documented acquisition cutoffs.
- QA, source, partition, station, date, and row identifiers are not predictors.

Unknown timing was not guessed. A variable's environmental meaning alone was not treated as evidence of forecast-time availability.

## Feature inclusion/exclusion policy

Every one of the 241 source columns appears exactly once in `configs/feature_policy.yaml`.

| Policy group | Count | Decision |
|---|---:|---|
| `ALLOWED_DYNAMIC` | 7 | Calendar fields: holiday, day-of-week/year, weekend, year, month, season |
| `ALLOWED_STATIC` | 3 | Latitude, longitude, `sea_distance`; primary use only with spatially blocked evaluation |
| `EXCLUDED_LEAKAGE` | 2 | `is_fire` and target-derived `invalid_label_flag` |
| `EXCLUDED_REDUNDANT` | 30 | Fifteen station-latitude and fifteen station-longitude lag copies |
| `EXCLUDED_MISSINGNESS` | 18 | Fifteen daily and three annual wind-gust fields with >50% missingness |
| `UNCERTAIN_TIMING` | 170 | Weather, NDVI, SoilMoisture, and unresolved summaries |
| `DIAGNOSTIC_ONLY` | 11 | IDs, date/station/source/split metadata, and QA flags |

Only `ALLOWED_DYNAMIC` and `ALLOWED_STATIC` may enter a primary predictor matrix under the current contract. This intentionally leaves a scientifically weak tabular feature set until environmental timing provenance is recovered.

## Precipitation quality findings

The precipitation flag is true for **748,170 rows (80.0536%)**: 81.6811% of controls and 78.4262% of positives. Rates range from 62.0313% in 2022 to 87.8454% in 2018, and from 54.4502% to 100% by station.

All 186,416 unflagged rows have zero across their observed 15 daily precipitation lags. Flagged rows include zero and nonzero windows; their median 15-lag maximum is 0.04, P99 is 2.13, and maximum is 11.77. The rule cannot be reconstructed from available lags, and no threshold/source code or units exist.

Decision: retain source values unchanged, treat `precipitation_outlier_flag` as diagnostic only, do not remove 80% of rows, and keep precipitation predictors timing-uncertain. See `reports/precipitation_quality_analysis.md`.

## Missingness decisions

The primary exclusion threshold is overall missingness >50%: when most values are absent, primary results would be dominated by missing-data handling. Features at 20%–50% are secondary-ablation candidates only after timing is resolved. This rule and rationale are encoded in the policy.

- Daily `wind_gust_lag_1`–`lag_15`: 86.9289%–87.7936% missing; excluded.
- Annual `wind_gust_last_1_year`–`last_3_year`: 61.5187%–64.6846% missing; excluded.
- Annual monthly-mean wind gust: 35.7979%–38.6808% missing; secondary ablation only and still timing-uncertain.

Missingness is structured. For `wind_gust_lag_1`, controls are 84.9638% missing and positives 88.8939%; yearly rates span 80.1616%–92.5949%; station rates span 4.4747%–100%. Monthly-mean fields vary by roughly 19 percentage points across years and up to 100 points across stations. No values were imputed. Full class/year/station tables are under `artifacts/missingness/`.

## Duplicate handling

`source_row_id` 378,492 and 413,391 are positive records for 2015-03-26 at the same point (35.6883163, -5.4092388), source shard, and split. They match on 239/241 columns, differing only in `row_id` and slightly in `sea_distance` (9,319.708 versus 9,319.474). This is best treated as duplicate representation for evaluation.

The deterministic policy retains the minimum ID, **378,492**, and marks **413,391** `excluded` with reason `duplicate_of_378492` in every manifest. The parquet was not changed.

## Temporal reference split

| Split | Years | Rows | Negative | Positive | Positive rate | Stations |
|---|---|---:|---:|---:|---:|---:|
| Train | 2013–2020 | 760,368 | 364,259 | 396,109 | 52.0944% | 26 |
| Validation | 2021 | 101,789 | 49,869 | 51,920 | 51.0075% | 25 |
| Test | 2022 | 72,428 | 53,165 | 19,263 | **26.5961%** | 28 |
| Excluded duplicate | 2015 | 1 | 0 | 1 | — | 1 |

Geographic coverage remains broad in every included split. Train spans latitude 27.0794–35.9153 and longitude -12.0442 to -1.6566; validation spans 27.0749–35.9006 and -12.0403 to -1.6778; test spans 27.0818–35.9073 and -12.0392 to -1.6682.

The exact 2022 test rate is 26.596068%, a major distribution shift rather than an error to rebalance away. This benchmark preserves the existing temporal design and answers future-year generalization, but stations recur across splits.

## Spatial holdout split

Station is used as the grouping unit because its coordinates and weather context repeat and its label rates differ sharply. Whole groups are assigned to only one split.

The deterministic selection examines exact station/year/class counts. Starting at three evaluation groups, it chooses the minimum group count with at least 5,000 rows per class, then minimizes class imbalance, then total rows, with lexical station IDs as the final tie-break. The 5,000-per-class floor protects evaluation usefulness; the three-group floor prevents a single station from defining an evaluation partition. No random split assignment is used.

| Split | Groups | Rows | Negative | Positive | Positive rate |
|---|---:|---:|---:|---:|---:|
| Train | 23 | 563,643 | 281,838 | 281,805 | 49.9971% |
| Validation | 3 | 174,002 | 86,958 | 87,044 | 50.0247% |
| Test | 3 | 196,940 | 98,497 | 98,443 | 49.9863% |
| Excluded duplicate | 1 | 1 | 0 | 1 | — |

Validation groups are `station_01`, `station_11`, and `station_25`; test groups are `station_07`, `station_08`, and `station_22`. Train/validation/test group intersections are empty.

## Primary spatiotemporal split

The primary protocol combines future time and unseen stations:

- train: 2013–2020 and training-role groups;
- validation: 2021 and `station_07`, `station_17`, `station_18`;
- test: 2022 and `station_09`, `station_22`, `station_24`;
- all off-diagonal year/group combinations: excluded, not reassigned.

The same deterministic subset objective and ≥5,000-per-class floor are applied separately to 2021 validation and 2022 test. The remaining 23 groups receive the training role, though only 20 of them occur during 2013–2020; three are later-only.

| Split | Years | Observed groups | Rows | Negative | Positive | Positive rate |
|---|---|---:|---:|---:|---:|---:|
| Train | 2013–2020 | 20 | 476,978 | 260,419 | 216,559 | 45.4023% |
| Validation | 2021 | 3 | 16,043 | 8,052 | 7,991 | 49.8099% |
| Test | 2022 | 3 | 10,122 | 5,066 | 5,056 | 49.9506% |
| Excluded (off-diagonal + duplicate) | 2013–2022 | 28 | 431,443 | 193,756 | 237,687 | 55.0912% |

All 934,586 IDs remain represented in the manifest. The excluded total comprises 431,442 off-diagonal rows plus the one duplicate. Keeping them in the manifest preserves auditability and avoids contaminating clean temporal/station blocks. The test has only 10,122 rows but exceeds the class floor and contains three full unseen groups; this is statistically useful without inventing percentages.

## Distribution shift analysis

The reference temporal test exposes the strongest target shift: positive rate falls from 52.0944% to 26.5961% (target TVD 0.2550), with month TVD 0.1970 and station TVD 0.3019. Average-temperature lag 1 increases from 69.850 to 73.455 (SMD 0.296), and SoilMoisture falls from 20.273 to 17.590 (SMD -0.214).

The spatial protocol has near-identical target rates but intentionally disjoint stations (station TVD 1.0). Test longitude shifts from -6.297 to -4.404 (SMD 0.796; KS 0.584) and NDVI from 2,676.34 to 1,858.04 (SMD -0.680).

The primary protocol has both year and station TVD 1.0. Test latitude shifts from 32.497 to 34.092 (SMD 0.775), maximum-temperature lag 1 from 80.640 to 90.421 (SMD 0.714), and dew point from 49.832 to 57.490 (SMD 0.633); test month TVD is 0.3613. Its approximately balanced test labels reflect selection of three feasible station groups, not the full 2022 population, so both primary and temporal-reference results must eventually be reported.

Exact summaries and deterministic KS/Wasserstein diagnostics are under `artifacts/splits/distribution/`; interpretation is in `reports/split_distribution_analysis.md`.

## Split integrity tests

`tests/test_step2_contracts.py` contains 18 tests. Command:

```text
.venv/bin/pytest -q tests/test_step2_contracts.py
```

Result: **18 passed in 0.64s**.

The suite verifies:

- exact source SHA, row count, physical row range, and equality to existing `row_id`;
- 934,586 unique IDs in each manifest and exact source target/year agreement;
- correct temporal ordering;
- disjoint spatial groups for spatial and primary protocols;
- no exact date-coordinate event proxy crossing included splits;
- duplicate retention/exclusion and exclusion-reason consistency;
- complete, non-overlapping assignment of all 241 features;
- 16–32-row, diverse, primary-training-only EO sample.

No explicit event ID exists, so event integrity is tested using the strongest source-supported proxy—exact date plus point coordinate. Wider fire-complex overlap remains scientifically unresolved.

## EO/Prithvi preparation policy

`configs/eo_sampling_policy.yaml` defines Step 3 preparation without querying or downloading imagery:

- center: `latitude`, `longitude`; CRS unresolved;
- target date: `acq_date`;
- post-event imagery: forbidden;
- provisional latest acquisition: D-1 or earlier, with both acquisition and processing availability no later than `t_predict`;
- pre-event lookback: unresolved pending timing and scene-availability analysis;
- preferred product: NASA HLS V2 at 30 m; Sentinel-2 L2A only under documented harmonization;
- six Prithvi bands in order: Blue/B02, Green/B03, Red/B04, Narrow NIR/B8A, SWIR1/B11, SWIR2/B12;
- cloud/shadow/snow/fill rejection and usable-pixel reporting required;
- missing imagery receives a reason code; no post-cutoff substitution or silent lookback widening.

`artifacts/prithvi_smoke_sample.csv` contains **24 primary-training rows**: 12 per class, all four seasons, all training years 2013–2020, and 14 station groups. It contains only source IDs and imagery-location fields. No test row is used, and no imagery was downloaded.

## Remaining scientific uncertainties

- negative-sampling design and valid absence definition;
- positive fire catalogue/detection semantics and event geometry;
- timezone and within-day prediction/event timestamp;
- verified meaning of `lag_1` relative to D;
- source/acquisition/compositing timing for NDVI and SoilMoisture;
- weather source, units, aggregation window, and publication latency;
- precipitation flag definition and raw field used to calculate it;
- coordinate CRS, row footprint, `sea_distance` units, and relationship between station and sampled point;
- EO lookback window and pre-cutoff scene/processing availability;
- event grouping beyond exact date-coordinate identity;
- whether the three-group/5,000-per-class evaluation constraint needs sensitivity analysis after provenance recovery.

## Recommended Step 3

Do not begin modeling yet. First recover or recreate versioned provenance for positive labels, sampled controls, and lag generation. Then use only the 24-row training smoke sample to measure pre-cutoff HLS/Sentinel availability, cloud quality, and candidate lookback windows. Finalize timezone, EO footprint, lookback, missing-imagery policy, and feature timing before any large imagery retrieval or predictor benchmark. Keep validation/test imagery untouched during development.

## Files created/modified

### Reproducibility and code

- `requirements.txt`
- `requirements-lock.txt`
- `scripts/build_step2_contracts.py`
- `tests/test_step2_contracts.py`

### Contracts

- `configs/research_contract.yaml`
- `configs/feature_policy.yaml`
- `configs/eo_sampling_policy.yaml`

### Core derived artifacts

- `artifacts/source_row_id_validation.csv`
- `artifacts/feature_availability.csv`
- `artifacts/feature_lag_consistency.csv`
- `artifacts/station_groups.csv`
- `artifacts/prithvi_smoke_sample.csv`
- `artifacts/negative_controls/` (6 CSVs)
- `artifacts/quality/precipitation/` (4 CSVs)
- `artifacts/missingness/` (4 CSVs)
- `artifacts/splits/temporal_reference.csv`
- `artifacts/splits/spatial_holdout.csv`
- `artifacts/splits/spatiotemporal_primary.csv`
- `artifacts/splits/station_assignments.csv`
- `artifacts/splits/split_design.yaml`
- `artifacts/splits/distribution/` (15 CSVs)

### Reports

- `reports/negative_control_validation.md`
- `reports/precipitation_quality_analysis.md`
- `reports/split_distribution_analysis.md`
- `reports/step2_data_contract_and_splits.md`

The source parquet and all Step 1 artifacts/reports were left unchanged.
