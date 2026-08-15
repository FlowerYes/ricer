# Step 1 — Wildfire data audit

Audit date: 2026-08-15  
Project: `/home/rouardaouivm4677/wildfire-prithvi`  
Scope: data/problem/readiness audit only. No model was trained, no embeddings were extracted, no imagery or checkpoint was downloaded, and no source parquet was changed.

## Executive summary

The project currently contains one physical parquet file, `fire_dataset_v1.0.0.parquet`, with **934,586 rows**, **241 columns**, **10 row groups**, and a size of **183,291,264 bytes**. This is below the “more than 1 million records” stated in the task brief. The file is a DuckDB-produced consolidation and contains a `source_file` field naming 20 near-equal `part-000.parquet` through `part-019.parquet` source shards. Those shard labels contain both classes and the same temporal/geographic envelope; they do not represent years, regions, products, or train/test files. The current file should be queried as one logical dataset.

The only plausible target is `is_fire` (`int8`, values 0 and 1, no nulls). The dataset is best classified as **A-like: a binary wildfire-occurrence case-control dataset**, not severity/risk (B) and not FIRMS confidence (C). It contains 467,293 positive and 467,293 negative labels, exactly 50% each. However, the negatives cannot yet be certified as genuine “no wildfire occurred” observations because the project has no data dictionary, label-generation code, source catalogue, sensor observation window, or negative-sampling record. The exact 1:1 balance is strong evidence of deliberate control sampling rather than natural prevalence.

The candidate controls were not strictly date matched to positives: negatives cover 3,539 dates, positives 2,764; only 11 dates have equal class counts; daily class counts correlate only 0.035; and the largest daily class-count difference is 4,712. Every negative coordinate is unique, no coordinate occurs in both classes, and essentially every row has a unique point. The evidence is consistent with independently sampled background point/date controls, but the table alone cannot show whether candidate negatives were checked against all relevant fire observations. Therefore the data may support occurrence prediction after provenance validation, but it does **not yet support a research-grade claim of true wildfire occurrence prediction**.

The existing `ml_split` is a clean row-level temporal partition: 2013–2020 train, 2021 validation, and 2022 test. This is substantially better than a random row split, but it does not test spatial generalization. A blocked spatiotemporal evaluation is the strongest credible design because exact points almost never repeat, the 29 weather stations repeat heavily, and station-level positive rates range from 0% to 91.26%.

The parquet is **not Prithvi-ready**. It contains one scalar `NDVI` value per row plus point coordinates/dates, but no Blue, Green, Red, Narrow NIR, SWIR1, or SWIR2 raster values; no Sentinel/HLS scene/product IDs; no raster paths; and no embeddings. Coordinates and dates could seed a later imagery manifest, but imagery retrieval and an explicit pre-event compositing policy are prerequisites.

## Dataset inventory

| Property | Finding |
|---|---:|
| Physical parquet files | 1 |
| File | `fire_dataset_v1.0.0.parquet` |
| Size | 183,291,264 bytes (174.80 MiB) |
| Rows | 934,586 |
| Columns | 241 |
| Row groups | 10 |
| Parquet version | 1.0 |
| Writer | DuckDB v1.5.4, build `08e34c447b` |
| Parquet key/value metadata | None |
| SHA-256 after audit | `266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e` |

The complete per-file column and dtype listing is in `reports/dataset_inventory.md`; the machine-readable equivalent is `artifacts/dataset_inventory.csv`.

### Do the parquet files form one dataset?

There is only one physical parquet in the project, so there are no separate physical schemas to compare. Internally:

- `source_file` has 20 values, `part-000.parquet` through `part-019.parquet`.
- Parts 000–018 have 46,730 rows each; part 019 has 46,716.
- Each part is approximately 50/50 by `is_fire` (49.465%–50.535% positive).
- Every part spans approximately 2013–2022 and the same broad coordinate envelope.
- `ml_split` is row metadata, not a file-level partition.

This is consistent with 20 balanced source shards consolidated into one export. There is no evidence that the part names encode region, year, Sentinel scene, product type, or positive/negative separation. Query the physical parquet as one logical table; exclude `source_file` from predictors.

There is one repeated date/coordinate group: rows 378,492 and 413,391 are both positive on 2015-03-26 at (35.6883163, -5.4092388), in the same source shard and split. They match on 239/241 columns and differ only in `row_id` and slightly in `sea_distance` (9,319.708 versus 9,319.474). This is a likely duplicate event representation and should be grouped or resolved from provenance before evaluation.

## Schema

The complete 241-row audit is `artifacts/schema_audit.csv`. It contains dtype, category, exact null count, null percentage, exact or approximate cardinality, deterministic examples, leakage status, and notes for every column. DuckDB `approx_count_distinct` is used for high-cardinality fields and is explicitly identified in the notes; important low-cardinality and configured columns use exact counts. Approximate cardinalities are estimates and can exceed the physical row count.

| Category | Columns |
|---|---:|
| Meteorological | 187 |
| Spatial | 35 |
| Temporal | 8 |
| Data-quality metadata | 6 |
| Identifier/partition metadata | 3 |
| Earth observation/vegetation | 1 |
| Target/label | 1 |

Key fields are:

- Target: `is_fire`.
- Spatial: `latitude`, `longitude`, `sea_distance`, `station_lat`, `station_lon`, and 15 copies each of lagged station latitude/longitude.
- Temporal: `acq_date`, `year`, `month`, `day_of_week`, `day_of_year`, `season`, holiday/weekend indicators.
- Meteorological: 15-day lags of average/minimum/maximum temperature, precipitation, wind speed, maximum sustained wind, wind gust, dew point, fog, and thunder; one-to-three-year summaries and monthly means; `SoilMoisture`.
- EO/vegetation: scalar `NDVI` only.
- Metadata/QA: `row_id`, `ml_split`, `source_file`, missing/invalid/outlier flags.

No column provides humidity, NDWI, wind direction, elevation, geometry, grid/tile ID, named region/province, FIRMS confidence, brightness, brightness temperature, FRP, satellite/instrument ID, burned area, severity, Sentinel band, HLS band, product/scene ID, raster path, or embedding.

The table has no data dictionary, units, coordinate reference system, feature-generation version, label provenance, or source URLs. Based on values, `NDVI` appears scaled (`-765` to `8,432`) rather than in conventional -1 to 1 units, `SoilMoisture` ranges 0–99, and `sea_distance` ranges 0–553,629.94; these unit interpretations are inferences and must not be treated as documented facts.

### Missingness and QA

There are 123 fully complete columns and 118 with at least one null. Core fields (`row_id`, date, coordinates, target, NDVI, SoilMoisture, split, source, year, month) have no nulls.

The main missingness problem is wind gust:

- 15 daily `wind_gust_lag_*` fields are 86.93%–87.79% null.
- Annual wind-gust summaries are 61.52%–64.68% null.
- Annual monthly-mean wind-gust summaries are 35.80%–38.68% null.
- Daily precipitation lags are approximately 0.86%–1.17% null.
- Daily dew-point lags are 0.25%–2.01% null; most other weather lag families are below 0.7%.

No value was imputed. The original parquet remains unchanged.

Quality flags are also concerning:

| Flag | True | Rate |
|---|---:|---:|
| `missing_required_flag` | 0 | 0% |
| `invalid_label_flag` | 0 | 0% |
| `invalid_coordinate_flag` | 0 | 0% |
| `temperature_outlier_flag` | 68,191 | 7.296% |
| `precipitation_outlier_flag` | 748,170 | 80.054% |
| `soil_moisture_outlier_flag` | 19,385 | 2.074% |

An 80.05% precipitation-outlier rate is not credible as an ordinary rare-outlier indicator. Its definition, units, and thresholding code are a blocker; the flag must not be used as a predictor without reproducing it from training-only information.

## Target interpretation

`is_fire` is the sole target candidate:

- dtype: `int8`
- values: exactly 0 and 1
- nulls: 0
- invalid-label flags: 0
- count at 0: 467,293
- count at 1: 467,293

There is no risk score, severity class, confidence class, burned-area label, or other outcome. No FIRMS confidence/brightness/FRP fields exist, so the target cannot be C and cannot be tested against FIRMS metadata within this table. Nothing supports B. The most defensible classification is:

> **A-like binary wildfire occurrence prediction, represented as an intentionally balanced case-control table, with negative-label validity and forecast-time semantics still unverified.**

This is not merely a semantic caveat. If 0 means “not in the selected positive catalogue” rather than “no wildfire observed within a defined location/time window under adequate sensor coverage,” an occurrence model would learn catalogue membership or sampling design instead of wildfire probability.

## Positive/negative sample analysis

| Diagnostic | Negative (`0`) | Positive (`1`) |
|---|---:|---:|
| Rows | 467,293 | 467,293 |
| Overall rate | 50.000% | 50.000% |
| Unique coordinate pairs | 467,293 | 467,210 |
| Unique dates | 3,539 | 2,764 |

Additional facts:

- Coordinate pairs appearing in both classes: 0.
- Same date/coordinate groups containing both classes: 0.
- Dates with equal positive and negative counts: 11 of 3,539.
- Sum of absolute daily class-count differences: 407,508.
- Maximum daily class-count difference: 4,712.
- Correlation between daily positive and negative counts: 0.0351.
- The 20 internal source shards are each almost exactly balanced.

Inference from these facts: controls were deliberately sampled/balanced globally or per source shard, not strictly matched one-for-one by date. Their exact location-generation method is not recoverable from the parquet. They may be random locations, stratified background points, or points screened against a fire catalogue; none can be confirmed.

To certify true negatives, Step 2 prerequisites should include the positive fire source, negative candidate domain, spatial/temporal exclusion radius, observation window, sensor coverage and cloud-quality rules, treatment of neighboring fire pixels/events, and code or logs that generated `is_fire=0`. No negatives should be synthesized or relabeled before this is resolved.

## Geographic coverage

| Metric | Value |
|---|---:|
| Latitude minimum | 27.0749493 |
| Latitude maximum | 35.9152908 |
| Longitude minimum | -12.0442352 |
| Longitude maximum | -1.6565592 |
| Exact unique coordinate pairs | 934,503 |
| Coordinate pairs repeated | 83 |
| Maximum observations per exact coordinate | 2 |
| Duplicate date/coordinate groups | 1 |

The envelope is geographically consistent with Morocco and adjacent Western Sahara, but that is an inference from coordinates. No country, region, province, CRS, or geometry metadata is present. Coordinates look like longitude/latitude degrees, but EPSG:4326 is not declared.

The observations are high-precision points, not discernible regular grid cells, raster tiles, or scene centers. With 99.991% of rows at unique exact coordinate pairs, the table is not longitudinal at exact-point precision. It does repeat 29 weather-station coordinate pairs. All `lat_lag_1` through `lat_lag_15` equal `station_lat` on every row, and all corresponding longitude lags equal `station_lon`; these 30 columns are perfectly redundant, not historical moving coordinates.

Station row counts range from 183 to 116,164 and station-level positive rates from 0% to 91.26%. This can be a legitimate spatial risk signal, but it is also an easy shortcut and makes station/spatial blocking essential. A random split would reproduce the same stations on both sides.

No target-by-region artifact was generated because no meaningful named region/province field exists. A spatial grid or authoritative administrative join can be designed later, without modifying the source parquet.

## Temporal coverage

| Property | Finding |
|---|---|
| Earliest date | 2013-01-31 |
| Latest date | 2022-12-23 |
| Unique dates | 3,539 |
| Calendar years | 10 (2013–2022) |
| Missing calendar days within range | 75 across 10 gaps |
| Largest gaps | 16 days (2015-12-31–2016-01-15 and 2017-12-31–2018-01-15) |

| Year | Rows | Positive rate |
|---:|---:|---:|
| 2013 | 81,782 | 52.843% |
| 2014 | 85,330 | 50.543% |
| 2015 | 90,593 | 53.244% |
| 2016 | 98,154 | 52.963% |
| 2017 | 99,958 | 51.117% |
| 2018 | 86,708 | 48.512% |
| 2019 | 101,166 | 51.490% |
| 2020 | 116,678 | 55.104% |
| 2021 | 101,789 | 51.007% |
| 2022 | 72,428 | 26.596% |

The existing split is exactly temporal:

| Split | Years | Rows | Negative | Positive | Positive rate |
|---|---|---:|---:|---:|---:|
| Train | 2013–2020 | 760,369 | 364,259 | 396,110 | 52.094% |
| Validation | 2021 | 101,789 | 49,869 | 51,920 | 51.007% |
| Test | 2022 | 72,428 | 53,165 | 19,263 | 26.596% |

The 2022 prevalence shift is large and could reflect a real year, changed source coverage, changed control sampling, or label pipeline drift. It should be investigated, not normalized away. Monthly and gap details are in `records_by_month.csv` and `temporal_gaps.csv`.

## Sentinel/HLS availability

Available:

- One scalar `NDVI` value per tabular observation.
- Latitude/longitude and acquisition date that could be used to define a later imagery query.
- Year and day-of-year metadata relevant to TL Prithvi variants.

Not available:

- Raw or per-pixel spectral values.
- Blue/B02, Green/B03, Red/B04, Narrow NIR/B8A, SWIR1/B11, SWIR2/B12.
- Raster arrays or file paths.
- Sentinel-2 or HLS scene/product IDs.
- Acquisition footprints, cloud masks, quality masks, spatial resolution, or compositing metadata.
- Multi-date imagery stacks.
- Precomputed Prithvi or other EO embeddings.
- NDWI.

The scalar NDVI value cannot be inverted into the six spectral channels or a spatial image patch. The current table supports case locations/dates for a future retrieval manifest only. It does not contain the data needed to run Prithvi.

## Leakage risks

The full per-column decision is in `schema_audit.csv`. The highest-priority cases are:

| Field(s) | Why suspicious | Likely action | Evidence needed |
|---|---|---|---|
| `is_fire` | Outcome itself | Always exclude from predictors | None |
| `row_id` | Unique row identifier can memorize examples | Exclude | Confirm it has no domain meaning |
| `ml_split` | Encodes temporal partition membership | Exclude | None |
| `source_file` | Encodes shard/export construction | Exclude | Source-shard generation record |
| `invalid_label_flag` | Explicitly label-derived | Exclude | Label-QA recipe |
| Other QA/outlier flags | May use global/full-data thresholds; precipitation flag is true on 80.05% | Exclude or recompute within training partitions | Exact thresholding code and fitted scope |
| `NDVI` | Unlagged; could be same-day/post-fire, cloud/composite contaminated | Exclude until timing is proven pre-forecast | Source product, timestamp, composite window, masks, scale |
| `SoilMoisture` | Unlagged; availability at forecast cutoff unknown | Exclude until timing is proven | Source timestamp, unit, forecast cutoff |
| All weather `lag_*` | Names imply historical values, but off-by-one, ordering, and station grouping are unknown | Tentatively eligible only after provenance tests | Feature-generation SQL/code and cutoff tests |
| `*_last_N_year*` | Could accidentally include current/future periods or use full-data aggregations | Tentatively eligible only after provenance tests | Window boundaries and grouping code |
| 30 station coordinate lags | Perfect copies of `station_lat`/`station_lon`; severe redundancy and spatial shortcut | Drop redundant copies; evaluate base station coordinates under spatial holdout | Confirm equality in generation code and deployment station mapping |
| Point coordinates / `sea_distance` | Static and available, but the background/control geography differs strongly from fires | Keep only with blocked spatial evaluation and calibration analysis | Sampling frame and intended deployment domain |
| Duplicate positive pair | Same date/location and almost all values; event duplication can inflate row metrics | Group by event/cluster; do not allow related detections across splits | Event IDs or spatiotemporal clustering rule |

No FIRMS confidence, FRP, detected-fire brightness, burned area, or other obvious post-detection fire field is present. This removes one common leakage route but does not establish that NDVI, SoilMoisture, or engineered lag windows are pre-event.

Feature means also show substantial class separation that requires provenance checks: mean scaled NDVI is 1,962.14 for negatives versus 3,317.04 for positives; SoilMoisture is 17.57 versus 22.59; and `sea_distance` is 195,361.86 versus 86,173.20. These can be real ecology/geography, sampling-design artifacts, or contemporaneous leakage. Only a spatiotemporal test and feature-timestamp audit can distinguish them.

## Class imbalance

Overall class counts are exactly equal, so the dataset-level majority/minority ratio is **1.000:1**. This is almost certainly a constructed case-control prior, not the operational wildfire base rate. Probabilities trained on this sample would not be calibrated to real-world prevalence without a defensible sampling fraction and external calibration design.

Imbalance remains temporally heterogeneous. The temporal test set has 53,165 negatives and 19,263 positives, a 2.760:1 negative-to-positive ratio. Class weighting should not be chosen merely because the previous study used it; weighting and metrics must follow the deployment prevalence, sampling design, and temporal test distribution.

`target_distribution.csv`, `target_by_year.csv`, `target_by_split.csv`, and `target_by_source.csv` contain exact counts. `target_by_region.csv` is intentionally absent because there is no region field.

## Recommended evaluation design

No train/validation/test data were created in Step 1. Feasibility is:

- **Temporal split:** feasible now. The existing 2013–2020 / 2021 / 2022 split is auditable and should be preserved as a temporal baseline unless provenance shows it was used during feature generation or selection.
- **Spatial split:** feasible after defining geographic blocks from coordinates or joining authoritative regions. Exact-coordinate grouping is inadequate because nearly all points are unique; use sufficiently large grid cells, buffered blocks, and weather-station grouping.
- **Spatiotemporal split:** feasible after defining the spatial blocking rule. This is the strongest primary generalization test: future-year holdout plus unseen spatial blocks/stations, with event clusters kept together.
- **Leave-one-region-out:** not currently feasible because no region/province exists. Leave-one-weather-station-out is possible but tests station transfer, not administrative-region transfer.

Recommended benchmark hierarchy for a later step:

1. Primary: blocked spatiotemporal evaluation, including event/spatial buffers and station-aware grouping.
2. Secondary: the current future-year temporal split, reported separately.
3. Diagnostic: spatial/station holdout at a fixed historical period.

Random row splitting should not be the primary benchmark. Temporal correlation, dense geographic clustering, repeated stations, likely event clusters, and control-sampling design are plainly non-negligible.

## Compute/software environment

### System commands

| Check | Result |
|---|---|
| `python3 --version` | Python 3.12.3 |
| `nvidia-smi` | Success; NVIDIA-SMI 595.84, driver 595.84, reported CUDA compatibility 13.2 |
| GPU | NVIDIA GeForce RTX 5090, 32,607 MiB VRAM; 15 MiB used during audit |
| `nvcc --version` | Failed exactly: `/bin/bash: line 1: nvcc: command not found` |
| `free -h` | 31 GiB total RAM, 1.9 GiB used, 26 GiB free, 29 GiB available; no swap |
| `df -h` | Root `/dev/sda1`: 193 GiB total, 27 GiB used, 166 GiB available (14% used) |
| `lscpu` | x86_64; 12 online CPUs; Intel Core Ultra 9 285K; 1 thread/core; 48 MiB aggregate L2, 16 MiB L3; VT-x |

`nvidia-smi` working does not imply a CUDA toolkit is installed. No CUDA/driver reinstall was attempted.

### Requested Python packages in the base Python

All were initially absent: PyTorch, torchvision, transformers, huggingface_hub, rasterio, geopandas, pyarrow, polars, duckdb, xgboost, scikit-learn, and terratorch.

For this audit only, PyArrow 21.0.0 and DuckDB 1.5.4 were installed under the isolated temporary path `/tmp/wildfire_step1_deps`; the base Python and project were not modified. The audit script reports a clear dependency error when those packages are unavailable.

## Prithvi compatibility

### Facts from official documentation

The official IBM/NASA Hugging Face model card lists the current Prithvi-EO-2.0 family: tiny-TL (5M), 100M-TL, 300M, 300M-TL, 600M, and 600M-TL. The models were pretrained on NASA HLS V2 at 30 m using six channels in this exact order: **Blue, Green, Red, Narrow NIR, SWIR1, SWIR2**. The official inference description expects same-location GeoTIFF images in chronological order and reflectance units. TL variants additionally use center latitude/longitude and acquisition year/day-of-year. See the [official Prithvi-EO-2.0 model card](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M) and [official 300M-TL checkpoint](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL).

On 2026-08-15, a header-only request from the VM to the official 300M Hugging Face page returned HTTP 200 in 0.762 seconds. Network access is available. No checkpoint was downloaded.

### Recommendations (not model-card facts)

If and only if pre-event HLS/Sentinel imagery becomes available, `Prithvi-EO-2.0-300M-TL` is the natural main representation candidate because this dataset has location and temporal metadata. The official tiny-TL or 100M-TL variants are lower-cost pipeline-validation candidates. The 600M variants can remain a later capacity comparison; the RTX 5090 has substantial VRAM, but feasible batch/tile/time dimensions must be measured rather than assumed.

Current compatibility verdict: **blocked by missing imagery, not by network or GPU availability**. The scalar NDVI value is insufficient to construct Prithvi inputs.

## Comparison with previous baseline methodology

| Prior issue/method | New-dataset status |
|---|---|
| Small sample | Substantially improved: 934,586 rows, though fewer than the stated >1M |
| Heavy global class imbalance | Numerically removed by exact 1:1 balancing, but likely via case-control sampling; natural prevalence is not represented and 2022 remains 26.6% positive |
| Event-only data | Apparently improved because 467,293 rows are labeled 0; not scientifically resolved until true-negative provenance is supplied |
| Meteorological variables | Expanded substantially with daily lags and multi-year summaries; timestamps/units/generation need validation |
| NDVI | Present as one scaled scalar; timing and scale undocumented |
| Soil moisture | Present as one scalar; timing and unit undocumented |
| NDWI | Absent |
| Wind direction | Absent |
| XGBoost | Not evaluated or trained in Step 1 |
| Class-sensitive weighting | Not applied; should follow deployment prevalence and evaluation design, not tradition |
| Earth-observation representation | Not solved: no six-band raster inputs or scene links for Prithvi |

The new dataset clearly solves sample-size scarcity. It may solve the event-only limitation, but only after candidate negatives are validated. It replaces observed imbalance with a balanced experimental sample; that helps optimization but creates a calibration/sampling-prior issue rather than demonstrating real operational balance.

## Blockers

1. No label/negative-generation provenance; `is_fire=0` cannot yet be certified as true absence.
2. No positive-source documentation (for example FIRMS product, confidence threshold, deduplication/event definition).
3. No forecast horizon or feature availability timestamp; unlagged NDVI/SoilMoisture and engineered windows are unresolved leakage risks.
4. No raw HLS/Sentinel bands, scene IDs, raster paths, or quality masks; Prithvi input construction is impossible from this parquet alone.
5. No CRS, units, data dictionary, region/province, or administrative/geospatial join.
6. No event ID; neighboring detections from one fire cannot be reliably grouped.
7. Thirty exactly redundant station-coordinate lag columns and extreme station target-rate variation create shortcut risk.
8. Precipitation QA flags 80.05% of rows as outliers; the definition may be wrong or use incompatible units.
9. Wind-gust features are too sparse for unqualified use (up to 87.79% null).
10. Base Python lacks every requested geospatial/ML package; `nvcc` is absent even though the driver/GPU work.
11. The 2022 target-rate shift requires source/sampling-drift investigation.

## Recommended Step 2

Before any model or embedding work:

1. Obtain or reconstruct a signed data dictionary and end-to-end ETL lineage for positives, controls, lag windows, NDVI, SoilMoisture, units, and QA flags.
2. Formally define the prediction unit and forecast cutoff: location/area, target window, lead time, and observation-availability rules.
3. Validate candidate negatives against the complete fire-observation source under documented space/time exclusion and sensor-coverage rules; preserve the existing parquet and write any adjudication separately.
4. Define event clusters and geographic blocks, then specify a station-aware spatiotemporal evaluation protocol. Do not materialize splits until the rules are reviewed.
5. Add an authoritative CRS/region mapping or a documented spatial grid derived in a separate artifact.
6. Specify an imagery manifest design using pre-event HLS/Sentinel observations and the six Prithvi bands, including cloud/quality masks, compositing, patch extent, and lead-time constraints. Do not retrieve imagery until approved.
7. Create a pinned isolated environment suitable for PyArrow/DuckDB and, later, PyTorch/TerraTorch; test CUDA compatibility without changing the working driver.
8. Only after these gates are satisfied, compare a leakage-controlled tabular baseline with and without frozen Prithvi representations.

## Files created

Requested directories were created without moving the source parquet:

`configs/`, `reports/`, `scripts/`, `src/`, `src/data/`, `src/features/`, `src/prithvi/`, `src/models/`, `src/evaluation/`, `tests/`, `artifacts/`.

Files created:

- `scripts/audit_dataset.py`
- `reports/dataset_inventory.md`
- `reports/step1_data_audit.md`
- `artifacts/dataset_inventory.csv`
- `artifacts/schema_audit.csv`
- `artifacts/records_by_year.csv`
- `artifacts/records_by_month.csv`
- `artifacts/temporal_gaps.csv`
- `artifacts/target_distribution.csv`
- `artifacts/target_by_year.csv`
- `artifacts/target_by_split.csv`
- `artifacts/target_by_source.csv`
- `artifacts/spatial_summary.csv`
- `artifacts/negative_sample_diagnostics.csv`
- `artifacts/data_quality_flags.csv`
- `artifacts/prithvi_band_availability.csv`

`artifacts/target_by_region.csv` was not created because no defensible region/province column exists. The source `fire_dataset_v1.0.0.parquet` remains at its original path, size, and name; it was never written, renamed, moved, deleted, replaced, imputed, or relabeled.
