# Split distribution analysis

Audit date: 2026-08-15  
Dataset: `fire_dataset_v1.0.0.parquet`  
No classifier was trained.

## Method

Each protocol was compared on target, year, month, station group, latitude, longitude, `sea_distance`, NDVI, SoilMoisture, and representative lag-1 weather variables. Counts, means, standard deviations, quantiles, and missingness are exact. Categorical shift is total variation distance (TVD). Numeric shift uses standardized mean difference (SMD) from exact moments plus two-sample KS and Wasserstein distances on deterministic hash-ordered samples capped at 50,000 rows per split with seed `20260815`. The sampling affects only those two diagnostic distribution metrics, not manifests or summaries.

Environmental variables appear here for diagnostics even when `configs/feature_policy.yaml` marks their timing uncertain. A distribution summary is not approval to use a feature.

## Temporal reference benchmark

| Split | Years | Rows | Negative | Positive | Positive rate | Stations |
|---|---|---:|---:|---:|---:|---:|
| Train | 2013–2020 | 760,368 | 364,259 | 396,109 | 52.0944% | 26 |
| Validation | 2021 | 101,789 | 49,869 | 51,920 | 51.0075% | 25 |
| Test | 2022 | 72,428 | 53,165 | 19,263 | 26.5961% | 28 |

One duplicate positive is excluded from the original train count, explaining the one-row difference from the raw `ml_split` summary. The central challenge is the 2022 target shift: test-vs-train target TVD is 0.2550. Month TVD is 0.1970 and station TVD is 0.3019, so 2022 differs in sampling composition as well as label rate.

Test-vs-train numeric changes include average temperature 69.850 to 73.455 (SMD 0.296; KS 0.183), maximum temperature 81.317 to 85.164 (SMD 0.282), latitude 32.849 to 32.268 (SMD -0.240), longitude -5.996 to -6.612 (SMD -0.264), SoilMoisture 20.273 to 17.590 (SMD -0.214), and NDVI 2,651.20 to 2,513.53 (KS 0.152). These could represent climate/geographic change, source coverage, or altered control sampling; the table cannot distinguish them.

The reference benchmark is valuable for future-year drift but does not prevent the same weather-station groups appearing across partitions.

## Station-aware spatial holdout

| Split | Station groups | Rows | Negative | Positive | Positive rate |
|---|---:|---:|---:|---:|---:|
| Train | 23 | 563,643 | 281,838 | 281,805 | 49.9971% |
| Validation | 3 | 174,002 | 86,958 | 87,044 | 50.0247% |
| Test | 3 | 196,940 | 98,497 | 98,443 | 49.9863% |

Validation groups are `station_01`, `station_11`, and `station_25`; test groups are `station_07`, `station_08`, and `station_22`. Station TVD is 1.0 by construction, while target TVD is only 0.000276 for validation and 0.000108 for test. This deliberately isolates geographic/station transfer without class collapse.

The holdout is nevertheless a substantial covariate shift. Test longitude moves from -6.297 to -4.404 (SMD 0.796; KS 0.584) and NDVI from 2,676.34 to 1,858.04 (SMD -0.680; KS 0.339). Validation NDVI is 3,405.12 (SMD 0.422), while `sea_distance` falls from 153,970 to 88,786 (SMD -0.607; KS 0.324). Test dew point changes from 49.253 to 43.980 (SMD -0.399). These shifts are expected when entire station catchments are unseen, but they make the protocol a much stronger spatial-generalization test than a row-random split.

## Primary spatiotemporal benchmark

| Split | Time block | Observed groups | Rows | Negative | Positive | Positive rate |
|---|---|---:|---:|---:|---:|---:|
| Train | 2013–2020 | 20 | 476,978 | 260,419 | 216,559 | 45.4023% |
| Validation | 2021 | 3 | 16,043 | 8,052 | 7,991 | 49.8099% |
| Test | 2022 | 3 | 10,122 | 5,066 | 5,056 | 49.9506% |
| Excluded | Off-diagonal combinations + one duplicate | 28 | 431,443 | 193,756 | 237,687 | 55.0912% |

The design assigns 23 station groups to the training role, but only 20 occur during 2013–2020; `station_03`, `station_05`, and `station_06` occur only later. Validation groups are `station_07`, `station_17`, and `station_18`; test groups are `station_09`, `station_22`, and `station_24`. The excluded total contains 431,442 off-diagonal rows plus one duplicate; all remain in the manifest rather than being deleted or reassigned.

Year and station-group TVD are both 1.0 by construction. Test target TVD is 0.0455, much smaller than the reference temporal benchmark because the primary test conditions on three selected stations. This does **not** erase the raw 2022 prevalence shift; it defines a different evaluation population whose near balance results from the station-subset feasibility/imbalance objective. Results from the two protocols answer different questions and must be reported together.

The joint shift is strong:

| Feature | Train mean | Validation mean | Test mean | Largest notable SMD |
|---|---:|---:|---:|---:|
| Latitude | 32.497 | 32.529 | 34.092 | test 0.775 |
| Longitude | -6.646 | -6.071 | -5.422 | test 0.549 |
| `sea_distance` | 135,062 | 219,850 | 89,960 | validation 0.753 |
| NDVI | 2,769.83 | 2,502.53 | 2,885.74 | validation -0.174 |
| SoilMoisture | 20.545 | 19.417 | 18.731 | test -0.153 |
| Average temperature lag 1 | 70.331 | 68.855 | 75.480 | test 0.446 |
| Maximum temperature lag 1 | 80.640 | 82.790 | 90.421 | test 0.714 |
| Minimum temperature lag 1 | 58.082 | 54.900 | 63.630 | test 0.508 |
| Wind speed lag 1 | 7.421 | 5.732 | 6.338 | validation -0.537 |
| Dew point lag 1 | 49.832 | 40.784 | 57.490 | validation -0.658; test 0.633 |
| Precipitation lag 1 | 0.0153 | 0.0138 | 0.0129 | small mean shift |

Test month TVD is 0.3613, adding a substantial seasonal-composition change. The primary split is therefore a difficult joint generalization problem even though its evaluation classes are almost balanced.

## Interpretation

- The temporal reference measures future-year robustness under largely recurring station coverage and exposes the important 2022 label/sampling shift.
- The spatial holdout measures unseen-station transfer across all years with nearly identical class balance.
- The primary benchmark measures future-year and unseen-station transfer simultaneously. Its smaller evaluation sets and deliberate off-diagonal exclusions trade breadth for clean separation.
- None of the protocols estimates natural prevalence because controls are deliberately balanced and their provenance is unverified.
- Distribution differences must be reported, not normalized away using validation/test information. Any future preprocessing must be fitted on the relevant training partition only.

## Supporting artifacts

For each of `temporal_reference`, `spatial_holdout`, and `spatiotemporal_primary`, `artifacts/splits/distribution/` contains:

- `<protocol>_summary.csv`
- `<protocol>_numeric_summary.csv`
- `<protocol>_numeric_shift.csv`
- `<protocol>_categorical_distribution.csv`
- `<protocol>_categorical_shift.csv`
