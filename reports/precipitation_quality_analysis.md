# Precipitation quality analysis

Audit date: 2026-08-15  
Dataset: `fire_dataset_v1.0.0.parquet`  
Source SHA-256: `266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`

## Finding

`precipitation_outlier_flag` is true on **748,170 of 934,586 rows (80.0536%)**. No flag-generation code, threshold, units, raw precipitation field, or parquet metadata was found. This rate and its behavior are inconsistent with an ordinary rare-outlier flag, so it cannot presently be used to decide whether a record or precipitation value is bad.

## Class, year, and station structure

| Target | Rows | Flagged | Flag rate |
|---:|---:|---:|---:|
| Background/control (`0`) | 467,293 | 381,690 | 81.6811% |
| Fire (`1`) | 467,293 | 366,480 | 78.4262% |

The 3.255 percentage-point class difference means the flag is not independent of the outcome/sampling construction. The rate also varies materially over time: it is lowest in 2022 at 62.0313%, 73.3773% in 2021, and highest in 2018 at 87.8454% and 2020 at 87.6721%.

Station rates range from 54.4502% (`station_24`) to 100% (`station_06`, `station_21`, and `station_23`). Even among larger groups the structure is pronounced—for example, `station_24` has 33,864 rows at 54.4502%, whereas `station_18` has 16,461 rows at 98.7364%. The flag therefore encodes temporal/geographic or source-pipeline structure in addition to any possible value-quality meaning.

## Relationship to available lagged precipitation

The 15 available daily precipitation-lag columns were summarized without modifying or imputing them.

| Flag | Rows | Median 15-lag maximum | P90 | P99 | Maximum | Mean 15-lag sum |
|---|---:|---:|---:|---:|---:|---:|
| False | 186,416 | 0 | 0 | 0 | 0 | 0 |
| True | 748,170 | 0.04 | 0.63 | 2.13 | 11.77 | 0.3805 |

Every unflagged row has zero across all observed values in the available 15-lag precipitation window. Flagged rows include both zero-window and wet-window cases: their minimum 15-lag maximum is 0, while their maximum is 11.77. Thus the flag is strongly associated with the presence of nonzero lagged precipitation, but it is not a reproducible simple rule such as “any positive lag,” nor does the table establish that nonzero precipitation is erroneous.

The most plausible explanations are that the flag was calculated against an omitted current/raw precipitation field, that zero-inflated precipitation was passed through an overly aggressive generic threshold, or that it represents a condition other than conventional outlier detection. These are hypotheses, not recovered provenance.

## Decision

**Treat `precipitation_outlier_flag` as diagnostic only. Do not delete flagged rows, relabel them, or use the flag as a predictor. Retain the source precipitation values unchanged.**

The lagged precipitation variables remain in `UNCERTAIN_TIMING`, not because this flag proves they are invalid, but because their forecast-time anchoring and units are undocumented. They must not enter the primary benchmark until the ETL/source documentation proves that the values were available by `t_predict`.

Future repair should be a separate, versioned preprocessing decision after recovering the raw precipitation source, units, accumulation interval, missing-value conventions, and exact flag rule. That work should reproduce the flag and compare it to physically defensible station/product thresholds before any exclusion or imputation is considered.

## Supporting artifacts

- `artifacts/quality/precipitation/by_class.csv`
- `artifacts/quality/precipitation/by_year.csv`
- `artifacts/quality/precipitation/by_station.csv`
- `artifacts/quality/precipitation/flag_value_diagnostics.csv`
