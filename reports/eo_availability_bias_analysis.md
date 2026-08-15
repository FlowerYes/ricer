# EO availability bias analysis

## Scope and interpretation

This analysis uses only 1,002 rows from the primary TRAIN partition. Selection is one
deterministic hash-minimum row per `(year, is_fire, season, spatial_group)` stratum,
covering 2013–2020, both labels, all four seasons, 20 spatial groups, and sixteen
2°×2° geographic cells. No validation/test catalog query or imagery was used.

NASA CMR metadata search is public, but protected historical Fmask COGs require an
Earthdata Login that was not configured on the VM. Consequently, `valid_candidates`
in this artifact means required assets are present and granule-level
`eo:cloud_cover <= 10%`; it is a catalog proxy, not the frozen sample-local Fmask
criterion. Every row is explicitly marked with this QA method. The proxy is appropriate
for archive/engineering estimation but cannot certify final usable-chip rates.

## Overall results

| Outcome | Rows | Rate |
|---|---:|---:|
| Four spaced proxy frames available | 685 | 68.36% |
| Some proxy frames, but fewer than four after spacing | 260 | 25.95% |
| Candidates but no clear/complete proxy candidate | 24 | 2.40% |
| Archive unavailable or no catalog imagery | 33 | 3.29% |
| Persistent catalog error | 0 | 0.00% |

The median nearest clear-proxy frame is 7 days before D. Median clear-proxy timestamp
count within the 90-day window is 7. The result shows that T4 is feasible for a
majority—but not all—training strata and that a complete-case EO cohort would be a
selected subset of the training data.

## Target class

| `is_fire` | Rows | T4 proxy success | QA-proxy rejection | No imagery | Insufficient frames | Median nearest days | Median usable timestamps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 572 | 66.78% | 2.62% | 3.32% | 27.27% | 7 | 6 |
| 1 | 430 | 70.47% | 2.09% | 3.26% | 24.19% | 7 | 7 |

The 3.68 percentage-point success difference is small relative to the year effect but
is still a potential selection mechanism. It is not evidence about embedding quality
or wildfire predictability, and thresholds were not changed by class.

## Year

| Year | Rows | T4 proxy success | QA-proxy rejection | No imagery | Insufficient frames | Median nearest days | Median timestamps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2013 | 129 | 23.26% | 7.75% | 25.58% | 43.41% | 14.5 | 1 |
| 2014 | 130 | 36.92% | 3.08% | 0.00% | 60.00% | 15.5 | 3 |
| 2015 | 118 | 37.29% | 8.47% | 0.00% | 54.24% | 16.0 | 3 |
| 2016 | 119 | 78.99% | 0.00% | 0.00% | 21.01% | 10.0 | 7 |
| 2017 | 126 | 88.10% | 0.00% | 0.00% | 11.90% | 5.0 | 9 |
| 2018 | 120 | 90.00% | 0.00% | 0.00% | 10.00% | 4.5 | 12 |
| 2019 | 125 | 98.40% | 0.00% | 0.00% | 1.60% | 5.0 | 14 |
| 2020 | 135 | 94.07% | 0.00% | 0.00% | 5.93% | 4.0 | 12 |

Year is the dominant availability axis. Median S30 candidate count is zero through
2015 in this stratified sample; median L30 counts are 5–10. From 2016 onward S30 adds
substantial cadence. The early-era T4 complete-case cohort would therefore be much
smaller and systematically different from 2018–2020.

## Season

| Season | Rows | T4 proxy success | QA-proxy rejection | No imagery | Insufficient frames | Median nearest days |
|---|---:|---:|---:|---:|---:|---:|
| Autumn | 254 | 76.38% | 0.79% | 0.00% | 22.83% | 7 |
| Spring | 247 | 59.11% | 3.24% | 7.29% | 30.36% | 8 |
| Summer | 253 | 71.54% | 2.77% | 0.00% | 25.69% | 5 |
| Winter | 248 | 66.13% | 2.82% | 6.05% | 25.00% | 9 |

Spring's lower result partly reflects the April 2013 L30 archive start; winter also
contains early targets whose lookback extends before archive coverage. Season and year
must therefore be audited jointly when an EO cohort is built.

## Spatial group

Spatial-group success ranges from 25.00% (`station_23`, 12 sampled strata) to 96.67%
(`station_01`, 30 strata). Examples at the low end are `station_13` 37.50%,
`station_16` 46.77%, and `station_00` 48.78%. Examples at the high end are
`station_10` 82.76% and `station_01` 96.67%.

These rates combine spatial, seasonal, and temporal composition. Small station sample
counts make the extremes noisy; they are screening signals, not stable population
estimates. Still, excluding unavailable EO rows without station-aware reporting could
change the already difficult spatiotemporal benchmark.

## Geographic area

Sixteen deterministic 2°×2° cells were represented. Among cells with material sample
sizes, success ranged from 46.30% in `lat_+28_+30__lon_-12_-10` (54 rows) to 93.10%
in `lat_+28_+30__lon_-10_-08` (29 rows). The largest cells were
`lat_+34_+36__lon_-06_-04` (231 rows, 64.07%) and
`lat_+32_+34__lon_-08_-06` (206 rows, 63.11%). Cells with only one or seven rows
are not interpreted despite nominal 100% rates.

## Bias implications

1. A T4 HLS cohort is not missing completely at random. Historical sensor availability
   is the primary mechanism, followed by cadence/quality and spatial-seasonal effects.
2. The L30 fallback is necessary if the scientific scope includes 2013–2015; an S30-only
   policy would erase those years by construction.
3. A missingness flag and the complete availability manifest must be retained for
   descriptive audits, but unavailable embeddings must not be imputed or fabricated.
4. Thresholds must remain identical by label, year, season, and station.
5. Any future comparison of tabular versus EO-enhanced models must use the same
   availability-defined cohort or report the cohort change explicitly.
6. Validation and test availability must be measured only after the EO contract is
   frozen; those measurements must not be used to retune the contract.

## Limitations

- Granule cloud cover is a tile-level proxy and can disagree with local Fmask.
- The one-per-stratum sample intentionally over-represents rare strata and is not a
  row-weighted estimate of the training population.
- The geographic grid is diagnostic, not an authoritative administrative region.
- Catalog presence does not prove protected-asset read success or historical
  processing latency at D.

The full row-level output is `artifacts/eo_availability_sample.csv`; grouped results are
in `artifacts/eo_availability_bias_summary.csv`.

