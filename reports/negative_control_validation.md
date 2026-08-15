# Negative-control validation

Audit date: 2026-08-15  
Dataset: `fire_dataset_v1.0.0.parquet`  
Source SHA-256: `266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`

## Verdict

**Negative-control provenance: PLAUSIBLE BUT UNVERIFIED.**

The evidence is consistent with deliberately sampled background point/date controls, but no record establishes that `is_fire=0` means absence of wildfire under a defined catalogue, sensor-coverage rule, spatial exclusion radius, or temporal exclusion window. The target must therefore be described as **binary fire-vs-background classification using unverified sampled controls**, not validated wildfire-occurrence probability.

## Provenance search

The project repository, its relevant scripts, notebooks/metadata candidates, parquet metadata, filenames/comments, and plausibly related neighboring research paths were searched. No README, data dictionary, notebook, SQL, ETL/generation program, fire-catalogue reference, negative-sampling log, or exclusion policy was found. The parquet has no key/value metadata. Its `source_file` values (`part-000.parquet` through `part-019.parquet`) identify balanced source shards, not a sampling method.

Consequently, the following remain unknown:

- positive catalogue/detection source and detection window;
- candidate domain from which controls were drawn;
- whether candidate negatives were screened against all relevant fire observations;
- spatial and temporal buffers around positives;
- treatment of cloud/observation gaps and neighboring fire pixels;
- whether balance was imposed globally, per shard, or through another stratum.

## Temporal matching

The two classes are not strictly date matched.

| Diagnostic | Result |
|---|---:|
| Dates in union | 3,539 |
| Dates containing both classes | 2,764 |
| Negative-only dates | 775 |
| Positive-only dates | 0 |
| Dates with equal class counts | 11 |
| Correlation of daily class counts | 0.0351 |
| Median absolute daily count difference | 85 |
| Mean absolute daily count difference | 115.15 |
| Maximum absolute daily count difference | 4,712 |

Seasonality also differs. August accounts for 17.247% of positives but 8.944% of negatives; September is 14.264% versus 8.401%, and July is 14.582% versus 8.855%. Conversely, December is 4.058% of positives versus 8.475% of negatives. The largest year difference is 2022: 4.122% of positive records versus 11.377% of negative records. These patterns rule out simple one-for-one date matching.

## Spatial matching

Rows correspond to high-precision geographic sampling points associated with one of 29 repeated weather stations. They do not behave like station observations or a regular grid: every negative coordinate is unique, positives contain 467,210 unique coordinates across 467,293 rows, and no coordinate is shared across classes.

| Diagnostic | Negative | Positive |
|---|---:|---:|
| Rows | 467,293 | 467,293 |
| Unique point coordinates | 467,293 | 467,210 |
| Median latitude | 31.6717 | 34.5953 |
| Median longitude | -6.4991 | -5.4952 |
| Mean `sea_distance` | 195,361.86 | 86,173.20 |

Twenty-seven stations contain both classes; `station_03` and `station_05` contain negatives only. Station positive rates range from 0% to 91.2596%, with severe class differences across station catchments. This is not consistent with spatial pairing at identical locations. It is compatible with broader background sampling, but the sampling frame and its relationship to fire opportunity are undocumented.

## Pairing diagnostics

The exact global balance is not caused by row-wise positive/negative pairs.

- Of 934,585 adjacent row comparisons, 467,090 have opposite labels, but adjacent-label correlation is only 0.000433.
- Only 128 adjacent opposite-label pairs share a date and 14,764 share a station.
- No coordinate and no date-coordinate unit occurs in both classes.
- There are 6,160 station-days containing both classes and 32,677 negative rows sharing a station-day with at least one positive. A station covers a much larger area than the sampled point, so this is not by itself contamination.

The evidence supports deliberate global or shard-level balancing, not a one-to-one paired-control design.

## Contamination screen

No exact space-time collision was found across labels. A conservative proximity diagnostic nevertheless identifies candidates that may overlap the same local event context:

| Negative proximity to a positive | Same day | Within ±1 day |
|---|---:|---:|
| Within 1 km | 36 | 74 |
| Within 5 km | 445 | 1,107 |
| Within 10 km | 1,693 | 3,999 |

The 1,107 nearest candidates within 5 km and ±1 day are recorded in `artifacts/negative_controls/proximity_candidates.csv`. These are **diagnostic candidates only**. No row was relabeled or excluded: without event geometry, fire duration, detection semantics, or catalogue coverage, distance and date alone cannot prove contamination.

## Scientific interpretation and required follow-up

The controls are plausible because they occupy valid coordinate/date ranges, cover all positive dates, span nearly all stations, and do not collide exactly with positives. They remain unverified because their geographic and seasonal distributions differ strongly from positives and there is no evidence that absence was observed rather than merely not selected as positive.

Before calibrated occurrence or risk claims, Step 3 must recover or recreate a documented sampling protocol containing: the positive source catalogue; the negative candidate domain; observation/coverage criteria; spatial and temporal exclusion buffers; sampling strata and weights; and code/versioned inputs. Until then, experiments may estimate discrimination within this case-control construction only. Raw class frequencies and model scores must not be interpreted as wildfire prevalence or calibrated probability.

## Supporting artifacts

- `artifacts/negative_controls/temporal_comparison.csv`
- `artifacts/negative_controls/daily_matching.csv`
- `artifacts/negative_controls/spatial_comparison.csv`
- `artifacts/negative_controls/station_comparison.csv`
- `artifacts/negative_controls/pairing_and_contamination_summary.csv`
- `artifacts/negative_controls/proximity_candidates.csv`
