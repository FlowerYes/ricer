# Step 5 actual-Fmask availability bias

## Interpretation

Rates below use actual authenticated chip-level Fmask under the unchanged frozen
bit and threshold rule. They are explicitly Fmask-qualified availability rates;
the bounded embedding cohort additionally passed six-band spectral/grid validation.
Design-weighted rates restore the Step 4 1,002-row stratum composition because the
480-row validation deliberately oversampled proxy-rejected cases. Intervals are
approximate weighted Wilson intervals using Kish effective sample size.

## Target class

| value | sample_rows | t4_successes | unweighted_rate | design_weighted_rate | 95% CI |
|---|---|---|---|---|---|
| 0 | 253 | 177 | 69.96% | 73.49% | [67.24%, 78.92%] |
| 1 | 227 | 166 | 73.13% | 75.26% | [68.82%, 80.75%] |

## Sensor era

| value | sample_rows | t4_successes | design_weighted_rate | 95% CI |
|---|---|---|---|---|
| l30_dominant | 209 | 107 | 43.58% | [36.66%, 50.77%] |
| s30_available | 197 | 184 | 96.84% | [93.10%, 98.58%] |
| transition | 74 | 52 | 71.73% | [59.62%, 81.34%] |

Full year, season, station, geographic-cell, class, and era results are in
`artifacts/step5_availability_bias_summary.csv`. No target-specific threshold or
sampling correction was applied to EO eligibility.
