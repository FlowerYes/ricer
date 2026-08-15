# Step 5 proxy-versus-Fmask analysis

## Scope

This authenticated comparison uses only the frozen 480-row primary-TRAIN sample.
Granule `eo:cloud_cover` is a planning proxy; local HLS Fmask under the frozen
bit and threshold rule is the population QA criterion in this comparison.
Six-band spectral/grid validity is measured separately in the bounded embedding pilot.

## Comparison matrix

| Proxy | Fmask ACCEPT | Fmask REJECT |
|---|---|---|
| ACCEPT | 1388 | 384 |
| REJECT | 631 | 2371 |

- comparable candidate frames: 4,774
- agreement rate: 78.7390%
- proxy false-accept rate: 21.6704%
- proxy false-reject rate: 21.0193%

False acceptance is `proxy ACCEPT / Fmask REJECT` among all proxy-accepted frames.
False rejection is `proxy REJECT / Fmask ACCEPT` among all proxy-rejected frames.

## Continuous cloud comparison

- pairs with both values: 4,774
- Pearson correlation: 0.7682
- Spearman correlation: 0.7809
- median granule cloud: 23.000%
- median local Fmask cloud: 12.880%
- median absolute difference: 10.000 percentage points

These descriptive correlations do not make granule metadata ground truth and do not
measure predictive performance.
