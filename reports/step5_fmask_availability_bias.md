# Step 5 actual-Fmask availability bias — grouped CMR discovery still blocked

## Status

Authentication and one protected native-window read previously succeeded. Discovery
was refactored from 480 expected row searches to 13 expected grouped pages (97.29%
reduction), but the first grouped page still returned eight consecutive HTTP 429
responses and no successful result. No row in the frozen 480-row sample reached
complete candidate discovery. Actual Fmask-qualified T4 availability and its bias
therefore remain unmeasured; the one access-validation frame is not used as a study
observation.

## Sample composition relevant to bias

| Sensor era | Rows | Control | Fire | Proxy qualified | Proxy rejected |
|---|---:|---:|---:|---:|---:|
| L30-dominant | 209 | 107 | 102 | 90 | 119 |
| Transition | 74 | 43 | 31 | 45 | 29 |
| S30-available | 197 | 103 | 94 | 160 | 37 |

| Year | Rows | Proxy qualified | Proxy rejected |
|---:|---:|---:|---:|
| 2013 | 68 | 24 | 44 |
| 2014 | 76 | 36 | 40 |
| 2015 | 75 | 35 | 40 |
| 2016 | 64 | 40 | 24 |
| 2017 | 55 | 40 | 15 |
| 2018 | 52 | 40 | 12 |
| 2019 | 42 | 40 | 2 |
| 2020 | 48 | 40 | 8 |

These are sample and Step 4 proxy counts, not true eligibility rates.

## Required bias estimates not available

Fire/background T4 coverage, their absolute difference, coverage by year, season,
spatial group, and sensor era, and S30-only/mixed/L30-fallback composition cannot be
computed without CMR-discovered candidate sets and actual local Fmask outcomes. No
target-, year-, sensor-, or station-specific threshold was introduced.

## Sensor-era assessment

Step 4 still indicates a substantial proxy-era gradient, but the authenticated
pixel-level study cannot yet determine whether Fmask attenuates or amplifies it.
Sensor era must continue to be treated as a likely confound, not a resolved effect.

## Resume condition

Resume the checkpointed 480-row pilot only after CMR permits the same conservative,
deduplicated client to obtain metadata. Do not infer missing actual-Fmask outcomes
from proxy metadata.
