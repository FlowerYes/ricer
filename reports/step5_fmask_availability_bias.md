# Step 5 actual-Fmask availability bias — grouped CMR response failed validation

## Status

Authentication and one protected native-window read previously succeeded. Following
the cooldown, both controlled probes and all six remaining grouped requests returned
HTTP 200 without a 429 or retry. All eight annual groups returned zero records,
however, contradicting 10,021 candidates preserved from the Step 4 per-row evidence.
The grouped result was rejected by a scientific validation gate. No row is marked
unavailable from this response, so actual Fmask-qualified T4 availability and its
bias remain unmeasured.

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

Resolve why the unchanged grouped query parameters yield empty 200 responses while
the preserved per-row evidence contains candidates. Resume only after the grouped
output passes a nonzero scientific consistency check. Do not infer actual-Fmask
outcomes from either proxy metadata or the invalid empty response.
