# Step 5 proxy-versus-Fmask analysis — grouped CMR response failed validation

## Status

Earthdata authentication and protected HLS window access previously succeeded. After
the cooldown, two one-request probes returned HTTP 200 with zero results in 1.219 and
1.850 seconds, separated by exactly 10 seconds. The resumed eight-group job then used
those two cached probe results and made six new sequential requests at a 10-second
minimum cadence. All six returned HTTP 200; there were no 429s or retries.

Every group nevertheless returned zero records. That result conflicts with the
preserved Step 4 evidence of 10,021 per-row S30/L30 candidates on this sample. The
grouped output therefore failed a new scientific validation gate and is not treated
as archive absence. No proxy confusion matrix is reported.

## Bounded comparison sample

`artifacts/step5_fmask_sample.csv` contains 480 deterministic primary-TRAIN rows:

- 253 control and 227 fire rows;
- every training year from 2013 through 2020;
- 123 autumn, 120 spring, 123 summer, and 114 winter rows;
- all 20 TRAIN spatial groups;
- 209 L30-dominant, 74 transition, and 197 S30-available rows;
- 295 proxy-qualified and 185 proxy-rejected rows.

## Frozen comparison definition

For every candidate, the unchanged comparison is proxy accept/Fmask accept, proxy
accept/Fmask reject, proxy reject/Fmask accept, or proxy reject/Fmask reject. Fmask
fill is 255; bits 0–4 are rejected; bit-5 water remains allowed; all six bands are
required; valid fraction must be at least 0.90; and cloud fraction must be no more
than 0.10. The QA implementation does not accept the target label.

## Protected-window validation

One previously documented stable S30 product for TRAIN source row 591083 was used to
validate protected access without another catalog lookup. The native Fmask window
took 4.281 seconds; the two-worker six-band phase took 13.235 seconds; total wall time
was 17.517 seconds. The result had shape 6×224×224, valid fraction 1.0, cloud fraction
0.0, and passed the frozen rule. Approximate interface receive traffic was 2,270,631
bytes. These measurements establish access mechanics only.

## Rates withheld

- agreement rate: not measured;
- false-accept rate: not measured;
- false-reject rate: not measured;
- granule-cloud/local-cloud correlation: not measured.

The output placeholders contain zero comparable rows. Step 4's 68.36% proxy estimate
is not relabeled as actual Fmask availability.

## NASA access outcome and blocker

This continuation made eight logically distinct grouped queries: two probes promoted
to cache and six new requests. All returned 200, with zero new 429s, zero retries,
six new pages, and 49.996 seconds of enforced inter-request wait. The blocker is now
query-result validity, not throttling. No more catalog requests were issued after the
zero-versus-10,021 contradiction was established.
