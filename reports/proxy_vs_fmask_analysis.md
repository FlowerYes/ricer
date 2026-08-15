# Step 5 proxy-versus-Fmask analysis — grouped CMR discovery still blocked

## Status

Earthdata authentication and protected HLS window access previously succeeded. The
new catalog plan reduces expected requests from 480 independent searches to 13 pages
across eight resumable annual MultiPoint groups, while exact point and `[D-90,D)`
predicates remain row-local. Its first page nevertheless returned HTTP 429 on all
eight bounded attempts after 93.428 seconds of backoff. No grouped page succeeded.

The user-specified persistent-rate-limit stop therefore applies. The 480-row
candidate set could not be discovered, so no scientifically valid proxy confusion
matrix is reported. The one protected product validation is a systems check, not a
sample observation and not a substitute for CMR-discovered candidates.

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

## NASA access blocker

The grouped attempt made eight sequential requests, received eight HTTP 429 responses,
performed eight bounded retries, waited 93.428 seconds in backoff, and received zero
pages. Across all Step 5 catalog attempts, 22 of 22 requests received 429 and about
220.19 seconds were spent in backoff. No identity rotation, alternate-endpoint
hammering, or parallel catalog access was used.
