# Bounded leakage, bias, and overfitting audit

This audit used only the existing 19,117-row matched cohort, frozen embeddings and predictions, source metadata, EO provenance, and metadata for the unmined 2020+ population. It performed no EO retrieval and no population mining. The current 1,859-row TEST is now **EXPLORATORY / NO LONGER PRISTINE FOR FINAL CONFIRMATORY CLAIMS**.

## Cross-split duplication and proximity

There were zero cross-split duplicate source IDs, full source rows, source-content rows, coordinate/date pairs, exact coordinates, repeated `row_id` values, embedding hashes, or four-chip checksum sequences. Two HLS product sequences were shared across splits, covering 15 rows and 41 cross-split row pairs, but their chip checksums and embeddings differed. Thus shared acquisitions did not mean identical pixel inputs.

The nearest-other-split audit found 8 rows within 1 km, 539 within 5 km, and 1,309 within 10 km; the median nearest-other-split distance was 65.80 km. No exact-coordinate pair fell within 14 days across splits.

At 1 km/3 days, 5 km/7 days, and 10 km/14 days, zero connected fire clusters and zero connected background clusters crossed splits. Within splits, however, there were 384,864, 2,738,563, and 3,910,500 same-label pair edges respectively. The largest fire component contained 2,490 rows at every threshold, indicating severe within-split pseudo-replication even without direct cross-split event leakage.

## Shortcut and permutation controls

| Diagnostic | TEST PR-AUC | TEST ROC-AUC |
|---|---:|---:|
| Coordinates only | 0.881665 | 0.895315 |
| Calendar only | 0.655446 | 0.671914 |
| Coordinates + calendar | 0.869102 | 0.898422 |
| Spatial-group identifier only | 0.499731 | 0.500000 |

The group-identifier model is at chance because all TEST groups were unseen during TRAIN. Coordinates transfer the underlying spatial construction and nearly reproduce frozen Model A.

With deterministic shuffled TRAIN labels, A scored TEST PR-AUC/ROC-AUC 0.425817/0.310370 and B scored 0.384697/0.320989. These controls destroyed genuine discrimination and fell below the 0.499731 prevalence / 0.5 ROC reference; the below-chance direction reflects the single fixed shuffle under a large spatial-domain shift, not usable inverted signal.

## EO temporal audit

All 1,859 TEST rows and 7,436 frames passed: exactly four unique acquisitions, strict pre-D timing, no D/post-D frames, every frame within `[D-90,D)`, at least five-day spacing, unique products/dates, and correct order. Days before target were min 1, median 14, max 90.

## Generalization and construction bias

| Model | TRAIN PR/ROC | VALIDATION PR/ROC | TEST PR/ROC |
|---|---:|---:|---:|
| A | 0.971556 / 0.969783 | 0.791018 / 0.826586 | 0.888164 / 0.903101 |
| B | 0.997474 / 0.997081 | 0.812622 / 0.846188 | 0.893739 / 0.928278 |

A’s TRAIN→VALIDATION gaps were −0.180538 PR and −0.143197 ROC; TRAIN→TEST gaps were −0.083392 and −0.066682. B’s gaps were −0.184853/−0.150893 and −0.103735/−0.068803. Both models overfit materially, especially B.

Spatial group/station was the strongest construction bias: class prevalence ranged from 0% to 91.99% and Cramér’s V was 0.789425. Latitude’s absolute standardized mean difference was 1.516089. Among 11,439 rows whose nearest neighbor was within 1 km, labels agreed 99.11%; overall nearest-neighbor agreement was 98.05%. There were no exact repeated coordinates, so this is dense near-location replication rather than exact duplication. No existing T1 embedding artifact was available for a T1-vs-T4 comparison.

The evidence does not show direct cross-split label or EO timing leakage. It does show that high performance is largely reproducible from static geography, that labels are strongly station-structured, and that effective sample size is much smaller than row count. Verdict: **POSSIBLY BIASED**. Negative controls remain unvalidated.

## Future confirmatory holdout

There are 88,881 unmined 2020+ metadata rows after excluding all 20,000 exploratory IDs: 67,521 from 2020, 13,097 from 2021, and 8,263 from 2022 across 24 spatial groups. Only 11 are more than 10 km from an exploratory location, so this source cannot provide a genuinely new geographic confirmation.

For a bounded within-source confirmation: form label-blind 10 km/14 day event components; merge connected station/cell regions into geographic supergroups; assign every component and supergroup atomically; use early 2020 for TRAIN; reserve late 2020 rows from at least five disjoint supergroups for VALIDATION with a 90-day embargo; and reserve all 2021–2022 candidates from at least six disjoint held-out supergroups for confirmatory TEST. Freeze row IDs and hashes before reading labels or mining EO, then seal confirmatory predictions until all model and analysis rules are locked. A genuinely external claim requires new stations or regions outside the current source geography.
