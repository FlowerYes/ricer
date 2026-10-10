# RESEARCH GAUNTLET — REPAIRED RECORD

Repair date: 2026-08-23  
Reference audit: `reports/RESEARCH_GAUNTLET.md`  
Constraint: existing artifacts only; no EO retrieval, raster reads, embedding
regeneration, contract changes, resampling redesign, or new architecture.

## Executive Verdict

**RESEARCH RECORD STRONG WITH IMPORTANT CAVEATS**

**Poster readiness: READY**, provided the poster uses
`reports/POSTER_SAFE_RESULTS.md` verbatim for claim status and does not restore
the superseded historical significance wording.

The repair loop did not improve models or hide negative results. It changed the
scientific record in the intended direction: Step 22 evidence became narrower,
fine-scale geography became an explicit unresolved limitation, and fusion no
longer supports a broad claim over the strongest simple baseline. Historical
points and reports remain preserved.

## Original Blocker Dispositions

| Original blocker | Repair | Disposition | Poster consequence |
|---|---|---|---|
| Step 22 risk-set bootstrap ignored connected-event dependence | Recomputed frozen metrics with 16-event and conservative 15 event+shared-row-component bootstraps | **FIXED** | Only C−B MRR remains above zero; Top-1 touches zero and concordance is inconclusive |
| Fine-scale geography remained available to EO/Prithvi | Audited exact coordinates, distances, cross-component representation similarity, coordinate decoding, frozen scores, and small-displacement subsets | **EVIDENCE-DOWNGRADED; NEW-DATA/REPRESENTATION CONTROL REQUIRED** | Same-cell controls only coarse geography; pure-temporal/biophysical EO claims prohibited |
| C11 was post-selected and not fully nested | Nested C9/C10/C11 selection inside overlap-safe outer folds; quantified irreducible globally-OOF base-score limit | **EVIDENCE-DOWNGRADED / PARTIALLY REPAIRED** | C11 remains exploratory; no confirmatory fusion headline |
| C11 lacked paired inference against CAL | Added event- and overlap-component C11/nested/B2/A versus CAL inference | **FIXED** | Nested/C11−CAL concordance CI crosses zero |
| Post-Step-22 record and richer representations lacked verified external recovery | Built hash-bound recovery-v2 inventory and externally verified versioned payload/archive | **FIXED** | Reproducibility improves from VM-dependent to externally recoverable |

Original blocker classes fixed: **3**.  
Original blockers downgraded with evidence: **2**.  
Blocking issues remaining for the conservative poster: **0**.  
Claims still requiring new data or representations: **3 classes**—exact-point EO
temporal attribution, untouched nested multimodal confirmation, and external
geographic/prospective generalization.

## Step 22 Repaired Primary Inference

All 23 TEST risk sets map unambiguously to 16 connected events; four reused
controls join two event IDs, yielding 15 conservative overlap components. Frozen
point estimates are unchanged:

| Model | Top-1 | MRR | Concordance |
|---|---:|---:|---:|
| A | 0.4388 | 0.6475 | 0.6110 |
| B | 0.4094 | 0.6406 | 0.6273 |
| C | 0.5145 | 0.7028 | 0.6853 |

The conservative component-clustered C−B result is:

| Metric | Difference | 95% CI | Verdict |
|---|---:|---:|---|
| Top-1 | +0.1051 | [0.0000, 0.2375] | touches zero |
| MRR | +0.0623 | [0.0059, 0.1369] | survives narrowly |
| Concordance | +0.0580 | [−0.0052, 0.1412] | inconclusive |

All C−A and B−A intervals are inconclusive. The historical point pattern remains
valid, but the old “all three C−B intervals exclude zero” claim is superseded.
Step 22 remains defensible as a small **PRIMARY HELD-OUT** point result, with only
the MRR contrast supported by conservative clustered inference.

Source: `reports/step22_event_clustered_reanalysis.md`.

## Fine-Scale Geography Reanalysis

R1 is not an exact-location case-crossover:

- exact-coordinate sets: **0/352**;
- exact-coordinate case-control pairs: **0/1,656**;
- median case-control distance: **5.3835 km**;
- only 53 sets/46 events keep every control within 5 km.

The first all-pair similarity analysis was rejected by its critic because
7,765/8,095 pairs shared an overlap component. The revised diagnostic retains only
330 cross-component pairs in six cells. It is too geographically narrow to
establish a general static-location mechanism; fixed coordinate decoding is null,
and the ≤5-km B2 point concordance remains 0.6120. The correct verdict is
**FINE-GEOGRAPHY CONTROL PARTIAL**: coarse geography is controlled, exact geography
is not, and confounding remains plausible but unresolved.

Exact-location or fixed-chip-center evaluation cannot be produced from R1. A
location-metadata/chip-center ablation would require regenerated representations,
which was prohibited. Therefore a “pure temporal EO” claim is not fixable from
the present artifacts.

Source: `reports/fine_scale_geography_audit.md`.

## Nested Fusion and CAL Reanalysis

The existing 160 row-overlap components remain wholly inside outer folds. C11 was
selected in **5/5** fusion-layer outer folds; C9/C10 were selected 0/5. Nested
pooled metrics therefore equal the saved C11 point metrics:

| Model | Top-1 | MRR | Concordance |
|---|---:|---:|---:|
| A | 0.3077 | 0.5205 | 0.5515 |
| B2 | 0.3040 | 0.5279 | 0.5976 |
| CAL | 0.3438 | 0.5424 | 0.5627 |
| Nested-selected fusion | 0.3352 | 0.5477 | 0.6086 |

Primary overlap-component concordance comparisons:

| Contrast | Difference | 95% CI | Verdict |
|---|---:|---:|---|
| Nested − A | +0.0571 | [0.0145, 0.0961] | positive exploratory association |
| Nested − B2 | +0.0110 | [−0.0103, 0.0342] | inconclusive |
| Nested − CAL | +0.0459 | [−0.0226, 0.0989] | inconclusive |
| C11 − CAL | +0.0459 | [−0.0226, 0.0989] | inconclusive |

At ≤30 days, nested−A is +0.0617 [0.0061, 0.1082], while nested−CAL is +0.0294
[−0.0415, 0.0889]. Fold wins versus A/B2/CAL are 5/5, 2/5, and 3/5.

This nests architecture choice at the fusion layer, not the full stack. The saved
A/B2 inputs are globally OOF; an inner base fit can therefore include a later
outer-held fold. The repair quantifies and discloses that remaining optimism risk
rather than treating it as confirmation. C11 remains defensible only as an
**apparently fold/seed-stable exploratory association within selected R1**. No multimodal incremental
claim survives against CAL or B2.

Source: `reports/step29_nested_selection_reanalysis.md`.

## Statistical Inference Re-Audit

The source of truth is `reports/STATISTICAL_INFERENCE_LEDGER.md`.

- Step 22 poster inference now uses the 15 overlap-component sensitivity.
- Post-Step-24 primary repaired CIs use 160 overlap components where available.
- Event-only architecture intervals remain nominal/post-selection unless a
  component repair is present.
- Fixed-score permutation tests remain association diagnostics, not corrections
  for architecture selection.
- Step 29 tie-unsafe `idxmax` agreement/correct-wrong summaries remain invalid for
  poster inference; canonical tie-adjusted ranking metrics remain valid.
- Micro pair-weighted and macro risk-set concordance must be labeled separately.

Ledger status: **REPAIRED / PASS AFTER CRITIC LOOP**.

## Documentation Repair

`reports/DOCUMENTATION_ERRATA.md` resolves four inconsistency classes without
rewriting history:

1. v1 Fmask versus production-v2 metadata-cloud wording;
2. wrong Step 9 pooled-embedding checksum in `RESULTS.md`;
3. wrong Prithvi checkpoint checksum in `PRIMARY_STUDY_STEP22.md`;
4. stale `LAUNCHED` statuses in Step 28/29 master manifests.

`RESULTS.md` retains its exact original 19,111-byte prefix (SHA-256
`6a2c5e10320a4ec4a8c4e3cc7a22560c0eb0126daa00eadfd48f14c2765a451c`)
and appends only errata, repaired analyses, and the required claim-status table.
`PRIMARY_STUDY_STEP22.md` remains byte-identical; its typo is corrected by errata.

Documentation inconsistencies resolved: **4/4**. Active known documentation
inconsistencies: **0**; historical incorrect strings remain visible and qualified.

## Recovery-v2 Verification

Status: **COMPLETE — BOTH VERSIONED PAYLOADS VERIFIED**

The package is bound by:

- `artifacts/recovery_v2/RECOVERY_MANIFEST.json`;
- `artifacts/recovery_v2/SHA256SUMS.txt`;
- `artifacts/recovery_v2/RESTORE.md`.

It covers the immutable source identity, pooled embeddings, Step 26 full richer
representations and recovery state, Step 27–30 outputs, all critical configs,
folds, scripts/tests, reports, canonical summaries, current Git HEAD, tracked diff
hash, and untracked-file checksum inventory. No credentials, signed URLs, raster
caches, or disposable logs are included.

The versioned external destination is
`columbia:Wildfire-Prithvi-Backup/recovery_v2/2026-08-23-ad954faa/`. The 31-GB
richer representation directory is transported as a deterministic archive with a
separate SHA-256 companion; the original directory remains authoritative. Source,
pooled embeddings, and prior SQLite snapshots remain verified at the existing
top-level backup.

The richer archive is 32,249,282,560 bytes with SHA-256
`b37ada0cd952141ef05054ff4f562b545c47027e90aec8234d4b3596c23bba9d`;
`rclone check` found 2/2 matches and zero differences. The project payload also
passed directory and root-file checks. Final inventory totals and the checksum-
tree digest are recorded only in `RECOVERY_MANIFEST.json`, avoiding recursive
self-reporting by documents that are themselves in the inventory.

## Claims Re-Scored

The original 26-claim ledger remains the audit universe. Repairs change wording
and inferential status, not the underlying point data:

- strongly supported: **6**;
- supported with important caveats: **10**;
- exploratory only: **5**;
- not supported: **5**.

The most material repaired status is Step 22: C−B is no longer a three-metric
clustered-significance claim. C11−A remains exploratory and partially nested;
C11−CAL and C11−B2 remain unsupported. Production-v2 Fmask, richer-representation
superiority, calibrated risk, and external generalization remain unsupported.

## Poster-Safe Claims

The authoritative set is `reports/POSTER_SAFE_RESULTS.md`:

1. the original row task had a strong geographic shortcut;
2. the redesigned shared-centroid GEO control is exactly chance, while exact
   geography remains uncontrolled;
3. Step 22 frozen C has positive C−B points, but only MRR survives conservative
   component-clustered inference;
4. a compact pooled EO head improves B0 in post-hoc exploratory R1 analysis;
5. fusion-layer-nested C11 is positive versus A but inconclusive versus CAL/B2;
6. fine-geography control is partial, so EO cannot be called a pure temporal or
   causal biophysical signal.

## Claims Still Requiring New Evidence

1. **Pure temporal EO attribution:** requires an exact-point/fixed-center design or
   new ablated representations.
2. **Confirmatory incremental multimodal value:** requires fully nested base and
   fusion evaluation on an untouched cohort.
3. **Transportability/calibration:** requires external geography, prospective
   sampling, and known control ascertainment/prevalence.

## Independent Critic Outcomes

- Step 22 event/component repair: **PASS after dependence-unit revision**.
- Fine-scale geography: first pass **FAIL** for same-component pair dominance;
  revised cross-component analysis: **PASS**.
- Nested fusion/CAL analysis: **PASS**.
- Documentation errata: **PASS**.
- RESULTS append: **PASS**.
- Statistical inference ledger: first pass **FAIL** for Step 22 residual row
  overlap; revised component classification: **PASS**.
- Recovery-v2 manifest/remote verification: **PASS**.

## Final Poster Readiness

**READY**

This readiness applies only to the conservative claim set. It does not make C11
confirmatory, eliminate fine-scale geography, validate population risk, or create
external generalization. A poster that restores any prohibited claim in
`reports/POSTER_SAFE_RESULTS.md` is **NOT READY**.
