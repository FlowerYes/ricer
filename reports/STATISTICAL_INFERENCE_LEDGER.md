# Statistical Inference Ledger

Date: 2026-08-23  
Purpose: source of truth for poster/paper uncertainty language after the repair
gauntlet. Historical reports remain unchanged.

## Status vocabulary

- **VALID AS REPORTED** — point/inference unit and stated scope are aligned.
- **VALID AFTER OVERLAP-COMPONENT REPAIR** — use the append-only repaired interval, not
  the historical interval.
- **NOMINAL / POST-SELECTION ONLY** — arithmetic is reproducible, but the
  interval or p-value is conditional on data-driven regime/model selection or
  incomplete cross-fitting.
- **INVALID FOR INFERENCE** — may remain descriptive but cannot support a
  significance claim.

Unless explicitly marked otherwise, ranking metrics are equal-risk-set macro
means. Top-1 uses fractional credit for tied maxima, MRR averages tied ranks, and
concordance gives 0.5 credit to a tied case-control pair.

## Primary and poster-relevant ledger

| Result | Point-estimate unit | Original inference unit | Dependence respected? | Architecture selection accounted for? | Repaired status | Poster-safe interpretation |
|---|---|---|---|---|---|---|
| Step 22 A/B/C TEST point metrics | 23 TEST risk sets | none | Point values retain all 23 sets; 16 events disclosed | Frozen on pre-TEST validation | **VALID AS REPORTED** | Small primary held-out point estimates |
| Step 22 original C−B Top-1 CI | risk-set macro difference | 23 risk sets | No connected-event clustering | Yes for frozen C | **INVALID FOR EVENT-LEVEL INFERENCE** | Historical nominal CI only; do not claim survival |
| Step 22 connected-event C−B intervals | risk-set macro difference | 16 connected events, 20,000 resamples | Four cross-event reused controls remain | Yes for frozen C | **DEPENDENCE-INCOMPLETE SENSITIVITY** | Superseded for inference by 15-component repair |
| Step 22 repaired C−B Top-1 CI | risk-set macro difference | 15 event-plus-shared-row components, 20,000 resamples | Connected events and reused rows respected | Yes for frozen C | **VALID AFTER OVERLAP-COMPONENT REPAIR** | +0.1051, CI [0.0000, 0.2375]; touches zero |
| Step 22 original C−B MRR CI | risk-set macro difference | 23 risk sets | No connected-event clustering | Yes for frozen C | **REPLACED BY CLUSTERED REPAIR** | Do not use historical CI as event-robust |
| Step 22 repaired C−B MRR CI | risk-set macro difference | 15 event-plus-shared-row components, 20,000 resamples | Connected events and reused rows respected | Yes for frozen C | **VALID AFTER OVERLAP-COMPONENT REPAIR** | +0.0623, CI [0.0059, 0.1369]; survives narrowly |
| Step 22 original C−B concordance CI | risk-set macro difference | 23 risk sets | No connected-event clustering | Yes for frozen C | **INVALID FOR EVENT-LEVEL INFERENCE** | Historical nominal CI only |
| Step 22 repaired C−B concordance CI | risk-set macro difference | 15 event-plus-shared-row components, 20,000 resamples | Connected events and reused rows respected | Yes for frozen C | **VALID AFTER OVERLAP-COMPONENT REPAIR** | +0.0580, CI [−0.0052, 0.1412]; inconclusive |
| Step 22 repaired C−A and B−A | risk-set macro differences | 15 event-plus-shared-row components | Connected events and reused rows respected | Yes | **VALID AFTER OVERLAP-COMPONENT REPAIR** | All Top-1/MRR/concordance CIs cross zero |
| Step 22 A/B permutation controls | validation risk-set metrics | TRAIN case labels permuted by risk set, 50 refits | Event/overlap dependence incomplete; p-resolution 1/51 | Frozen models, no multiplicity adjustment | **NOMINAL** | Diagnostic null only, not poster significance |
| Step 23 fresh TEST point/CIs | 13 fresh risk sets/events | connected-event bootstrap | Event grouping aligned; very small n | Frozen attempt | **VALID AS REPORTED, UNDERPOWERED** | Inconclusive partial replication attempt |
| Step 24 R0/R1 OOF point metrics | equal-risk-set macro over five OOF folds | none for point values | Folds keep events and 160 overlap components intact | R1 later selected after audit | **VALID DESCRIPTIVE POINTS** | Exploratory only |
| Step 24/25/27 event-bootstrap intervals | risk-set macro difference | 261 connected events | Reused rows link events into 160 components | Post-hoc regime/architecture search | **NOMINAL / POST-SELECTION ONLY** | Label as event bootstrap; component clustering pending unless repaired |
| Step 26 pilot architecture intervals | pilot risk-set macro difference | 130 events | Event dependence used; pilot subset only | Multiple pilot architectures and scale gate | **NOMINAL / POST-SELECTION ONLY** | Scaling evidence, not confirmation |
| Step 27 B2−B0 concordance | 352-set macro difference | 261-event bootstrap | Larger overlap components omitted | B2 selected after earlier work | **NOMINAL / POST-SELECTION ONLY** | Exploratory EO-head result |
| Step 28 B5–B8/C5–C8 intervals | 352-set macro differences | 261-event bootstrap | Larger overlap components omitted | Multiple adaptive architectures | **NOMINAL / POST-SELECTION ONLY** | Negative/near-null architecture sweep |
| Step 29 C9/C10/C11 original intervals | 352-set macro differences | 261-event bootstrap | Larger overlap components omitted | Winner selected on same OOF corpus | **NOMINAL / POST-SELECTION ONLY** | Do not call confirmatory |
| Step 30 C11−A original robustness CI | 352-set macro difference | 261-event bootstrap, 10,000 resamples | Event dependence only | Conditional on selected C11/R1 | **NOMINAL / POST-SELECTION ONLY** | Historical exploratory CI [0.0072, 0.1072] |
| C11−A overlap-component sensitivity | 352-set macro difference | 160 overlap components, 10,000 resamples | Event and reused-row components respected | Selection/nesting still unresolved | **NOMINAL / POST-SELECTION ONLY** | +0.0571 [0.0145, 0.0961] |
| Nested fusion architecture choice | outer-fold OOF prediction | five overlap-safe outer folds; four-fold inner selection | Outer fold excluded from fusion-layer selection | C9/C10/C11 selection nested at fusion layer | **PARTIALLY REPAIRED** | C11 chosen 5/5; base scores remain globally OOF |
| Nested fusion−A concordance | 352-set macro difference | 160 overlap components, 10,000 resamples | Overlap dependence respected | Fusion-layer selection nested; upstream base fits not outer-nested | **NOMINAL / PARTIALLY NESTED** | +0.0571 [0.0145, 0.0961]; robust exploratory association only |
| Nested fusion−B2 concordance | same | 160 overlap components | Yes | Same partial nesting | **NOMINAL / PARTIALLY NESTED** | +0.0110 [−0.0103, 0.0342]; no gain established |
| Nested fusion−CAL concordance | same | 160 overlap components | Yes | Same partial nesting | **NOMINAL / PARTIALLY NESTED** | +0.0459 [−0.0226, 0.0989]; no gain established |
| C11−CAL concordance | same | 160 overlap components | Yes | C11 globally selected | **NOMINAL / POST-SELECTION ONLY** | +0.0459 [−0.0226, 0.0989]; inconclusive |
| B2−CAL concordance | same | 160 overlap components | Yes | B2 post-hoc | **NOMINAL / POST-SELECTION ONLY** | +0.0349 [−0.0382, 0.0918]; inconclusive |
| A−CAL concordance | same | 160 overlap components | Yes | Comparators fixed in existing corpus | **VALID AS EXPLORATORY PAIRED INFERENCE** | −0.0112 [−0.0751, 0.0369]; inconclusive |
| ≤30-day nested fusion−A | 264-set macro difference | overlap components represented in subset | Yes | Partial nesting and post-hoc temporal emphasis remain | **NOMINAL / EXPLORATORY** | +0.0617 [0.0061, 0.1082] |
| ≤30-day nested fusion−CAL | same | overlap components | Yes | Same | **NOMINAL / EXPLORATORY** | +0.0294 [−0.0415, 0.0889] |
| Step 30 fixed-score C11 permutation | frozen-score risk-set concordance | shared-event structural reassignment, 4,999 permutations | Event structure represented; overlap components not selected anew | Does not repeat architecture selection | **NOMINAL FIXED-SCORE NULL** | Association diagnostic only; p=0.00020 |
| Step 30 year and temporal strata | stratum-specific risk-set macro | event bootstrap | Small/imbalanced strata | Post-hoc selected model | **EXPLORATORY DESCRIPTIVE** | No cross-year or short-horizon generalization claim |
| Step 29 complementarity top-choice counts | `idxmax` set summaries | none | Not applicable | Post-hoc | **INVALID AS CURRENTLY WORDED** | Ties make agreement/correct-wrong counts row-order dependent |
| Step 29 temporal micro concordance | case-control pair micro mean | none | Pairs share sets/events | Post-hoc | **VALID ONLY IF LABELED MICRO** | Do not compare directly with macro concordance |
| Fine-geography distance/similarity association | within-cell pair association | none valid | 330 cross-component pairs in six cells still share endpoints; no exchangeable permutation established | Label-blind diagnostic | **DESCRIPTIVE ONLY** | Rho −0.0797/−0.0624; no inferential p-value |
| Fine-geography distance-stratified OOF | pair- and set-weighted frozen scores | none | Bins reuse sets/events | Post-hoc | **EXPLORATORY DESCRIPTIVE** | Supports confounding concern, not causal decomposition |

## Selection and clustering conclusions

1. **Step 22:** point estimates remain the historical primary held-out result. Only
   C−B MRR retains an overlap-component interval wholly above zero. Top-1 touches
   zero and concordance crosses zero.
2. **Post-Step-24:** the 160 row-overlap components are the conservative resampling
   unit because reused rows join 41 multi-event components. Component repair did
   not erase the C11−A R1 concordance association, but it did not solve model
   selection or base-score cross-fitting.
3. **Nested selection:** the repair nests C9/C10/C11 choice at the fusion layer.
   It cannot make the full stack nested because saved A/B2 scores were generated
   by globally OOF base fits. This is an explicit remaining limitation, not hidden
   confirmation.
4. **CAL:** neither C11 nor the nested-selected fusion establishes a paired gain
   over CAL. Therefore the broad statement “multimodal fusion beats tabular” is
   unsupported.

## Poster significance rules

- Use `reports/step22_event_clustered_reanalysis.md` for Step 22 intervals.
- Label all R1 architecture/fusion results `POST-HOC EXPLORATORY`.
- If C11 is shown, disclose partial rather than full nesting and quote both the
  C11−A and C11−CAL intervals.
- Do not use Step 29 tie-unsafe complementarity counts.
- Do not claim cross-year, external-geography, or 0–15-day generalization.
- Point estimates may be reported when their cohort and unit are explicit; an
  interval crossing zero must be described as inconclusive.
