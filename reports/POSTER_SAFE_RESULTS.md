# Poster-Safe Results After the Research Gauntlet

Date: 2026-08-23  
Scope: existing artifacts only; no EO retrieval or representation regeneration.

## Mandatory labels

Every result must be labeled as one of:

- **PRIMARY HELD-OUT** — frozen Step 22, 2022 TEST, 23 risk sets from 16
  connected events;
- **ROBUSTNESS / REPAIR** — append-only reanalysis of an already opened cohort;
- **POST-HOC EXPLORATORY** — Step 24 or later model development on the reused R1
  OOF corpus.

## Poster-safe headline set

### 1. Geographic shortcut motivated task redesign

**Status: ROBUSTNESS / DIAGNOSTIC**

- Original row-task coordinate-only PR-AUC / ROC-AUC:
  **0.881665 / 0.895315**.
- Same-cell risk-set GEO concordance: **0.500000**.

Safe wording: “Coordinate-only prediction nearly matched the original models,
revealing a strong geographic shortcut. The redesigned same-cell task makes the
shared cell-centroid GEO control exactly non-ranking.”

Display requirement: use separate panels. The original ROC-AUC and redesigned
concordance are different metrics and estimands and must not be plotted as a
single numerical performance drop.

### 2. Frozen Step 22 held-out result after overlap-component repair

**Status: PRIMARY HELD-OUT — SMALL, 23 SETS / 16 EVENTS / 15 OVERLAP COMPONENTS**

Frozen points remain A/B/C concordance **0.6110 / 0.6273 / 0.6853**. The repaired
C−B comparisons are:

| Metric | Difference | Overlap-component 95% CI | Claim status |
|---|---:|---:|---|
| Top-1 | +0.1051 | [0.0000, 0.2375] | touches zero |
| MRR | +0.0623 | [0.0059, 0.1369] | survives narrowly |
| Concordance | +0.0580 | [−0.0052, 0.1412] | inconclusive |

Safe wording: “On a small frozen 2022 TEST, fusion had positive point differences
over EO-only across all ranking metrics, but after clustering 23 risk sets by 15
event-plus-shared-row components, only the MRR interval remained above zero.”

Do not repeat the historical statement that all three C−B intervals exclude zero.

### 3. Same cell did not mean same point

**Status: ROBUSTNESS / REPAIR**

- Exact-coordinate R1 sets: **0 / 352**.
- Exact-coordinate case-control pairs: **0 / 1,656**.
- Median case-control distance: **5.3835 km**.
- Cross-component similarity-versus-distance Spearman, 330 shared-endpoint pairs
  in six cells: **−0.0797 / −0.0624**, descriptive only.

Safe wording: “The 10-km match controls coarse cell identity but not fine-scale
location. The narrow cross-component diagnostic is descriptive and cannot
identify a distance effect; fine-geography control is partial and confounding
remains plausible but unresolved.”

This is a limitation headline, not evidence that EO signal is geography. The
initial all-pair association was dependence-confounded and must not be shown as a
clean inferential result.

### 4. Compact pooled EO head

**Status: POST-HOC EXPLORATORY — EVENT BOOTSTRAP; OVERLAP-COMPONENT AND MODEL-SELECTION CAVEATS**

- B0 concordance: **0.5300**.
- B2 concordance: **0.5976**.
- Historical B2−B0: **+0.0676 [0.0208, 0.1171]**.

Safe wording: “A compact nonlinear head recovered exploratory ranking signal
from the frozen pooled Prithvi representation; richer B3–B8 variants did not
reliably improve on B2.”

Do not call this independent replication or a purely temporal mechanism.

### 5. Selected fusion is positive versus A, inconclusive versus CAL/B2

**Status: POST-HOC EXPLORATORY — FUSION-LAYER NESTED; BASE SCORES NOT FULLY OUTER-NESTED**

C11 was selected in all 5 fusion-layer outer folds.

| Contrast | Concordance difference | 95% overlap-component CI |
|---|---:|---:|
| Nested fusion − A | +0.0571 | [0.0145, 0.0961] |
| Nested fusion − CAL | +0.0459 | [−0.0226, 0.0989] |
| Nested fusion − B2 | +0.0110 | [−0.0103, 0.0342] |

Safe wording: “Fusion-layer-nested selection preserved an exploratory R1
association over A, but did not establish a gain over the stronger CAL baseline
or B2. Upstream base predictions were not fully outer-nested.”

This may appear as an exploratory secondary panel, not as a confirmed incremental
multimodal headline.

## Recommended poster figures/tables

1. Two-panel task redesign: original coordinate-only diagnostic, then matched GEO
   concordance. No cross-panel delta.
2. Step 22 PRIMARY HELD-OUT table with all A/B/C point metrics and the repaired
   C−B overlap-component intervals.
3. Fine-geography distance distribution and representation-similarity diagnostic,
   prominently labeled as a limitation.
4. Exploratory forest plot showing B2−B0, nested−A, nested−CAL, and nested−B2,
   with inference/nesting labels printed on the figure.

## DO NOT CLAIM

- Production v2 used real local Fmask.
- Same-cell matching removed all geographic information.
- Prithvi identified a purely temporal or causal biophysical pre-fire precursor.
- Step 22 fusion significantly beat B on all three ranking metrics.
- Step 22 C established a gain over A.
- C11 or nested fusion established a gain over CAL or B2.
- Richer spatial/temporal B3–B8 representations beat B2.
- The 0–15-day interval shows EO benefit.
- Results generalize across years, outside Morocco, or prospectively.
- Conditional case-control ranking estimates calibrated population wildfire risk.
- Step 29's tie-unsafe top-choice agreement/correct-wrong counts.

## Remaining evidence needed

- Exact-point or fixed-chip-center temporal comparisons, or a location-metadata
  ablation, require new representation/data work and are prohibited in this loop.
- Confirmatory multimodal inference requires fully nested base models and an
  untouched cohort.
- External transportability requires a genuinely independent geography and
  prospective/operational sampling design.

The authoritative uncertainty classifications are in
`reports/STATISTICAL_INFERENCE_LEDGER.md`. Historical results are preserved and
qualified by the append-only sections in `RESULTS.md`.
