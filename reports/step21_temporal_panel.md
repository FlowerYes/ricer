# Step 21 — temporal spatial-cell panel feasibility audit

## Executive decision

**TEMPORAL PANEL INFEASIBLE.** Step 21 stopped at the mandatory pre-model feasibility gate. No temporal panel labels or splits were materialized, no model was trained, no 2022 model outcome was inspected, and no EO retrieval occurred.

## What the original rows represent

The strongest source-supported interpretation remains a deliberately balanced fire-versus-background case-control table. A positive row is a high-precision sampled point/date labeled as fire; the project has no authoritative event identifier or documented positive-catalogue semantics. A negative row is a high-precision sampled background point/date. Its date is an observed table value, but no generation code, source catalogue, observation-completeness rule, sensor-coverage rule, or spatial/temporal exclusion policy establishes that no fire occurred there.

The exact 1:1 full-dataset balance, absence of any coordinate shared across classes, class-specific date distributions, and severe station/geographic label structure support deliberate independent control sampling—not a longitudinal cell monitoring process. Background-date provenance is fundamentally unknowable from the available artifacts. Consequently, `is_fire=0` cannot be promoted to a rigorous next-day absence label.

## Label-blind spatial cells

Cells were generated without labels using a fixed-origin equirectangular grid at 32°N. The requested 2, 5, and 10 km widths were evaluated only on the 104,068 existing 2020+ rows with frozen embeddings.

| cell_size_km | cells | cells_with_both_existing_labels | candidate_fire_episodes | candidate_matched_cases | controls_per_case_median | cases_with_at_least_3_controls | cases_with_at_least_5_controls | candidate_case_year_counts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2.000 | 31524.000 | 387.000 | 760.000 | 99.000 | 1.000 | 0.000 | 0.000 | {"2020": 53, "2021": 30, "2022": 16} |
| 5.000 | 8433.000 | 374.000 | 493.000 | 278.000 | 1.000 | 36.000 | 2.000 | {"2020": 167, "2021": 87, "2022": 24} |
| 10.000 | 2328.000 | 247.000 | 407.000 | 356.000 | 3.000 | 244.000 | 108.000 | {"2020": 227, "2021": 106, "2022": 23} |

![Cell feasibility](../artifacts/step21/figures/cell_resolution_feasibility.png)

The 10 km grid was retained as the **diagnostic structural candidate** because it maximized repeated dates and candidate controls. It was not accepted as a scientific panel resolution. Its theoretical diagonal is 14.14 km, and it still produced too few future cases for the requested 192-D EO, fusion, event-ranking, permutation, and five-band 2022 analyses.

## Fire-event audit

After the diagnostic cell grid was frozen, 288 positive connected components were formed using the previously audited 10 km / 14 day rule. Components are deterministic and retain representative dates, affected cells, and raw row counts. This event collapse is scientifically preferable to treating all 55,428 positive rows as independent, but no external event catalogue exists to validate component identity.

## Candidate temporal controls

The matching audit produced 349 event-cell cases with at least one same-cell candidate background and 1,274 case-control links. These links are stored solely as **candidate diagnostics**. Every pair is explicitly marked `CANDIDATE_ONLY_NEGATIVE_ABSENCE_UNVERIFIED`.

The absence problem cannot be solved by distance filtering. Excluding existing background dates within ±14 days of every known positive in the same cell only guards against the positive rows present in this sampled table; it does not establish catalogue completeness or verify that an unlabeled/background date is a true fire absence.

![Panel gate](../artifacts/step21/figures/panel_feasibility_gate.png)

## Hard feasibility gate

- Valid panel rows: **0**.
- Valid positive temporal rows: **0**; positive event candidates were not promoted because no valid negative comparison population exists.
- Valid temporal negatives: **0**.
- Valid cells containing both panel classes: **0**.
- No TRAIN/VALIDATION/TEST panel split was frozen.
- Geography-only and all S/T/E/ST/SE/U1/STE models were not run.
- Old coordinate-only TEST ROC-AUC is preserved at 0.895315; a new coordinate-only metric is not estimable without a legitimate panel.
- Old spatial-group Cramér's V is preserved at 0.789425; a new association is not estimable.

## Why coarser cells do not rescue the task

Increasing the cell width raises background overlap by grouping distinct sampled points, but it does not turn those samples into repeated observations of a monitored spatial unit. At 10 km, exact locations still differ within cells, candidate controls remain unverified, and only a small number of 2022 event-cell cases have controls. Treating these as true absences would manufacture the panel semantics the specification forbids.

## Required data to reopen the experiment

A valid panel requires a complete, versioned fire-event catalogue or burned-area product; a declared spatial support and observation window; documented no-fire ascertainment; a reproducible daily candidate grid; and pre-cutoff tabular/EO features for those exact cell-dates. Existing embeddings cover sampled point-dates only and cannot be copied to unobserved cell-dates.

## Immutability

Source SHA-256 remained `266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`. EO contracts, frozen embeddings, Step 20 outputs, and SQLite file metadata were checked before and after Step 21 and were unchanged. The complete immutable-state manifest is stored in `immutability_manifest.json`.

## Outputs and intentional empty artifacts

`source_row_mapping.csv`, `spatial_cells.csv`, `fire_events.csv`, and `temporal_case_control_pairs.csv` retain the auditable structural evidence. `panel_rows.csv`, `temporal_split.csv`, model trials/predictions, within-cell/event metrics, permutation nulls, and risk bands are schema-only empty artifacts because generating values would violate the feasibility stop.
