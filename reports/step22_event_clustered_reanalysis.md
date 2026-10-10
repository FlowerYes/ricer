# Step 22 connected-event-clustered reanalysis

## Disposition

The frozen Step 22 point estimates are unchanged. Replacing the original 23-risk-set bootstrap with a 16-connected-event pairs-cluster bootstrap materially widens uncertainty. A stricter sensitivity then joins event clusters linked by any reused source row, yielding 15 event-plus-shared-row overlap components. This component analysis is the authoritative repaired inference. The earlier claim that C exceeds B on all three primary metrics does **not** survive: only the C−B MRR interval remains wholly above zero. C−B Top-1 touches zero and C−B concordance crosses zero under both repaired analyses.

This is an append-only inference repair. No model was fit, selected, or modified; no prediction, panel row, split, EO artifact, representation, or historical Step 22 file was changed.

## Frozen TEST mapping

- Rows: **92**
- Risk sets: **23**
- Connected events (`event_id`): **16**
- Event-plus-shared-row overlap components: **15**
- Unmapped risk sets: **0**
- Ambiguously mapped risk sets: **0**
- Cases per risk set: exactly one for all 23
- Risk sets per event: 12 events have one, 3 have two, and 1 has five
- Maximum risk sets in one event: **5**

All risk sets therefore admit the requested connected-event resampling. The panel contains 88 unique source rows; four control rows are each reused across two risk sets belonging to `event_000272` and `event_000273`. A deterministic union-find graph joins those two events, and only those two, into one overlap component. Thus all explicit event membership and cross-event source-row reuse present in the frozen TEST panel is contained within the 15-component sensitivity clusters.

## Method

The repair first reproduces the frozen per-risk-set statistics from `test_predictions.parquet`. It then samples 16 `event_id` clusters with replacement, retains every risk set belonging to each sampled event, and recomputes the equal-risk-set mean. This is a 20,000-replicate pairs-cluster percentile bootstrap with seed `20263101`; reported limits are the 2.5th and 97.5th percentiles. Variable cluster sizes are retained, so a replicate can contain a different total number of risk sets while the original estimand remains the risk-set-level mean.

The conservative sensitivity creates a graph whose nodes are `event_id`s and whose edges join events sharing any `source_row_id`; transitive closure defines components. Lexical event ordering makes component construction independent of input row order. It samples the resulting 15 components with replacement for 20,000 replicates using seed `20263102`, retains all member risk sets, and preserves the same equal-risk-set estimand. It is authoritative here because it absorbs both multiple risk sets per event and the observed control-row reuse across events.

Tie handling is identical to frozen Step 22:

- scores within absolute tolerance `1e-12` are tied;
- Top-1 gives `1 / number_tied_at_max` when the case is tied at the maximum, otherwise zero;
- MRR averages reciprocal rank over all tied rank positions;
- concordance assigns 1 for a case score above a control, 0.5 for a tie, and 0 otherwise.

Ties are frequent because the frozen tree models emit repeated scores:

| Model | Risk sets with case-score tie | Fractional Top-1 ties | Tied case-control pairs / all pairs |
| --- | ---: | ---: | ---: |
| A | 17 / 23 | 17 | 39 / 69 |
| B | 15 / 23 | 10 | 22 / 69 |
| C | 8 / 23 | 6 | 11 / 69 |

## Frozen model point estimates with overlap-component uncertainty

| Model | Metric | Point estimate | Overlap-component 95% CI |
| --- | --- | ---: | ---: |
| A | Top-1 | 0.4388 | [0.2944, 0.6228] |
| A | MRR | 0.6475 | [0.5415, 0.7742] |
| A | Concordance | 0.6110 | [0.4878, 0.7550] |
| B | Top-1 | 0.4094 | [0.2149, 0.5543] |
| B | MRR | 0.6406 | [0.4914, 0.7485] |
| B | Concordance | 0.6273 | [0.4405, 0.7601] |
| C | Top-1 | 0.5145 | [0.2778, 0.6964] |
| C | MRR | 0.7028 | [0.5298, 0.8288] |
| C | Concordance | 0.6853 | [0.4688, 0.8384] |

These point estimates match the historical `matched_metrics.csv` values to absolute tolerance `1e-12`.

## Paired model differences: old versus repaired intervals

| Comparison | Metric | Point difference | Old risk-set 95% CI | Event-clustered 95% CI | Overlap-component 95% CI | Authoritative result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| B−A | Top-1 | −0.0294 | [−0.1920, 0.1390] | [−0.2667, 0.1632] | [−0.2659, 0.1631] | inconclusive |
| B−A | MRR | −0.0069 | [−0.1236, 0.1106] | [−0.1798, 0.1312] | [−0.1725, 0.1305] | inconclusive |
| B−A | Concordance | 0.0163 | [−0.1522, 0.1793] | [−0.2259, 0.2035] | [−0.2064, 0.1979] | inconclusive |
| C−A | Top-1 | 0.0757 | [−0.0632, 0.2180] | [−0.1176, 0.2222] | [−0.1140, 0.2236] | inconclusive |
| C−A | MRR | 0.0553 | [−0.0488, 0.1535] | [−0.0951, 0.1654] | [−0.0908, 0.1676] | inconclusive |
| C−A | Concordance | 0.0743 | [−0.0798, 0.2246] | [−0.1458, 0.2318] | [−0.1369, 0.2356] | inconclusive |
| C−B | Top-1 | 0.1051 | [0.0217, 0.2101] | [0.0000, 0.2368] | [0.0000, 0.2375] | includes zero boundary |
| C−B | MRR | 0.0623 | [0.0127, 0.1226] | [0.0048, 0.1341] | **[0.0059, 0.1369]** | survives |
| C−B | Concordance | 0.0580 | [0.0036, 0.1214] | [−0.0069, 0.1375] | [−0.0052, 0.1412] | inconclusive |

## Historical chance comparisons

The original report also presented model-minus-random intervals. Repeating those comparisons with event clusters gives:

| Comparison | Metric | Point difference | Old risk-set 95% CI | Overlap-component 95% CI | Authoritative result |
| --- | --- | ---: | ---: | ---: | --- |
| A−RANDOM | Top-1 | 0.1431 | [0.0435, 0.2496] | **[0.0138, 0.3131]** | survives |
| A−RANDOM | MRR | 0.0933 | [0.0214, 0.1702] | **[0.0050, 0.2032]** | survives |
| A−RANDOM | Concordance | 0.1110 | [0.0060, 0.2143] | [−0.0122, 0.2550] | inconclusive |
| B−RANDOM | Top-1 | 0.1137 | [−0.0170, 0.2533] | [−0.0620, 0.2424] | inconclusive |
| B−RANDOM | MRR | 0.0863 | [−0.0094, 0.1820] | [−0.0461, 0.1831] | inconclusive |
| B−RANDOM | Concordance | 0.1273 | [−0.0091, 0.2492] | [−0.0595, 0.2601] | inconclusive |
| C−RANDOM | Top-1 | 0.2188 | [0.0626, 0.3710] | **[0.0065, 0.3820]** | survives |
| C−RANDOM | MRR | 0.1486 | [0.0371, 0.2527] | [−0.0048, 0.2592] | inconclusive |
| C−RANDOM | Concordance | 0.1853 | [0.0326, 0.3189] | [−0.0312, 0.3384] | inconclusive |

## Corrected interpretation

The TEST point pattern remains C > B > A in concordance and C > A > B in Top-1/MRR. However, dependence-aware uncertainty is wider because seven risk sets are additional observations from events already represented in TEST and four controls connect two event IDs. The defensible conclusion is therefore narrower than the historical **MULTIMODAL TEMPORAL SIGNAL** verdict: on this small 2022 TEST, fusion C has a positive point advantage over B on all primary metrics, but overlap-component inference supports that advantage only for MRR. There is no overlap-component evidence that C exceeds A on any primary metric, nor that B exceeds A.

For poster or paper language, do not say that C significantly beats B across Top-1, MRR, and concordance. A precise statement is: “Among 23 TEST risk sets grouped into 15 event-plus-shared-row overlap components, fusion improved over EO-only by 0.062 MRR (component-clustered 95% CI 0.006 to 0.137), while Top-1 and concordance intervals included zero.” This is conditional risk-set discrimination, not calibrated population fire risk.

## Validation and provenance

Both runners hash-gate their frozen inputs, validate row/risk-set/event/component/case counts, require finite A/B/C scores, reproduce all historical model and paired point estimates to `1e-12`, use explicit identifier grouping rather than positional joins, and write outputs atomically. Two consecutive runs of each analysis produced identical output hashes. The component runner additionally hash-gates the completed event-repair paired output, so it cannot silently compare against a changed event analysis.

Frozen inputs:

- `artifacts/step22/test_predictions.parquet`: `1f821787f3ebcd97eddc2c9f2e457f690009182dff50339b25bc33b4ed723d51`
- `artifacts/step22/frozen_temporal_panel.csv`: `c4c9a495b04569fc3c9a4c3963502e2a19365a10e96bba228a0464493b4b293f`
- `artifacts/step22/bootstrap.csv`: `0e2203d55a8cdbf576d84501872e8fcb0213860ecd873159d81cdd3edcfd6eeb`

Append-only repair outputs:

- `scripts/run_step22_event_clustered_reanalysis.py`
- `artifacts/step22_event_clustered_reanalysis/model_metrics_event_clustered.csv`
- `artifacts/step22_event_clustered_reanalysis/paired_differences_event_clustered.csv`
- `artifacts/step22_event_clustered_reanalysis/old_vs_new_ci.csv`
- `artifacts/step22_event_clustered_reanalysis/event_mapping.csv`
- `artifacts/step22_event_clustered_reanalysis/tie_handling_summary.csv`
- `artifacts/step22_event_clustered_reanalysis/bootstrap_replicates.parquet`
- `artifacts/step22_event_clustered_reanalysis/method_manifest.json`
- `scripts/run_step22_overlap_component_sensitivity.py`
- `artifacts/step22_overlap_component_sensitivity/model_metrics_component_clustered.csv`
- `artifacts/step22_overlap_component_sensitivity/paired_differences_component_clustered.csv`
- `artifacts/step22_overlap_component_sensitivity/event_vs_component_ci.csv`
- `artifacts/step22_overlap_component_sensitivity/component_membership.csv`
- `artifacts/step22_overlap_component_sensitivity/component_counts.csv`
- `artifacts/step22_overlap_component_sensitivity/cross_event_shared_rows.csv`
- `artifacts/step22_overlap_component_sensitivity/bootstrap_replicates.parquet`
- `artifacts/step22_overlap_component_sensitivity/method_manifest.json`

## Remaining caveats

Only 15 overlap components support the authoritative TEST intervals, and one event supplies five risk sets; percentile bootstrap limits are therefore coarse and sensitive to individual components. The component rule absorbs every explicit shared `source_row_id`, but it cannot guarantee independence against unrecorded latent geographic or physical-event relationships. Finally, this is a statistical reanalysis of the same opened 2022 TEST, not a new confirmatory holdout.
