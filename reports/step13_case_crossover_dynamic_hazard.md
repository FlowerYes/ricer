# Step 13 — Same-location case-crossover feasibility gate

## Decision

**STOPPED: reliable same-location identity could not be established.** No risk-set
split was frozen, no model was trained, and no TEST set was created or opened.

The existing 2020+ embedding cohort contains 104,068 rows and
55,428 confirmed-fire rows. `row_id` is unique. Exact observation
coordinates are also effectively unique (104,066 IDs), and no exact
coordinate contains both a fire and non-fire observation.

Weather-station coordinates define 24 physical stations, but they do not define the
EO observation location: a station represents a median 3,256
distinct observation centers, and observation-to-station distance is
30.1 km at the median, 123.6
km at p95, and 243.0 km at maximum. Matching on station would
therefore leave major static geography differences inside each risk set.

The permitted tight fallback was also infeasible. A 0.005-degree cell (maximum observed
span 0.785 km) reduced
55,428 fire rows to 2,570 episodes and
only 33 matched sets after the frozen-style ±14-day
exclusion and tier hierarchy. Every set had exactly one control; year counts were
{'2020': 18, '2021': 9, '2022': 6}. A 0.010-degree cell yielded only
53 sets with one to two controls and already permitted
spans up to 1.569 km.

These samples cannot support the requested temporal TRAIN/VALIDATION/TEST ranking,
fusion, bootstrap, conditional-odds, and susceptibility-interaction analyses.
Broadening location matching further would contradict the Step 13 design and recreate
the geographic shortcut. The experiment therefore stops at the mandatory location
gate, as required.
