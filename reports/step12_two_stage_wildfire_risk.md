# Step 12 — Two-stage wildfire risk architecture

The frozen TEST set was evaluated exactly once using the predeclared G, D, E, GD, GE,
and GDE models. No model, feature, weight, split, threshold, coefficient, bootstrap
procedure, risk cutoff, EO contract, or imagery changed after TEST was opened.

TEST PR-AUC/ROC-AUC: G 0.970208/0.979664;
D 0.516418/0.490327;
E 0.856590/0.900181;
GD 0.898663/0.891665;
GE 0.970389/0.981889;
GDE 0.876075/0.859471.

Step 12B found zero row/label mismatches and clean global fixed-model XGBoost and
logistic-regression permutation nulls. All scores remain relative susceptibility under
the observed case/background construction, not absolute population probabilities.

Verdict: **STATIC SUSCEPTIBILITY DOMINATES**.
