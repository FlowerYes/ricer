# Step 10 — Full 2020+ confirmatory A/B/C benchmark

This was an entirely local analysis. No EO service was contacted and no embedding was regenerated. The entire prior 19,117-row exploratory EO cohort was excluded.

The frozen geography-controlled matched cohort contained 4,738 TRAIN, 1,892 VALIDATION, and 4,398 TEST rows. TEST used 6 geographically held-out 1.5-degree supergroups and 2021–2022 observations after a temporal embargo. One-to-one fire/background matching used TRAIN-derived sea-distance quartiles, year/month or season, and static-context distance. Same-label 10 km/14-day components were inverse-size weighted during fitting; no component crossed a split.

VALIDATION geography diagnostics passed before A/B development. The final TEST coordinate-only G PR/ROC was 0.519530/0.511966. Dynamic A was 0.507662/0.532570; frozen Prithvi B was 0.548127/0.534503; validation-selected late fusion C was 0.525714/0.549119. The fusion method was `weighted_blend` and all choices were hashed before TEST was evaluated once.

Paired component bootstrap B−A PR-AUC was 0.040465 (95% CI -0.036956, 0.153202); C−A was 0.018051 (-0.009785, 0.068675); C−B was -0.022414 (-0.107426, 0.042486).

The EO timing audit passed for all 4,398 TEST rows: every sequence had four unique acquisitions in [D−90,D), no D/post-D imagery, and at least five-day spacing. Label-permutation controls were A PR/ROC 0.471759/0.447866 and B 0.554894/0.560708.

Risk-score bands are descriptive relative wildfire susceptibility bands in an artificial matched cohort, not calibrated population probabilities. Fire fractions from Very Low through Very High were 0.455, 0.545, 0.388, 0.611, 0.545; monotonic=False.

Geographic-shortcut verdict: **GEOGRAPHIC SHORTCUT CONTROL PASSED — DYNAMIC/EO SIGNAL REMAINS**.

Scientific verdict: **A. NO SIGNAL AFTER GEOGRAPHIC CONTROL**.

Point estimates were modest, every requested paired improvement 95% CI included zero, and the permuted-B TEST score did not fall below frozen B. This is a conservative confirmatory interpretation; no model, prediction, threshold, metric, or TEST row was changed.
