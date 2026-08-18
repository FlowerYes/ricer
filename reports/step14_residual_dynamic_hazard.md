# Step 14 — Baseline susceptibility plus residual dynamic hazard

This local-only experiment used a grouped cross-fitted static baseline and explicit
XGBoost logistic base margins during both residual training and inference. Only
feature-policy-approved dynamic variables and existing frozen Prithvi embeddings were
used. No EO retrieval or model fine-tuning occurred.

TEST G PR/ROC/log-loss/Brier: 0.884180/
0.909380/
0.472186/
0.151563.

Verdict: **STATIC SUSCEPTIBILITY ONLY**. Predictions remain relative risk under an unvalidated sampled
background construction and must not be interpreted causally or as population ignition
probabilities.
