# EO Contract v1 to v2 Migration Note

`eo_contract_v1` is unchanged and remains the bounded, high-rigor pixel-Fmask reference validated in Step 5. `eo_contract_v2` is approved only for scalable 2020+ production from the existing materialized Step 6 candidate database.

The only scientific mechanism changed is QA/scene selection and its unavoidable pixel-mask consequence:

- v1 remotely reads local Fmask for candidate scene acceptance and uses Fmask plus spectral nodata for invalid-pixel masking.
- v2 accepts/ranks scenes locally using non-target-derived granule cloud metadata (finite and <=10%) plus six-band asset presence, retrieves only the selected four spectral stacks, and masks spectral nodata only.

Unchanged dimensions are `[D-90,D)`, no D/post-D imagery, T4, >=5-day spacing, S30 preference/L30 fallback, 224×224 native HLS chips, canonical six-band order, normalization, frozen Tiny-TL, acquisition/location metadata, final non-CLS token mean pooling, and 192-D float32 embeddings.

The bounded validation found 80.00% eligibility agreement, 29.15% exact T4 agreement among both-eligible rows, a median 3/4 shared frames, and median embedding cosine similarity 0.999704 (p10 0.995671, p90 1.000000). The complete-row 8-worker benchmark achieved 3,822.33 rows/hour without errors or throttling, projecting 27.23 hours for 104,068 eligible 2020+ rows.

This migration does not authorize a population launch, pre-2020 processing, or model training.
