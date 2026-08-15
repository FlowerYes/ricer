# Step 3 — Leakage-safe Prithvi EO smoke test

## Executive summary

Step 3 succeeded. The immutable parquet retained the required SHA-256
`266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e`. The original
24-row sample was confirmed to be entirely in the primary spatiotemporal training
partition. A deterministic, label-independent scene selector retrieved 24 small,
strictly pre-event HLS S30 v2.0 chips. All chips passed preprocessing before model
loading, and the frozen base-pretrained Prithvi-EO-2.0 Tiny-TL encoder produced 24
finite, distinct 192-dimensional embeddings.

The operational sample retained five original 2020 observations and replaced 19
historical observations because the selected Planetary Computer HLS v2 STAC
collections expose a 2020-forward archive. The immutable Step 2 sample was not
changed; every replacement is recorded separately. No validation/test row, post-event
image, classifier, fine-tuning, or full-dataset retrieval was used.

## Official Prithvi model/documentation consulted

The implementation was based on current official sources rather than remembered
interfaces:

- [IBM/NASA Prithvi-EO-2.0 Tiny-TL model card](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL)
- [Tiny-TL model configuration](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL/blob/main/config.json)
- [Tiny-TL official inference example](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL/blob/main/inference.py)
- [Prithvi-EO-2.0 100M-TL model card](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL)
- [Prithvi-EO-2.0 300M-TL model card](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL)
- [NASA-IMPACT Prithvi-EO-2.0 repository](https://github.com/NASA-IMPACT/Prithvi-EO-2.0)
- [Official TerraTorch repository](https://github.com/torchgeo/terratorch) and
  [quick-start documentation](https://torchgeo.org/terratorch/1.2.10/guide/quick_start/)
- [NASA HLS v2 user guide](https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf)
- Planetary Computer STAC collection records for
  [HLS S30](https://planetarycomputer.microsoft.com/api/stac/v1/collections/hls2-s30) and
  [HLS L30](https://planetarycomputer.microsoft.com/api/stac/v1/collections/hls2-l30)

The model card documents HLS v2 at 30 m and the six-channel order Blue, Green, Red,
Narrow NIR, SWIR1, SWIR2. The model configuration supplies a 224-pixel spatial size,
`[1,16,16]` temporal/spatial patch size, 192-dimensional Tiny encoder, temporal and
location coordinate encodings, and channel normalization statistics. The installed
TerraTorch source was also inspected to confirm the backbone output and metadata
shapes.

## Selected model and rationale

| Candidate | Published scale | TL metadata | Encoder width | Smoke-test decision |
|---|---:|---|---:|---|
| Prithvi-EO-2.0-tiny-TL | 5M parameters | time + location | 192 | Selected |
| Prithvi-EO-2.0-100M-TL | 100M parameters | time + location | 768 | Considered; not downloaded |
| Prithvi-EO-2.0-300M-TL | 300M parameters | time + location | 1024 | Considered; not downloaded |

Tiny-TL is the smallest base-pretrained TL model and is sufficient to prove the full
EO-to-embedding path while exercising the date/location metadata available in this
project. The larger checkpoints would add download and compute without answering a
new Step 3 question, so only Tiny-TL was downloaded. No burn-scar or other downstream
fine-tuned checkpoint was used.

Exact checkpoint identity:

- model ID: `ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL`
- Hugging Face revision: `335eadc2c45ad5abe7bd307223e1c48c5b60c41b`
- checkpoint: `Prithvi_EO_V2_tiny_TL.pt`
- checkpoint SHA-256: `d47326db9bad502b611f73e3e3f3a0e68b7b82640d67c22c795417f7209f8d70`
- checkpoint size: 129,258,736 bytes
- official loading path: TerraTorch `BACKBONE_REGISTRY`, with the resolved checkpoint
  supplied to `prithvi_eo_v2_tiny_tl`

The Hugging Face configuration describes four pretraining frames, while the current
TerraTorch 1.2.11 Tiny-TL registry defaults to one frame and the temporal patch size is
one. The official inference code also accepts a different number of timestamps with a
distribution-shift warning. This experiment deliberately uses one pre-event image per
observation, tensor `B,C,T,H,W = 1,6,1,224,224`. It is supported by the encoder path but
is a limitation relative to four-frame pretraining and must be revisited before scaling.

## GPU/runtime status

`nvidia-smi` and PyTorch preflight succeeded without system changes:

- GPU: NVIDIA GeForce RTX 5090, 32,607 MiB
- driver: 595.84
- PyTorch: 2.13.0+cu130
- `torch.cuda.is_available()`: `True`
- PyTorch CUDA runtime: 13.0
- inference device/dtype: CUDA / float32

Installed direct/runtime versions relevant to this step include TerraTorch 1.2.11,
TorchGeo 0.9.0, torchvision 0.28.0, rasterio 1.5.1, pystac-client 0.9.0,
planetary-computer 1.0.0, pandas 3.0.5, PyArrow 21.0.0, and huggingface-hub 1.27.0.
TorchGeo is explicitly pinned to 0.9.0 because TerraTorch 1.2.11 did not import against
the newly released TorchGeo 0.10.0 interface. No driver, CUDA toolkit, kernel, or system
Python was modified.

## EO source comparison

| Source | Prithvi representation match | Sentinel information | Bands/QA | Decision |
|---|---|---|---|---|
| HLS S30 v2.0 | Native Prithvi pretraining family, 30 m | Yes, harmonized Sentinel-2 | Required six bands + Fmask | Primary |
| HLS L30 v2.0 | Native Prithvi pretraining family, 30 m | No; Landsat | Required six bands + Fmask | Deterministic fallback |
| Sentinel-2 L2A | Requires construction of Prithvi representation | Yes | Required bands exist, but mixed native resolutions and non-HLS preprocessing | Not selected |

Direct Sentinel-2 L2A would require a documented 10/20 m resampling, HLS-style
spectral harmonization/BRDF handling, QA conversion, and careful scaling. HLS S30
already supplies Sentinel-2 information in the product family used for Prithvi
pretraining. HLS L30 was retained as a compatible fallback. No selected S30 slot
exhausted its acceptable candidates, so the L30 fallback was not invoked.

## Selected EO source

All 24 operational observations use `hls2-s30` HLS S30 v2.0 from the Planetary
Computer STAC API. There are 23 unique product IDs because two spatially distinct
observations can legitimately use different windows from the same acquisition. Stable
STAC collection/item URLs and IDs, not expiring signed asset URLs, are stored in the
manifest.

## Historical coverage limitations

The Step 2 sample spans 2013–2020, but the selected Planetary Computer HLS v2 STAC
collection records expose 2020-forward coverage. This is a limitation of the chosen
reproducible endpoint, not a claim that all NASA HLS holdings begin in 2020. Nineteen
original rows dated before the endpoint interval were recorded as
`not_queried_archive_unavailable`. They remain unchanged in
`artifacts/prithvi_smoke_sample.csv` and were deterministically replaced from the
primary training partition within the same class/season strata and Step 2 hash order.

The resulting operational sample has 24 rows, 12 per class, all four seasons, 10
spatial groups, 23 target dates, and only year 2020. This proves the technical path but
does not preserve historical diversity; resolving a reproducible authenticated archive
for earlier HLS dates is a prerequisite for broad retrieval.

## Pre-event imagery selection rule

The rule was fixed in `configs/step3_prithvi.yaml` before retrieval:

1. Interpret the unresolved Step 2 cutoff conservatively as the start of target day D.
2. Search only `[D-45 days, D)` and filter again in Python to enforce acquisition time
   strictly before target-day start.
3. Search HLS S30 first. Within S30, sort by acquisition time descending and product ID
   ascending; take the nearest candidate that passes sample-local QA.
4. Search HLS L30 by the same rule only if no S30 candidate passes.
5. Never widen the window and never use D or a later image.

Labels are absent from the scene selection, band loading, preprocessing, encoder, and
pooling interfaces. Labels are used only to preserve the already-approved class/season
stratification when an original audit slot requires a training-row replacement.

Selected images are 1–22 days before their target (mean 6.79, median 4.5); all are
strictly pre-event and inside the fixed window.

## Cloud/QA handling

The HLS v2 Fmask byte was decoded per the official HLS guide. Fill value 255 was
invalid. Bits 0–4 (cirrus, cloud, adjacent cloud/shadow, cloud shadow, snow/ice) were
rejected; bit 5 water remained a valid land/water reflectance class. `cloud_fraction`
counts bits 0–3 among non-fill pixels. A spectral pixel was usable only if Fmask-clear
and finite/non-nodata in all six required bands.

The same thresholds were applied to every class and observation:

- minimum usable fraction: 0.90
- maximum cloud-like fraction: 0.10

Across the 24 selected chips, usable fraction was 0.92349–1.00000 (mean 0.99076) and
cloud fraction was 0.00000–0.07651 (mean 0.00656). The retrieval audit contains 61
records: 24 selected candidates, 18 quality rejections, and 19 originals not queried
because they predate the endpoint archive. There were no asset-read failures.

For a bias check on the retrieval process, mean usable fraction was 0.99362 for
controls and 0.98789 for fire rows; mean cloud fraction was 0.00638 and 0.00675,
respectively. These are QA diagnostics only, not model-performance comparisons.

## Spatial chip design

Each chip is a native HLS 224×224-pixel window centered to the sample point's nearest
native grid location. At 30 m this is a 6.72 km × 6.72 km footprint. The even pixel
dimension implies at most a half-pixel centering asymmetry. No spatial resampling or
reprojection was performed. Assets remained on their source UTM grids (zones 29N and
30N); exact CRS and affine transform are stored per row. Six-band reflectance and the
original one-band Fmask were written separately as compressed GeoTIFFs.

The EO directory contains 48 TIFFs (24 six-band chips + 24 Fmask chips) totaling
10,582,282 bytes, so no complete scene was downloaded.

## Band mapping

| Canonical Prithvi channel | HLS S30 asset | HLS L30 fallback asset |
|---|---|---|
| Blue | B02 | B02 |
| Green | B03 | B03 |
| Red | B04 | B04 |
| Narrow NIR | B8A | B05 |
| SWIR1 | B11 | B06 |
| SWIR2 | B12 | B07 |

Every selected chip has exactly these six channels in canonical order. NDVI was not
used or substituted, and no band was fabricated.

## Scaling and preprocessing

HLS surface reflectance is stored as scaled integer DN with scale factor 0.0001 and
nodata -9999. The selected checkpoint's published mean/std values are in the scaled
integer domain, so the loader retains raw HLS DN and applies channel-wise z-scoring:

- mean: `[1087, 1342, 1433, 2734, 1958, 1363]`
- std: `[2248, 2179, 2178, 1850, 1242, 1049]`

Rejected/nodata pixels are set to zero in normalized space (channel-mean imputation).
All 24 inputs passed the preprocessing-only gate before model loading. Shapes were
uniform at `(1,6,1,224,224)`, all values were finite, temporal metadata was `(1,1,2)`,
and location metadata was `(1,2)`.

Temporal metadata is `[year, day-of-year]` and geographic metadata is
`[latitude, longitude]`, following TerraTorch's `TemporalEncoder` and
`LocationEncoder` implementations. Acquisition time—not target time—is used for the
temporal metadata.

## Successful vs failed smoke samples

- Original sample: 24/24 valid, training-only audit rows
- Originals directly usable from selected endpoint: 5
- Documented replacements: 19
- Operational rows with acceptable pre-event imagery: 24/24
- Unusable operational rows: 0
- Selected source: 24 S30, 0 L30

The full original-to-replacement mapping is in
`artifacts/eo_smoke_replacements.csv`; the original Step 2 sample is preserved.

## Prithvi input tensor shape

`(batch, channels, time, height, width) = (1, 6, 1, 224, 224)`, float32 after
normalization.

## Encoder output structure

TerraTorch's frozen encoder returned a one-element feature list for requested final
block index 11. Its tensor shape was `(1,197,192)`: one CLS token followed by 196
spatial tokens on a 14×14 patch grid. Gradients were disabled and the model remained
in evaluation mode.

## Pooling strategy

Primary pooling is the mean of final-layer spatial patch tokens, excluding CLS, whose
corresponding 16×16 input patch is at least 50% usable by Fmask and six-band validity.
This retains 182–196 patch tokens per chip. It was selected because it explicitly
summarizes the valid spatial context and does not assume that the MAE CLS token was
trained as a downstream classification representation. CLS was calculated only as an
architecture diagnostic (mean norm 16.0222) and was not saved as the primary feature.

## Embedding dimension

The output contains 24 embeddings × 192 float32 values. All values are finite, every
row has positive within-vector variance, all 24 vectors are unique, and norms are
12.4045–15.0442 with mean 13.3449. No label-separability or classifier metric was
calculated.

## Runtime and memory

- measured inference total: 0.23245 s for 24 observations
- mean per observation: 0.00969 s
- observed range: 0.00191–0.18724 s (the maximum includes first-call warm-up)
- peak CUDA memory allocated after model load/reset: 60,955,648 bytes (~58.1 MiB)
- embedding parquet size: 27,766 bytes

These numbers are a functionality smoke test, not a throughput benchmark.

## Determinism results

Three samples were inferred repeatedly in eval/inference mode with fixed seeds,
cuDNN benchmarking disabled, deterministic cuDNN requested, and TF32 disabled. The
maximum absolute difference was exactly 0.0 for all three. Each manifest row records
the local chip and Fmask SHA-256; tests recompute both hashes and enforce one row-to-chip
mapping.

## Metadata sanity check

The official backbone supports omitted metadata because coordinate embeddings are
conditionally added. On three samples, correct acquisition-date/location metadata was
compared with both metadata tensors omitted. Primary embedding L2 differences were
`0.0007576`, `0.0004963`, and `0.0008936`, confirming that the TL metadata path is
active. This is only a wiring diagnostic and says nothing about predictive quality.

## Leakage verification

- Source SHA-256 was checked before retrieval and again in the final tests.
- All operational source rows join to `train` in the primary spatiotemporal manifest.
- Every acquisition timestamp is before target-day start; days-before-target is
  positive for all 24.
- No D or post-D fallback is implemented.
- One configuration and selection function applies to both labels.
- `is_fire` is not accepted by the scene selector, preprocessor, or encoder API.
- Temporal metadata comes from EO acquisition date, not the target/event date.
- Only base-pretrained Tiny-TL encoder representations were used.
- The immutable parquet and original Step 2 smoke sample were not modified.

The full suite result is `24 passed` (1.81 s). The only warning is a third-party
Planetary Computer/Pydantic deprecation notice.

## Files downloaded

- 24 native 224×224 six-band HLS S30 chips
- 24 matching 224×224 HLS Fmask chips
- one Tiny-TL checkpoint, 129,258,736 bytes, in the Hugging Face cache

No complete EO scene, L30 asset, larger Prithvi checkpoint, validation/test imagery,
or full-dataset imagery was downloaded.

## Files created/modified

Created:

- `configs/step3_prithvi.yaml`
- `src/prithvi/__init__.py`
- `src/prithvi/eo_retrieval.py`
- `src/prithvi/preprocessing.py`
- `src/prithvi/encoder.py`
- `scripts/run_step3_retrieval.py`
- `scripts/run_step3_embeddings.py`
- `tests/test_step3_prithvi.py`
- `artifacts/prithvi_smoke_sample_step3.csv`
- `artifacts/eo_smoke_acquisitions.csv`
- `artifacts/eo_smoke_manifest.csv`
- `artifacts/eo_smoke_retrieval_audit.csv`
- `artifacts/eo_smoke_replacements.csv`
- `artifacts/eo_smoke/` (48 small GeoTIFFs)
- `artifacts/prithvi_smoke_preprocessing_validation.json`
- `artifacts/prithvi_smoke_embedding_metrics.json`
- `artifacts/prithvi_smoke_embeddings.parquet`
- `reports/step3_prithvi_smoke_test.md`

Modified:

- `requirements.txt`
- `requirements-lock.txt`

## Remaining blockers

1. The source coordinate CRS, timezone, within-day event time, point footprint, and
   negative-control provenance remain unresolved from Steps 1–2.
2. The chosen STAC endpoint does not preserve the sample's pre-2020 historical
   diversity; a reproducible older HLS access path must be selected and audited.
3. Single-timestamp inference is technically supported but differs from the four-frame
   pretraining description. Multi-temporal input design must be specified before scale.
4. This smoke test establishes engineering/scientific validity of the path, not whether
   these embeddings improve wildfire occurrence prediction.
5. Before scale, retrieval missingness and QA distributions must be measured by target,
   year, station, and split without using evaluation imagery for development.

## Recommendation for Step 4

Do not scale retrieval yet. First resolve the historical HLS archive and temporal
input policy, then freeze a versioned EO contract that includes endpoint, archive
coverage, time/cutoff semantics, one-versus-multiple timestamps, QA thresholds,
replacement/missingness rules, and chip footprint. After that, run a separately
approved, bounded retrieval-planning study on training data only. Step 3 intentionally
stops before any XGBoost training, classifier fitting, performance metric, fine-tuning,
or Step 4 execution.
