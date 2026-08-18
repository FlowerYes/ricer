# Wildfire Prithvi disaster recovery

This repository snapshot preserves the reproducibility-critical source, configs,
tests, reports, frozen manifests, lightweight models, metrics, provenance, and
poster figures through Step 22. It intentionally does not place mutable state,
credentials, source data, raster caches, or the full embedding matrix in ordinary
Git.

The machine-readable inventory is
`artifacts/recovery_manifest.json`. It records sizes, SHA-256 checksums, Parquet
schemas and row counts, SQLite schemas and table counts, package versions, and
regeneration notes.

## Environment

- Python: 3.12.3 on the authoritative Linux VM
- Exact dependencies: `requirements-lock.txt`
- Direct dependencies: `requirements.txt`
- Frozen EO contracts: `configs/eo_contract_v1.yaml` and
  `configs/eo_contract_v2.yaml`

Recreate and verify the environment:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/pip check
.venv/bin/pytest -q
```

## VM-only critical assets

These files exceed ordinary-Git limits or are mutable checkpoint databases. Their
bytes remain on the VM; the recovery manifest contains their full metadata.

| Path | Bytes | SHA-256 | Recovery note |
|---|---:|---|---|
| `fire_dataset_v1.0.0.parquet` | 183,291,264 | `266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e` | Restore the immutable 934,586-row source and verify before use. |
| `artifacts/step9/v2_full_embeddings.parquet` | 88,313,031 | `86600556533aa183e14431a410d84ced544d4260510cf0d380cbf7f78a152402` | Restore the 104,068-row frozen 192-D embedding table or regenerate with the frozen Step 9 pipeline. |
| `artifacts/step6/retrieval_state.sqlite` | 1,894,166,528 | `dffb04a7ee1af56292ccc1595afc264a4560d069606be4e303bb23d307f6ab2c` | Restore or rebuild with the Step 6 population/state scripts. |
| `artifacts/step6/v2_bounded_state.sqlite` | 65,986,560 | `f99625ddc9e6bd0284277a452a208d1eff0d19f316c1a9f1cb622c6b827dbd56` | Restore or rebuild with the frozen bounded-v2 scripts. |
| `artifacts/step9/v2_full_state.sqlite` | 336,883,712 | `096eccf87cf721be381982cef49357cebc17affe98bf83a8837e13f936cc68bc` | Restore or rebuild with the Step 9 full-state scripts. |

The corresponding WAL files were empty at inventory time. SHM checksums and exact
database schemas/table counts are recorded in the JSON manifest. Do not restore an
old SHM file; let SQLite recreate it.

## Step 22 recovery

The frozen Step 22 inputs, split, predictions, models, metrics, bootstrap results,
permutation controls, examples, figures, and TEST-open marker are committed under
`artifacts/step22/`. The scientific report is
`reports/step22_temporal_panel_models.md`, and the pre-TEST specification is
`configs/step22_temporal_models_frozen.yaml`.

On a fresh recovery, first restore and checksum-verify the VM-only source and full
embedding artifacts. To reproduce the analysis from source in a fresh workspace:

```bash
.venv/bin/python scripts/run_step22_temporal_panel_models.py develop
.venv/bin/python scripts/run_step22_temporal_panel_models.py evaluate
```

The existing `test_2022_opened_once.json` marker is intentionally retained in this
snapshot. Never delete it merely to re-evaluate or tune against the frozen TEST.

## Recovery boundary

The GitHub backup is scientifically useful and code-complete, but disaster recovery
is partial while the five critical binaries above exist only on the VM. Their
checksums, schemas, row counts, state summaries, and regeneration paths make that
limitation explicit; they do not substitute for a second binary copy.

The exact scientific snapshot commit is stored in
`artifacts/recovery_manifest.json` after the main snapshot commit is created.
