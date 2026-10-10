# Wildfire-Prithvi scientific-record recovery

Recovered on 2026-10-10 after the research VM became unreachable.

## Contents

This repository contains the eight requested scientific-record files, preserving their original project-relative layout:

- `reports/POSTER_SAFE_RESULTS.md`
- `reports/RESEARCH_GAUNTLET_REPAIRED.md`
- `reports/STATISTICAL_INFERENCE_LEDGER.md`
- `reports/step22_event_clustered_reanalysis.md`
- `reports/fine_scale_geography_audit.md`
- `reports/step29_nested_selection_reanalysis.md`
- `PRIMARY_STUDY_STEP22.md`
- `RESULTS.md`

## Recovery method

The files were mechanically restored from exact file contents and sequential patches captured in the original Codex rollout/session history. Existing macOS iCloud placeholder files were not modified or used as substitutes.

Seven files match the authoritative SHA-256 values recorded before VM access was lost. `RESULTS.md` matches the authoritative SHA-256 for its first 19,111 bytes; its recovered full-file SHA-256 is also independently present in the prior session record.

See `recovery/2026-10-10/SHA256SUMS.txt` for full-file checksums and `recovery/2026-10-10/RESULTS_PREFIX_SHA256.txt` for the independently verified `RESULTS.md` prefix. Run the checksum verification from the repository root.

## Integrity status

- Requested files recovered: **8 of 8**
- Authoritative full-file SHA-256 matches: **7 of 7 files with recorded full hashes**
- `RESULTS.md` authoritative prefix match: **PASS**
- Recovered files are resident local files, not dataless placeholders: **PASS**
