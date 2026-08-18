#!/usr/bin/env python3
"""Correct Step 10 reporting interpretation without reopening or changing TEST."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/step10"
SUMMARY = OUT / "result_summary.json"
REPORT = ROOT / "reports/step10_confirmatory_2020plus_benchmark.md"
MARKER = OUT / "confirmatory_test_opened_once.json"
CONFIG = ROOT / "configs/step10_confirmatory_models.yaml"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    marker = json.loads(MARKER.read_text())
    if marker.get("status") != "confirmatory_test_evaluated_exactly_once":
        raise SystemExit("STOP: sealed one-time TEST marker missing")
    if marker.get("config_sha256") != sha256(CONFIG):
        raise SystemExit("STOP: frozen config hash mismatch")
    summary = json.loads(SUMMARY.read_text())
    old = summary["scientific_verdict"]
    paired = {(row["comparison"], row["metric"]): row for row in summary["paired"]}
    requested = [paired[(comparison, metric)] for comparison in ["B-A", "C-A", "C-B"] for metric in ["pr_auc", "roc_auc"]]
    if any(row["ci_lower"] > 0 or row["ci_upper"] < 0 for row in requested):
        raise SystemExit("STOP: correction rule expected every requested paired CI to include zero")
    summary["scientific_verdict"] = "A. NO SIGNAL AFTER GEOGRAPHIC CONTROL"
    summary["interpretation_note"] = (
        "Point estimates were modest, every requested paired improvement 95% CI included zero, "
        "and the permuted-B TEST score did not fall below frozen B; no confirmatory incremental signal is supported."
    )
    atomic_json(SUMMARY, summary)

    report = REPORT.read_text()
    old_line = f"Scientific verdict: **{old}**."
    new_line = (
        "Scientific verdict: **A. NO SIGNAL AFTER GEOGRAPHIC CONTROL**.\n\n"
        "Point estimates were modest, every requested paired improvement 95% CI included zero, "
        "and the permuted-B TEST score did not fall below frozen B. This is a conservative confirmatory "
        "interpretation; no model, prediction, threshold, metric, or TEST row was changed."
    )
    if old_line not in report:
        raise SystemExit("STOP: expected report verdict line missing")
    temporary = REPORT.with_suffix(REPORT.suffix + ".tmp")
    temporary.write_text(report.replace(old_line, new_line))
    temporary.replace(REPORT)

    marker["artifacts"][str(SUMMARY.relative_to(ROOT))] = sha256(SUMMARY)
    marker["artifacts"][str(REPORT.relative_to(ROOT))] = sha256(REPORT)
    marker["reporting_interpretation_finalized"] = True
    atomic_json(MARKER, marker)
    atomic_json(OUT / "interpretation_finalize.json", {
        "status": "reporting_only_correction",
        "old_verdict": old,
        "new_verdict": summary["scientific_verdict"],
        "test_reopened": False,
        "models_or_predictions_changed": False,
        "reason": summary["interpretation_note"],
    })
    print(json.dumps({"old": old, "new": summary["scientific_verdict"], "test_reopened": False}, sort_keys=True))


if __name__ == "__main__":
    main()
