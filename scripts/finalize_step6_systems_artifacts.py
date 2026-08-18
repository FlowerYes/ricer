#!/usr/bin/env python3
"""Finalize derived statistics from the bounded Step 6 systems artifacts."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json  # noqa: E402


def main() -> None:
    path = ROOT / "artifacts/step6/systems_investigation.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    representative = payload["native_cog"]["representative_assets"]
    block_width = int(representative["HLSS30_2.0"]["Fmask"]["block_width"])
    block_height = int(representative["HLSS30_2.0"]["Fmask"]["block_height"])
    if block_width != 256 or block_height != 256:
        raise ValueError("Unexpected native HLS block geometry")
    if not payload.get("native_cog_byte_model_finalized"):
        for era in payload["theoretical_block_reuse"].values():
            for group in era.values():
                group["independent_uncompressed_block_bytes"] //= 4
                group["fetch_once_uncompressed_block_bytes"] //= 4
        payload["dry_run_scheduler"]["maximum_one_product_uncompressed_working_set_bytes"] //= 4
        payload["native_cog_byte_model_finalized"] = True

    plan = pd.read_parquet(payload["dry_run_scheduler"]["plan_path"])
    window_counts: Counter[tuple[int, str, str]] = Counter()
    for row in plan.itertuples(index=False):
        for source_row_id in json.loads(row.source_row_ids):
            window_counts[(int(source_row_id), str(row.product_id), str(row.asset))] += 1
    grouped: dict[str, Counter[int]] = {"Fmask": Counter(), "spectral": Counter()}
    for (_, _, asset), blocks in window_counts.items():
        grouped["Fmask" if asset == "Fmask" else "spectral"][blocks] += 1
    payload["native_cog"]["window_native_block_count_distribution"] = {
        group: {
            "logical_asset_windows": sum(counter.values()),
            "mean_blocks_per_window": (
                sum(blocks * count for blocks, count in counter.items()) / sum(counter.values())
                if counter else 0.0
            ),
            "counts": {str(blocks): count for blocks, count in sorted(counter.items())},
        }
        for group, counter in grouped.items()
    }
    total_refs = sum(
        item["native_block_references"]
        for era in payload["theoretical_block_reuse"].values()
        for item in era.values()
    )
    total_unique = sum(
        item["unique_product_asset_blocks"]
        for era in payload["theoretical_block_reuse"].values()
        for item in era.values()
    )
    payload["theoretical_block_reuse"]["all_eras_all_assets"] = {
        "native_block_references": total_refs,
        "unique_product_asset_blocks": total_unique,
        "native_block_reuse_factor": total_refs / total_unique,
        "theoretical_request_reduction_fraction": 1 - total_unique / total_refs,
    }
    atomic_json(path, payload)
    print(json.dumps({
        "block_geometry": [block_width, block_height],
        "window_blocks": payload["native_cog"]["window_native_block_count_distribution"],
        "overall_reuse": payload["theoretical_block_reuse"]["all_eras_all_assets"],
        "max_product_working_bytes": payload["dry_run_scheduler"]["maximum_one_product_uncompressed_working_set_bytes"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
