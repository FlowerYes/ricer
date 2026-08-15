#!/usr/bin/env python3
"""Repeat protected retrieval, selection, preprocessing, and inference for 8 rows."""

from __future__ import annotations

import hashlib
import atexit
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from prithvi.authenticated_hls import authenticated_raster_access, evaluate_candidate, inspect_authentication  # noqa: E402
from prithvi.encoder import PrithviEncoder  # noqa: E402
from prithvi.eo_retrieval import Observation  # noqa: E402
from prithvi.multitemporal import stack_inputs  # noqa: E402
from prithvi.preprocessing import load_prithvi_input  # noqa: E402
from run_step5_authenticated_pilot import (  # noqa: E402
    assert_runtime_secrets_not_persisted,
    atomic_json,
    cache_selected,
    process_observation,
)


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main() -> None:
    config = load_yaml(ROOT / "configs/step5_fmask_pilot.yaml")
    contract = load_yaml(ROOT / config["eo_contract"])
    step3 = load_yaml(ROOT / config["step3_config"])
    if not inspect_authentication().available:
        raise SystemExit("AUTHENTICATION FAILED")
    assert_runtime_secrets_not_persisted()
    try:
        filesystem = authenticated_raster_access()
        atexit.register(filesystem.close)
    except Exception:
        raise SystemExit("AUTHENTICATION FAILED") from None
    print("Earthdata authentication: SUCCESS", flush=True)

    sample = pd.read_csv(ROOT / config["sample"]["output"])
    frames = pd.read_csv(ROOT / config["retrieval"]["frame_manifest"])
    embedding_table = pq.read_table(ROOT / config["embedding_pilot"]["output"]).to_pandas()
    selected_ids = [int(value) for value in embedding_table.source_row_id.iloc[:8]]
    stored_embeddings = {
        int(row.source_row_id): np.asarray(row.t4_embedding, dtype=np.float32)
        for row in embedding_table.itertuples(index=False)
    }
    encoder = PrithviEncoder(dict(step3["model"]) | {"num_frames": 4, "input_shape": [1, 6, 4, 224, 224]})
    results: list[dict[str, Any]] = []
    last_query = [0.0]

    for source_row_id in selected_ids:
        row = sample.loc[sample.source_row_id == source_row_id].iloc[0]
        observation = Observation(source_row_id, float(row.latitude), float(row.longitude), str(row.target_date))
        try:
            selected, _, availability, timing = process_observation(
                observation, contract, config, filesystem, last_query
            )
        except Exception:
            raise SystemExit("REPRODUCIBILITY RETRIEVAL FAILED") from None
        if len(selected) != 4:
            raise ValueError("Previously successful row no longer has four selected frames")
        full_retrieval = dict(config["retrieval"])
        full_retrieval["population_fmask_only"] = False
        full_selected = [
            evaluate_candidate(item.candidate, observation, contract, filesystem, full_retrieval)
            for item in selected
        ]
        if any(not item.accepted or item.chip is None for item in full_selected):
            raise ValueError("Previously embedded row no longer passes full-chip validation")
        expected = frames[frames.source_row_id == source_row_id].sort_values("frame_index")
        products = [item.candidate.product_id for item in selected]
        dates = [item.candidate.acquisition_time.date().isoformat() for item in selected]
        product_match = products == expected.product_id.astype(str).tolist()
        date_match = dates == expected.eo_acquisition_date.astype(str).tolist()
        cache_rows, _ = cache_selected(full_selected, observation, contract, step3, config)
        cache = pd.DataFrame(cache_rows).sort_values("frame_index")
        chip_checksum_match = cache.chip_sha256.tolist() == expected.chip_sha256.astype(str).tolist()
        fmask_checksum_match = cache.fmask_sha256.tolist() == expected.fmask_sha256.astype(str).tolist()

        inputs = []
        for cache_row in cache.itertuples(index=False):
            inputs.append(
                load_prithvi_input(
                    Path(cache_row.local_chip),
                    Path(cache_row.local_fmask),
                    cache_row.eo_acquisition_date,
                    observation.latitude,
                    observation.longitude,
                    step3["eo"],
                    step3["model"],
                )
            )
        stacked_a = stack_inputs(inputs)
        inputs_repeat = [
            load_prithvi_input(
                Path(cache_row.local_chip),
                Path(cache_row.local_fmask),
                cache_row.eo_acquisition_date,
                observation.latitude,
                observation.longitude,
                step3["eo"],
                step3["model"],
            )
            for cache_row in cache.itertuples(index=False)
        ]
        stacked_b = stack_inputs(inputs_repeat)
        preprocessing_exact = torch.equal(stacked_a.pixels, stacked_b.pixels) and torch.equal(
            stacked_a.valid_patch_mask, stacked_b.valid_patch_mask
        )
        first, _, _ = encoder.encode(
            stacked_a.pixels, stacked_a.temporal_coords, stacked_a.location_coords, stacked_a.valid_patch_mask
        )
        second, _, _ = encoder.encode(
            stacked_a.pixels, stacked_a.temporal_coords, stacked_a.location_coords, stacked_a.valid_patch_mask
        )
        repeat_difference = float(np.max(np.abs(first - second)))
        stored_difference = float(np.max(np.abs(first - stored_embeddings[source_row_id])))
        results.append(
            {
                "source_row_id": source_row_id,
                "metadata_cache_hit": bool(timing["metadata_cache_hit"]),
                "product_ids_match": product_match,
                "acquisition_dates_match": date_match,
                "frame_order_match": product_match and date_match,
                "qa_selection_match": availability["t4_available"] and all(item.accepted for item in full_selected),
                "chip_checksums_match": chip_checksum_match,
                "fmask_checksums_match": fmask_checksum_match,
                "preprocessing_exact": preprocessing_exact,
                "input_tensor_sha256": tensor_sha256(stacked_a.pixels),
                "repeat_embedding_max_abs_difference": repeat_difference,
                "stored_embedding_max_abs_difference": stored_difference,
            }
        )

    output = {
        "rows": len(results),
        "all_metadata_cache_hits": all(row["metadata_cache_hit"] for row in results),
        "all_product_ids_match": all(row["product_ids_match"] for row in results),
        "all_acquisition_dates_match": all(row["acquisition_dates_match"] for row in results),
        "all_frame_orders_match": all(row["frame_order_match"] for row in results),
        "all_qa_selections_match": all(row["qa_selection_match"] for row in results),
        "all_chip_checksums_match": all(row["chip_checksums_match"] for row in results),
        "all_fmask_checksums_match": all(row["fmask_checksums_match"] for row in results),
        "all_preprocessing_exact": all(row["preprocessing_exact"] for row in results),
        "repeat_embedding_max_abs_difference": max(row["repeat_embedding_max_abs_difference"] for row in results),
        "stored_embedding_max_abs_difference": max(row["stored_embedding_max_abs_difference"] for row in results),
        "per_row": results,
    }
    atomic_json(ROOT / "artifacts/step5_reproducibility.json", output)
    assert_runtime_secrets_not_persisted()
    print(json.dumps({key: value for key, value in output.items() if key != "per_row"}, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    finally:
        for name in ["EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"]:
            os.environ.pop(name, None)
