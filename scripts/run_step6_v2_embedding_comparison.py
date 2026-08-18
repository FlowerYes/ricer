#!/usr/bin/env python3
"""Bounded v1-v2 representation comparison on existing Step 5 pilot rows."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.authenticated_hls import (  # noqa: E402
    authenticated_raster_access,
    planetary_computer_candidate,
    planetary_computer_raster_access,
)
from prithvi.encoder import PrithviEncoder  # noqa: E402
from prithvi.eo_retrieval import Observation  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.multitemporal import stack_inputs  # noqa: E402
from prithvi.v2_pipeline import (  # noqa: E402
    candidate_from_product_row,
    read_spectral_window,
    spectral_input,
)


OUTPUT = ROOT / "artifacts/step6/v1_vs_v2_embedding_comparison.csv"
SUMMARY = ROOT / "artifacts/step6/v1_vs_v2_embedding_summary.json"


def split_pipe(value: Any) -> list[str]:
    return [] if not str(value) else str(value).split("|")


def percentile(values: pd.Series, q: float) -> float:
    return float(np.percentile(values.to_numpy(dtype=float), q))


def main() -> None:
    step6 = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text())
    contract = yaml.safe_load((ROOT / step6["eo_contract"]).read_text())
    step3 = yaml.safe_load((ROOT / step6["step3_config"]).read_text())
    model = dict(step3["model"]) | {"num_frames": 4, "input_shape": [1, 6, 4, 224, 224]}
    comparison = pd.read_csv(ROOT / "artifacts/step6/v1_vs_v2_t4_comparison.csv")
    v1_embeddings = pd.read_parquet(ROOT / "artifacts/step5_t4_embeddings.parquet")
    frames = pd.read_csv(ROOT / "artifacts/step5_true_t4_frames.csv")
    comparison = comparison.merge(
        v1_embeddings[["source_row_id", "t4_embedding"]], on="source_row_id", how="inner"
    )
    comparison = comparison[
        comparison.v1_t4_available.astype(bool) & comparison.v2_t4_available.astype(bool)
    ].sort_values(["shared_frames", "source_row_id"])
    if comparison.empty:
        raise RuntimeError("No paired Step 5 embeddings have valid v1 and v2 T4 sequences")

    local_chip = {
        (int(row.source_row_id), str(row.product_id)): ROOT / str(row.local_chip)
        for row in frames.itertuples(index=False)
    }
    state = sqlite3.connect(f"file:{ROOT / step6['state']['database']}?mode=ro", uri=True)
    state.row_factory = sqlite3.Row
    pc_access = planetary_computer_raster_access()
    nasa_access = None
    encoder = PrithviEncoder(model)
    retrieval = dict(step6["retrieval"])
    output: list[dict[str, Any]] = []
    remote_asset_opens = 0
    cached_frame_reads = 0
    started = time.perf_counter()
    try:
        for row in comparison.itertuples(index=False):
            source_row_id = int(row.source_row_id)
            observation_row = state.execute(
                "SELECT latitude,longitude,target_date FROM row_state WHERE source_row_id=?",
                (source_row_id,),
            ).fetchone()
            observation = Observation(
                source_row_id,
                float(observation_row["latitude"]),
                float(observation_row["longitude"]),
                str(observation_row["target_date"]),
            )
            inputs = []
            remote_frames = 0
            for product_id in split_pipe(row.v2_product_ids):
                product = state.execute(
                    "SELECT * FROM products WHERE product_id=?", (product_id,)
                ).fetchone()
                if product is None:
                    raise KeyError(product_id)
                candidate = candidate_from_product_row(product)
                path = local_chip.get((source_row_id, product_id))
                if path is not None and path.is_file():
                    with rasterio.open(path) as source:
                        data = source.read()
                    cached_frame_reads += 1
                else:
                    if candidate.acquisition_time.year >= 2020:
                        resolved = planetary_computer_candidate(candidate)
                        access = pc_access
                    else:
                        if nasa_access is None:
                            nasa_access = authenticated_raster_access()
                        resolved = candidate
                        access = nasa_access
                    last_error = None
                    for attempt in range(3):
                        try:
                            result = read_spectral_window(
                                resolved, observation, contract, access, retrieval
                            )
                            data = result.data
                            remote_asset_opens += result.logical_asset_opens
                            remote_frames += 1
                            break
                        except Exception as exc:  # bounded transient retry
                            last_error = exc
                            if attempt == 2:
                                raise
                            time.sleep(2 ** attempt)
                    else:  # pragma: no cover
                        raise RuntimeError("unreachable") from last_error
                inputs.append(spectral_input(data, candidate, observation, contract, model))
            stacked = stack_inputs(inputs)
            if tuple(stacked.pixels.shape) != (1, 6, 4, 224, 224):
                raise ValueError("v2 T4 tensor shape changed")
            if encoder.device.type == "cuda":
                torch.cuda.synchronize()
            v2_embedding, _, _ = encoder.encode(
                stacked.pixels,
                stacked.temporal_coords,
                stacked.location_coords,
                stacked.valid_patch_mask,
            )
            if encoder.device.type == "cuda":
                torch.cuda.synchronize()
            v1_embedding = np.asarray(row.t4_embedding, dtype=np.float32)
            if v1_embedding.shape != (192,) or v2_embedding.shape != (192,):
                raise ValueError("Frozen embedding dimension changed")
            if not np.isfinite(v1_embedding).all() or not np.isfinite(v2_embedding).all():
                raise ValueError("Non-finite paired embedding")
            norm1 = float(np.linalg.norm(v1_embedding))
            norm2 = float(np.linalg.norm(v2_embedding))
            output.append(
                {
                    "source_row_id": source_row_id,
                    "year": int(row.year),
                    "shared_frames": int(row.shared_frames),
                    "exact_t4_sequence_match": bool(row.exact_t4_sequence_match),
                    "v1_product_ids": str(row.v1_product_ids),
                    "v2_product_ids": str(row.v2_product_ids),
                    "remote_v2_frames": remote_frames,
                    "cosine_similarity": float(np.dot(v1_embedding, v2_embedding) / (norm1 * norm2)),
                    "l2_distance": float(np.linalg.norm(v1_embedding - v2_embedding)),
                    "norm_difference": norm2 - norm1,
                    "pearson_correlation": float(np.corrcoef(v1_embedding, v2_embedding)[0, 1]),
                    "v1_embedding_dimension": 192,
                    "v2_embedding_dimension": 192,
                    "finite": True,
                }
            )
        result = pd.DataFrame(output).sort_values(["shared_frames", "source_row_id"])
        result.to_csv(OUTPUT, index=False)
        strata = {}
        for overlap, group in result.groupby("shared_frames", sort=True):
            strata[str(int(overlap))] = {
                "rows": len(group),
                "median_cosine_similarity": float(group.cosine_similarity.median()),
                "mean_cosine_similarity": float(group.cosine_similarity.mean()),
                "median_l2_distance": float(group.l2_distance.median()),
            }
        median = float(result.cosine_similarity.median())
        interpretation = "strong" if median >= 0.95 else "moderate" if median >= 0.90 else "weak"
        summary = {
            "rows": len(result),
            "mean_cosine_similarity": float(result.cosine_similarity.mean()),
            "median_cosine_similarity": median,
            "p10_cosine_similarity": percentile(result.cosine_similarity, 10),
            "p90_cosine_similarity": percentile(result.cosine_similarity, 90),
            "mean_l2_distance": float(result.l2_distance.mean()),
            "median_l2_distance": float(result.l2_distance.median()),
            "mean_pearson_correlation": float(result.pearson_correlation.mean()),
            "interpretation": interpretation,
            "predeclared_bands": {
                "strong": "median cosine >= 0.95",
                "moderate": "0.90 <= median cosine < 0.95",
                "weak": "median cosine < 0.90",
            },
            "by_shared_frames": strata,
            "cached_v1_frame_reuse": cached_frame_reads,
            "new_remote_spectral_frames": int(result.remote_v2_frames.sum()),
            "remote_spectral_asset_opens": remote_asset_opens,
            "elapsed_seconds": time.perf_counter() - started,
            "scientific_difference_in_comparison": (
                "v2 uses metadata cloud QA before retrieval and spectral-nodata-only pixel masking; "
                "v1 uses local pixel Fmask for scene acceptance and invalid-pixel masking"
            ),
            "contains_credentials": False,
            "contains_signed_urls": False,
        }
        atomic_json(SUMMARY, summary)
        print(json.dumps(summary, sort_keys=True))
    finally:
        state.close()
        pc_access.close()
        if nasa_access is not None:
            nasa_access.close()
        for name in ("EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN"):
            os.environ.pop(name, None)


if __name__ == "__main__":
    main()
