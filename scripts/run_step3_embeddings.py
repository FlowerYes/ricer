#!/usr/bin/env python3
"""Validate preprocessing, then extract frozen Tiny-TL encoder embeddings."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.encoder import PrithviEncoder  # noqa: E402
from prithvi.preprocessing import PrithviInput, load_prithvi_input  # noqa: E402


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def prepare(row: Any, config: dict[str, Any]) -> PrithviInput:
    return load_prithvi_input(
        ROOT / row.local_chip,
        ROOT / row.local_fmask,
        str(row.eo_acquisition_date),
        float(row.latitude),
        float(row.longitude),
        config["eo"],
        config["model"],
    )


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def write_embedding_parquet(rows: list[dict[str, Any]], output: Path, dimension: int) -> None:
    matrix = np.stack([row.pop("embedding") for row in rows]).astype(np.float32)
    arrays = {key: pa.array([row[key] for row in rows]) for key in rows[0]}
    arrays["embedding"] = pa.FixedSizeListArray.from_arrays(pa.array(matrix.reshape(-1)), dimension)
    table = pa.table(arrays)
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output, compression="zstd")


def run(config: dict[str, Any]) -> None:
    manifest = pd.read_csv(ROOT / config["eo"]["manifest"]).sort_values("source_row_id")
    if len(manifest) != 24:
        raise ValueError(f"Expected 24 usable manifest rows, got {len(manifest)}")

    # Hard gate: all EO chips pass preprocessing before checkpoint/model loading.
    prepared: list[tuple[Any, PrithviInput]] = []
    shapes: set[tuple[int, ...]] = set()
    valid_fractions: list[float] = []
    valid_patch_counts: list[int] = []
    for row in manifest.itertuples(index=False):
        inputs = prepare(row, config)
        if not torch.isfinite(inputs.pixels).all():
            raise ValueError(f"Nonfinite tensor for source_row_id={row.source_row_id}")
        shapes.add(tuple(inputs.pixels.shape))
        valid_fractions.append(inputs.valid_fraction)
        valid_patch_counts.append(int(inputs.valid_patch_mask.sum()))
        prepared.append((row, inputs))

    preprocessing_metrics = {
        "status": "passed_before_model_load",
        "sample_count": len(prepared),
        "tensor_shapes": [list(shape) for shape in sorted(shapes)],
        "all_finite": True,
        "band_order": config["eo"]["canonical_band_order"],
        "valid_fraction_min": min(valid_fractions),
        "valid_fraction_max": max(valid_fractions),
        "valid_patch_count_min": min(valid_patch_counts),
        "valid_patch_count_max": max(valid_patch_counts),
        "temporal_metadata_shape": list(prepared[0][1].temporal_coords.shape),
        "location_metadata_shape": list(prepared[0][1].location_coords.shape),
    }
    preprocessing_path = ROOT / config["model"]["preprocessing_metrics"]
    preprocessing_path.write_text(json.dumps(preprocessing_metrics, indent=2) + "\n", encoding="utf-8")
    print(f"preprocessing_passed count={len(prepared)} shape={sorted(shapes)}", flush=True)

    encoder = PrithviEncoder(config["model"])
    if encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(encoder.device)

    output_rows: list[dict[str, Any]] = []
    embeddings: list[np.ndarray] = []
    cls_embeddings: list[np.ndarray] = []
    inference_seconds: list[float] = []
    token_shapes: set[tuple[int, ...]] = set()
    for row, inputs in prepared:
        synchronize()
        started = time.perf_counter()
        embedding, cls_embedding, token_shape = encoder.encode(
            inputs.pixels,
            inputs.temporal_coords,
            inputs.location_coords,
            inputs.valid_patch_mask,
        )
        synchronize()
        elapsed = time.perf_counter() - started
        if not np.isfinite(embedding).all() or float(np.var(embedding)) <= 0:
            raise ValueError(f"Invalid embedding for source_row_id={row.source_row_id}")
        embeddings.append(embedding)
        cls_embeddings.append(cls_embedding)
        inference_seconds.append(elapsed)
        token_shapes.add(token_shape)
        output_rows.append(
            {
                "source_row_id": int(row.source_row_id),
                "is_fire": int(row.is_fire),
                "eo_acquisition_date": str(row.eo_acquisition_date),
                "model_id": config["model"]["model_id"],
                "model_revision": encoder.checkpoint.revision,
                "pooling_method": config["model"]["pooling_method"],
                "embedding": embedding,
            }
        )

    matrix = np.stack(embeddings)
    if np.unique(matrix, axis=0).shape[0] != len(matrix):
        raise ValueError("At least two observations produced identical embeddings")

    repeat_differences: list[float] = []
    metadata_differences: list[float] = []
    for _, inputs in prepared[:3]:
        repeated, _, _ = encoder.encode(
            inputs.pixels,
            inputs.temporal_coords,
            inputs.location_coords,
            inputs.valid_patch_mask,
        )
        baseline, _, _ = encoder.encode(
            inputs.pixels,
            inputs.temporal_coords,
            inputs.location_coords,
            inputs.valid_patch_mask,
        )
        repeat_differences.append(float(np.max(np.abs(repeated - baseline))))
        omitted, _, _ = encoder.encode(inputs.pixels, None, None, inputs.valid_patch_mask)
        metadata_differences.append(float(np.linalg.norm(baseline - omitted)))

    dimension = int(matrix.shape[1])
    write_embedding_parquet(output_rows, ROOT / config["model"]["output_embeddings"], dimension)
    norms = np.linalg.norm(matrix, axis=1)
    cls_matrix = np.stack(cls_embeddings)
    peak_memory = int(torch.cuda.max_memory_allocated(encoder.device)) if encoder.device.type == "cuda" else 0
    metrics = {
        "sample_count": len(matrix),
        "model_id": config["model"]["model_id"],
        "model_revision": encoder.checkpoint.revision,
        "checkpoint_filename": config["model"]["checkpoint_filename"],
        "checkpoint_sha256": encoder.checkpoint.sha256,
        "checkpoint_size_bytes": encoder.checkpoint.size_bytes,
        "registry_name": config["model"]["registry_name"],
        "device": str(encoder.device),
        "dtype": "torch.float32",
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in [
                "terratorch",
                "torchgeo",
                "rasterio",
                "pystac-client",
                "planetary-computer",
                "huggingface-hub",
            ]
        },
        "input_tensor_shape": list(prepared[0][1].pixels.shape),
        "encoder_token_shapes": [list(shape) for shape in sorted(token_shapes)],
        "embedding_dimension": dimension,
        "pooling_method": config["model"]["pooling_method"],
        "embedding_all_finite": bool(np.isfinite(matrix).all()),
        "all_row_variances_positive": bool(np.all(np.var(matrix, axis=1) > 0)),
        "unique_embedding_count": int(np.unique(matrix, axis=0).shape[0]),
        "embedding_mean_norm": float(np.mean(norms)),
        "embedding_norm_min": float(np.min(norms)),
        "embedding_norm_max": float(np.max(norms)),
        "inference_seconds_total": float(np.sum(inference_seconds)),
        "inference_seconds_mean": float(np.mean(inference_seconds)),
        "inference_seconds_min": float(np.min(inference_seconds)),
        "inference_seconds_max": float(np.max(inference_seconds)),
        "peak_gpu_memory_bytes": peak_memory,
        "repeat_sample_count": 3,
        "repeat_max_abs_differences": repeat_differences,
        "repeat_max_abs_difference": max(repeat_differences),
        "metadata_ablation_sample_count": 3,
        "metadata_ablation_l2_differences": metadata_differences,
        "metadata_ablation_all_changed": bool(all(value > 0 for value in metadata_differences)),
        "cls_diagnostic_mean_norm": float(np.linalg.norm(cls_matrix, axis=1).mean()),
    }
    metrics_path = ROOT / config["model"]["embedding_metrics"]
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(
        f"embedding_complete count={len(matrix)} dim={dimension} device={encoder.device} "
        f"mean_seconds={np.mean(inference_seconds):.4f} peak_bytes={peak_memory}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/step3_prithvi.yaml")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
