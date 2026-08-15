#!/usr/bin/env python3
"""Run the bounded train-only T1 versus T4 engineering experiment."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.encoder import PrithviEncoder  # noqa: E402
from prithvi.eo_retrieval import Observation, open_catalog  # noqa: E402
from prithvi.multitemporal import select_temporal_frames, stack_inputs, write_cached_frame  # noqa: E402
from prithvi.preprocessing import load_prithvi_input  # noqa: E402


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def deterministic_order(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    keys = frame["source_row_id"].map(lambda value: hashlib.sha256(f"{seed}:{int(value)}".encode()).hexdigest())
    return frame.assign(_order=keys).sort_values(["_order", "source_row_id"]).drop(columns="_order")


def assert_train_only(frame: pd.DataFrame, split_path: Path) -> None:
    con = duckdb.connect()
    con.register("sample", frame[["source_row_id"]])
    wrong = con.execute(
        "SELECT count(*) FROM sample s JOIN read_csv_auto(?,header=true) m "
        "ON s.source_row_id=m.source_row_id WHERE m.split<>'train'",
        [str(split_path)],
    ).fetchone()[0]
    con.close()
    if wrong:
        raise ValueError(f"Temporal experiment includes {wrong} non-training rows")


def relative(path: str) -> str:
    return str(Path(path).relative_to(ROOT))


def preprocess_frames(frame_rows: pd.DataFrame, step3: dict[str, Any], contract: dict[str, Any]) -> tuple[Any, Any]:
    items = []
    ordered = frame_rows.sort_values("frame_index")
    for row in ordered.itertuples(index=False):
        items.append(
            load_prithvi_input(
                ROOT / row.local_chip,
                ROOT / row.local_fmask,
                str(row.eo_acquisition_date),
                float(row.latitude),
                float(row.longitude),
                step3["eo"],
                step3["model"],
            )
        )
    t4 = stack_inputs(items)
    t1 = items[-1]
    if tuple(t4.pixels.shape) != tuple(contract["preprocessing"]["expected_tensor_shape"]):
        raise ValueError(f"Unexpected T4 shape {tuple(t4.pixels.shape)}")
    return t1, t4


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def infer_mode(prepared: list[tuple[int, Any]], model_config: dict[str, Any]) -> tuple[list[np.ndarray], dict[str, Any]]:
    encoder = PrithviEncoder(model_config)
    if encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(encoder.device)
    embeddings: list[np.ndarray] = []
    times: list[float] = []
    token_shapes: set[tuple[int, ...]] = set()
    for _, inputs in prepared:
        sync()
        started = time.perf_counter()
        embedding, _, token_shape = encoder.encode(
            inputs.pixels,
            inputs.temporal_coords,
            inputs.location_coords,
            inputs.valid_patch_mask,
        )
        sync()
        times.append(time.perf_counter() - started)
        embeddings.append(embedding)
        token_shapes.add(token_shape)
    repeats = []
    for _, inputs in prepared[:3]:
        first, _, _ = encoder.encode(inputs.pixels, inputs.temporal_coords, inputs.location_coords, inputs.valid_patch_mask)
        second, _, _ = encoder.encode(inputs.pixels, inputs.temporal_coords, inputs.location_coords, inputs.valid_patch_mask)
        repeats.append(float(np.max(np.abs(first - second))))
    matrix = np.stack(embeddings)
    metrics = {
        "device": str(encoder.device),
        "input_shape": list(prepared[0][1].pixels.shape),
        "temporal_metadata_shape": list(prepared[0][1].temporal_coords.shape),
        "token_shapes": [list(shape) for shape in sorted(token_shapes)],
        "embedding_dimension": int(matrix.shape[1]),
        "all_finite": bool(np.isfinite(matrix).all()),
        "all_row_variances_positive": bool(np.all(np.var(matrix, axis=1) > 0)),
        "mean_seconds": float(np.mean(times)),
        "median_seconds": float(np.median(times)),
        "total_seconds": float(np.sum(times)),
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(encoder.device)) if encoder.device.type == "cuda" else 0,
        "repeat_max_abs_differences": repeats,
        "repeat_max_abs_difference": max(repeats),
    }
    del encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embeddings, metrics


def write_embeddings(path: Path, identifiers: list[int], t1: list[np.ndarray], t4: list[np.ndarray]) -> None:
    t1_matrix, t4_matrix = np.stack(t1).astype(np.float32), np.stack(t4).astype(np.float32)
    table = pa.table(
        {
            "source_row_id": pa.array(identifiers, type=pa.int64()),
            "t1_embedding": pa.FixedSizeListArray.from_arrays(pa.array(t1_matrix.reshape(-1)), t1_matrix.shape[1]),
            "t4_embedding": pa.FixedSizeListArray.from_arrays(pa.array(t4_matrix.reshape(-1)), t4_matrix.shape[1]),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")


def run(study: dict[str, Any], step3: dict[str, Any], contract: dict[str, Any]) -> None:
    source = ROOT / study["source_parquet"]
    if file_sha256(source) != study["source_sha256"]:
        raise SystemExit("STOP: immutable source SHA-256 mismatch")
    settings = study["temporal_experiment"]
    sample = pd.read_csv(ROOT / settings["source_sample"])
    assert_train_only(sample, ROOT / study["primary_split"])
    sample = deterministic_order(sample, int(study["random_seed"]))

    eo_config = dict(step3["eo"])
    eo_config["stac_api"] = settings["stac_endpoint"]
    eo_config["lookback_days"] = int(study["catalog"]["lookback_days"])
    catalog = open_catalog(settings["stac_endpoint"])
    cache_root = ROOT / settings["cache_directory"]
    desired_rows = int(settings["desired_rows"])
    selected_manifest: list[dict[str, Any]] = []
    candidate_audit: list[dict[str, Any]] = []
    selected_count = 0

    for record in sample.to_dict("records"):
        observation = Observation(
            int(record["source_row_id"]),
            float(record["latitude"]),
            float(record["longitude"]),
            str(record["target_date"]),
        )
        selection = select_temporal_frames(
            catalog,
            observation,
            eo_config,
            int(settings["num_frames"]),
            int(settings["minimum_frame_separation_days"]),
        )
        candidate_audit.append(
            {
                "source_row_id": observation.source_row_id,
                "target_date": observation.target_date,
                "acceptable_frame_count": len(selection.frames),
                "candidate_audit_count": len(selection.audit),
                "status": "t4_available" if len(selection.frames) == int(settings["num_frames"]) else "insufficient_frames_unavailable",
                "reason": "" if len(selection.frames) == int(settings["num_frames"]) else "fewer than four fixed-rule frames; no padding or duplication",
            }
        )
        if len(selection.frames) != int(settings["num_frames"]):
            continue
        for frame_index, chip in enumerate(selection.frames):
            cached = write_cached_frame(chip, observation, cache_root, eo_config, int(contract["contract_version"]))
            target_date = pd.Timestamp(record["target_date"]).date()
            acquisition_date = chip.acquisition_time.date()
            selected_manifest.append(
                {
                    "source_row_id": observation.source_row_id,
                    "is_fire": int(record["is_fire"]),
                    "year": int(record["year"]),
                    "season": record["season"],
                    "spatial_group": record["spatial_group"],
                    "target_date": observation.target_date,
                    "latitude": observation.latitude,
                    "longitude": observation.longitude,
                    "frame_index": frame_index,
                    "product_id": chip.product_id,
                    "collection": chip.collection,
                    "eo_acquisition_time": chip.acquisition_time.isoformat(),
                    "eo_acquisition_date": acquisition_date.isoformat(),
                    "days_before_target": (target_date - acquisition_date).days,
                    "valid_fraction": chip.valid_fraction,
                    "cloud_fraction": chip.cloud_fraction,
                    **(cached | {"local_chip": relative(cached["local_chip"]), "local_fmask": relative(cached["local_fmask"])}),
                }
            )
        selected_count += 1
        print(f"temporal_row={observation.source_row_id} frames=4 selected={selected_count}/{desired_rows}", flush=True)
        if selected_count == desired_rows:
            break
    if selected_count != desired_rows:
        raise RuntimeError(f"Only {selected_count} rows supported T4; expected {desired_rows}")

    frames = pd.DataFrame(selected_manifest).sort_values(["source_row_id", "frame_index"])
    audit = pd.DataFrame(candidate_audit)
    frames_path = ROOT / settings["frame_manifest"]
    audit_path = ROOT / settings["candidate_audit"]
    frames_path.parent.mkdir(parents=True, exist_ok=True)
    frames.to_csv(frames_path, index=False)
    audit.to_csv(audit_path, index=False)

    t1_inputs: list[tuple[int, Any]] = []
    t4_inputs: list[tuple[int, Any]] = []
    identifiers = sorted(frames.source_row_id.unique())
    for source_row_id in identifiers:
        t1, t4 = preprocess_frames(frames[frames.source_row_id == source_row_id], step3, contract)
        if not torch.isfinite(t1.pixels).all() or not torch.isfinite(t4.pixels).all():
            raise ValueError("Nonfinite temporal experiment tensor")
        t1_inputs.append((int(source_row_id), t1))
        t4_inputs.append((int(source_row_id), t4))

    t1_config = dict(step3["model"]) | {"num_frames": 1, "input_shape": [1, 6, 1, 224, 224]}
    t4_config = dict(step3["model"]) | {"num_frames": 4, "input_shape": [1, 6, 4, 224, 224]}
    t1_embeddings, t1_metrics = infer_mode(t1_inputs, t1_config)
    t4_embeddings, t4_metrics = infer_mode(t4_inputs, t4_config)
    write_embeddings(ROOT / settings["embeddings"], identifiers, t1_embeddings, t4_embeddings)
    cache_bytes = int(frames.drop_duplicates("cache_key")["chip_bytes"].sum() + frames.drop_duplicates("cache_key")["fmask_bytes"].sum())
    metrics = {
        "sample_count": len(identifiers),
        "selection_rule": "S30 acceptable frames first, L30 fill, nearest-first, >=5-day spacing, chronological model order",
        "lookback_days": int(study["catalog"]["lookback_days"]),
        "num_frames": int(settings["num_frames"]),
        "minimum_frame_separation_days": int(settings["minimum_frame_separation_days"]),
        "frame_count": len(frames),
        "unique_product_count": int(frames.product_id.nunique()),
        "collection_counts": frames.collection.value_counts().to_dict(),
        "days_before_target_min": int(frames.days_before_target.min()),
        "days_before_target_max": int(frames.days_before_target.max()),
        "cache_bytes": cache_bytes,
        "t1": t1_metrics,
        "t4": t4_metrics,
        "runtime_ratio_basis": "median per-row latency to reduce first-call GPU warm-up distortion",
        "t4_to_t1_runtime_ratio": t4_metrics["median_seconds"] / t1_metrics["median_seconds"],
        "t4_to_t1_peak_memory_ratio": t4_metrics["peak_gpu_memory_bytes"] / t1_metrics["peak_gpu_memory_bytes"],
        "insufficient_frame_rows_observed": int((audit.status == "insufficient_frames_unavailable").sum()),
        "fewer_frame_behavior": "unavailable; no padding, duplication, interpolation, or post-target fallback",
    }
    metrics_path = ROOT / settings["metrics"]
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, default=ROOT / "configs/step4_study.yaml")
    parser.add_argument("--step3", type=Path, default=ROOT / "configs/step3_prithvi.yaml")
    parser.add_argument("--contract", type=Path, default=ROOT / "configs/eo_contract_v1.yaml")
    args = parser.parse_args()
    run(load_yaml(args.study), load_yaml(args.step3), load_yaml(args.contract))


if __name__ == "__main__":
    main()
