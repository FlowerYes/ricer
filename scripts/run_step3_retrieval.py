#!/usr/bin/env python3
"""Retrieve the deterministic 24-observation pre-event HLS smoke sample."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.eo_retrieval import (  # noqa: E402
    Observation,
    open_catalog,
    select_pre_event_scene,
    sha256_file,
    write_scene_chip,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    # Supply the API URL to the lower-level evaluator without another global.
    config["eo"]["stac_api"] = config["eo"]["stac_api"]
    return config


def validate_original_sample(sample: pd.DataFrame, primary_split: Path) -> None:
    required = {
        "source_row_id",
        "latitude",
        "longitude",
        "target_date",
        "is_fire",
        "spatial_group",
        "year",
        "season",
    }
    if set(sample.columns) != required:
        raise ValueError(f"Unexpected smoke sample columns: {sample.columns.tolist()}")
    if len(sample) != 24 or set(sample["is_fire"]) != {0, 1}:
        raise ValueError("Step 2 smoke sample must contain 24 rows and both classes")
    if set(sample["season"]) != {"winter", "spring", "summer", "autumn"}:
        raise ValueError("Step 2 smoke sample must contain all four seasons")
    if sample["source_row_id"].duplicated().any():
        raise ValueError("Step 2 smoke sample has duplicate source_row_id values")
    if not sample["latitude"].between(-90, 90).all() or not sample["longitude"].between(-180, 180).all():
        raise ValueError("Step 2 smoke sample contains invalid coordinates")
    pd.to_datetime(sample["target_date"], errors="raise")

    con = duckdb.connect()
    con.register("sample", sample[["source_row_id"]])
    wrong = con.execute(
        "SELECT count(*) FROM sample s JOIN read_csv_auto(?,header=true) m "
        "ON s.source_row_id=m.source_row_id WHERE m.split<>'train'",
        [str(primary_split)],
    ).fetchone()[0]
    con.close()
    if wrong:
        raise ValueError(f"{wrong} Step 2 smoke rows are not in the primary training partition")


def replacement_candidates(config: dict[str, Any], limit_per_stratum: int = 100) -> pd.DataFrame:
    """Apply the Step 2 hash ordering within EO-covered train/class/season strata."""

    source = ROOT / config["source"]["parquet"]
    split = ROOT / config["source"]["primary_split"]
    seed = int(config["random_seed"])
    archive_start = config["eo"]["catalog_archive_start"]
    con = duckdb.connect()
    query = f"""
        WITH candidates AS (
          SELECT m.source_row_id,d.latitude,d.longitude,
                 CAST(d.acq_date AS DATE) AS target_date,d.is_fire,
                 m.station_or_spatial_group AS spatial_group,d.year,d.season,
                 row_number() OVER (
                   PARTITION BY d.is_fire,d.season
                   ORDER BY hash(m.source_row_id,{seed})
                 ) AS replacement_rank
          FROM read_csv_auto(?,header=true) m
          JOIN read_parquet(?,file_row_number=true) d
            ON m.source_row_id=d.file_row_number
          WHERE m.split='train' AND CAST(d.acq_date AS DATE)>DATE '{archive_start}'
        )
        SELECT * FROM candidates WHERE replacement_rank<=?
        ORDER BY is_fire,season,replacement_rank
    """
    frame = con.execute(query, [str(split), str(source), limit_per_stratum]).fetchdf()
    con.close()
    frame["target_date"] = frame["target_date"].astype(str)
    return frame


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def retrieve(config: dict[str, Any]) -> None:
    source_path = ROOT / config["source"]["parquet"]
    actual_hash = sha256(source_path)
    if actual_hash != config["source"]["sha256"]:
        raise SystemExit(f"STOP: immutable source hash mismatch: {actual_hash}")

    sample_path = ROOT / config["source"]["original_sample"]
    primary_path = ROOT / config["source"]["primary_split"]
    original = pd.read_csv(sample_path)
    validate_original_sample(original, primary_path)
    candidates = replacement_candidates(config)
    catalog = open_catalog(config["eo"]["stac_api"])
    output_dir = ROOT / config["eo"]["output_directory"]
    archive_start = date.fromisoformat(config["eo"]["catalog_archive_start"])

    selected_rows: list[dict[str, Any]] = []
    acquisitions: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    replacements: list[dict[str, Any]] = []
    already_selected: set[int] = set()
    original_ids = set(original["source_row_id"].astype(int))

    for original_record in original.to_dict("records"):
        slot_id = int(original_record["source_row_id"])
        stratum = (int(original_record["is_fire"]), str(original_record["season"]))
        queue: list[tuple[dict[str, Any], str]] = []
        if date.fromisoformat(str(original_record["target_date"])) > archive_start:
            queue.append((original_record, "original"))
        else:
            audit.append(
                {
                    "source_row_id": slot_id,
                    "target_date": original_record["target_date"],
                    "collection": "",
                    "product_id": "",
                    "eo_acquisition_time": "",
                    "valid_fraction": "",
                    "cloud_fraction": "",
                    "status": "not_queried_archive_unavailable",
                    "reason": f"selected STAC HLS archive begins {archive_start.isoformat()}",
                }
            )
        pool = candidates[(candidates["is_fire"] == stratum[0]) & (candidates["season"] == stratum[1])]
        for record in pool.to_dict("records"):
            candidate_id = int(record["source_row_id"])
            if candidate_id not in original_ids and candidate_id not in already_selected:
                queue.append((record, "replacement"))

        selected: tuple[dict[str, Any], str, Any] | None = None
        for record, role in queue:
            candidate_id = int(record["source_row_id"])
            if candidate_id in already_selected:
                continue
            observation = Observation(
                candidate_id,
                float(record["latitude"]),
                float(record["longitude"]),
                str(record["target_date"]),
            )
            chip, scene_audit = select_pre_event_scene(catalog, observation, config["eo"])
            audit.extend(scene_audit)
            if chip is not None:
                selected = (record, role, chip)
                break
        if selected is None:
            raise RuntimeError(f"No acceptable pre-event HLS scene found for original slot {slot_id} / {stratum}")

        record, role, chip = selected
        source_row_id = int(record["source_row_id"])
        already_selected.add(source_row_id)
        image_path, fmask_path = write_scene_chip(chip, source_row_id, output_dir, config["eo"])
        target_date = date.fromisoformat(str(record["target_date"]))
        acquisition_date = chip.acquisition_time.date()
        days_before = (target_date - acquisition_date).days
        if days_before <= 0:
            raise RuntimeError("Internal leakage guard: selected scene is not strictly pre-event")

        operational = {
            "source_row_id": source_row_id,
            "latitude": float(record["latitude"]),
            "longitude": float(record["longitude"]),
            "target_date": str(record["target_date"]),
            "is_fire": int(record["is_fire"]),
            "spatial_group": str(record["spatial_group"]),
            "year": int(record["year"]),
            "season": str(record["season"]),
            "original_source_row_id": slot_id,
            "sample_action": "kept" if source_row_id == slot_id else "replacement",
        }
        selected_rows.append(operational)
        relative_image = str(image_path.relative_to(ROOT))
        relative_fmask = str(fmask_path.relative_to(ROOT))
        acquisition = {
            **operational,
            "eo_acquisition_time": chip.acquisition_time.isoformat(),
            "eo_acquisition_date": acquisition_date.isoformat(),
            "days_before_target": days_before,
            "product_id": chip.product_id,
            "eo_source": chip.collection,
            "valid_fraction": chip.valid_fraction,
            "cloud_fraction": chip.cloud_fraction,
            "all_required_bands": True,
            "status": "usable",
            "reason": "nearest acceptable pre-event scene in collection-priority order",
        }
        acquisitions.append(acquisition)
        manifest.append(
            acquisition
            | {
                "stac_item_url": chip.stac_item_url,
                "stac_created": chip.stac_created,
                "band_assets": ";".join(chip.band_assets),
                "canonical_band_order": ";".join(config["eo"]["canonical_band_order"]),
                "local_chip": relative_image,
                "local_fmask": relative_fmask,
                "chip_sha256": sha256_file(image_path),
                "fmask_sha256": sha256_file(fmask_path),
                "chip_crs": str(chip.crs),
                "chip_transform": ",".join(str(value) for value in tuple(chip.transform)[:6]),
                "chip_pixels": int(config["eo"]["chip_pixels"]),
                "spatial_resolution_m": int(config["eo"]["spatial_resolution_m"]),
                "resampling": "none_native_hls_grid",
                "reflectance_scale_factor": 0.0001,
                "stored_units": "HLS scaled surface-reflectance integer DN",
            }
        )
        if source_row_id != slot_id:
            replacements.append(
                {
                    "original_source_row_id": slot_id,
                    "original_target_date": original_record["target_date"],
                    "is_fire": stratum[0],
                    "season": stratum[1],
                    "replacement_source_row_id": source_row_id,
                    "replacement_target_date": record["target_date"],
                    "reason": (
                        "selected HLS STAC archive unavailable for original date"
                        if date.fromisoformat(str(original_record["target_date"])) <= archive_start
                        else "no original-row scene passed the fixed retrieval/QA rule"
                    ),
                }
            )
        print(
            f"slot={slot_id} selected={source_row_id} role={role} "
            f"scene={chip.product_id} valid={chip.valid_fraction:.3f} cloud={chip.cloud_fraction:.3f}",
            flush=True,
        )

    if len(selected_rows) != 24 or len(already_selected) != 24:
        raise RuntimeError("Operational smoke sample is not exactly 24 unique observations")

    sample_fields = list(selected_rows[0])
    acquisition_fields = list(acquisitions[0])
    manifest_fields = list(manifest[0])
    audit_fields = [
        "source_row_id",
        "target_date",
        "collection",
        "product_id",
        "eo_acquisition_time",
        "valid_fraction",
        "cloud_fraction",
        "status",
        "reason",
    ]
    replacement_fields = [
        "original_source_row_id",
        "original_target_date",
        "is_fire",
        "season",
        "replacement_source_row_id",
        "replacement_target_date",
        "reason",
    ]
    write_csv(ROOT / config["eo"]["operational_sample"], selected_rows, sample_fields)
    write_csv(ROOT / config["eo"]["acquisitions"], acquisitions, acquisition_fields)
    write_csv(ROOT / config["eo"]["manifest"], manifest, manifest_fields)
    write_csv(ROOT / config["eo"]["retrieval_audit"], audit, audit_fields)
    write_csv(ROOT / config["eo"]["replacements"], replacements, replacement_fields)

    total_bytes = sum(path.stat().st_size for path in output_dir.glob("*.tif"))
    print(f"retrieval_complete usable=24 replacements={len(replacements)} bytes={total_bytes}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/step3_prithvi.yaml")
    args = parser.parse_args()
    retrieve(load_config(args.config))


if __name__ == "__main__":
    main()
