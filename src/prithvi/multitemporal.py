"""Deterministic multi-temporal HLS selection and cache utilities."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from .eo_retrieval import Observation, SceneChip, evaluate_item, sha256_file


@dataclass
class TemporalSelection:
    frames: list[SceneChip]
    audit: list[dict[str, Any]]


def _item_datetime(item: Any) -> datetime:
    value = item.datetime
    if value is None:
        raise ValueError(f"STAC item {item.id} has no datetime")
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def separated(acquisition: datetime, selected: list[SceneChip], minimum_days: int) -> bool:
    return all(abs((acquisition.date() - frame.acquisition_time.date()).days) >= minimum_days for frame in selected)


def select_temporal_frames(
    catalog: Any,
    observation: Observation,
    eo_config: dict[str, Any],
    num_frames: int,
    minimum_separation_days: int,
) -> TemporalSelection:
    """S30-first, L30-fill selection; labels are intentionally not an argument."""

    target = datetime.combine(datetime.fromisoformat(observation.target_date).date(), time.min, timezone.utc)
    start = target - timedelta(days=int(eo_config["lookback_days"]))
    point = {"type": "Point", "coordinates": [observation.longitude, observation.latitude]}
    selected: list[SceneChip] = []
    audit: list[dict[str, Any]] = []
    for collection in eo_config["collection_priority"]:
        items = list(
            catalog.search(
                collections=[collection],
                intersects=point,
                datetime=f"{start.isoformat()}/{target.isoformat()}",
            ).items()
        )
        items = [item for item in items if start <= _item_datetime(item) < target]
        items.sort(key=lambda item: (-_item_datetime(item).timestamp(), item.id))
        for item in items:
            if not separated(_item_datetime(item), selected, minimum_separation_days):
                audit.append(
                    {
                        "collection": collection,
                        "product_id": item.id,
                        "acquisition_time": _item_datetime(item).isoformat(),
                        "status": "rejected_spacing",
                        "valid_fraction": "",
                        "cloud_fraction": "",
                        "reason": f"less than {minimum_separation_days} days from a selected frame",
                    }
                )
                continue
            try:
                chip = evaluate_item(item, observation, eo_config)
                acceptable = (
                    chip.valid_fraction >= float(eo_config["min_valid_fraction"])
                    and chip.cloud_fraction <= float(eo_config["max_cloud_fraction"])
                )
                audit.append(
                    {
                        "collection": collection,
                        "product_id": item.id,
                        "acquisition_time": chip.acquisition_time.isoformat(),
                        "status": "selected" if acceptable else "rejected_quality",
                        "valid_fraction": chip.valid_fraction,
                        "cloud_fraction": chip.cloud_fraction,
                        "reason": "" if acceptable else "fixed sample-local Fmask/spectral threshold",
                    }
                )
                if acceptable:
                    selected.append(chip)
                    if len(selected) == num_frames:
                        return TemporalSelection(sorted(selected, key=lambda frame: frame.acquisition_time), audit)
            except Exception as exc:
                audit.append(
                    {
                        "collection": collection,
                        "product_id": item.id,
                        "acquisition_time": _item_datetime(item).isoformat(),
                        "status": "asset_error",
                        "valid_fraction": "",
                        "cloud_fraction": "",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
    return TemporalSelection(sorted(selected, key=lambda frame: frame.acquisition_time), audit)


def canonical_cache_key(
    chip: SceneChip,
    observation: Observation,
    contract_version: int,
    chip_pixels: int,
    archive_provider: str = "diagnostic_planetary_computer_hls_v2",
) -> str:
    payload = {
        "archive_provider": archive_provider,
        "collection": chip.collection,
        "product_id": chip.product_id,
        "acquisition_timestamp": chip.acquisition_time.isoformat(),
        "center_longitude": round(observation.longitude, 8),
        "center_latitude": round(observation.latitude, 8),
        "chip_height": chip_pixels,
        "chip_width": chip_pixels,
        "native_crs": str(chip.crs),
        "band_assets": chip.band_assets,
        "qa_asset": "Fmask",
        "eo_contract_version": contract_version,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_cached_frame(
    chip: SceneChip,
    observation: Observation,
    cache_root: Path,
    eo_config: dict[str, Any],
    contract_version: int = 1,
    archive_provider: str = "diagnostic_planetary_computer_hls_v2",
) -> dict[str, Any]:
    key = canonical_cache_key(
        chip,
        observation,
        contract_version,
        int(eo_config["chip_pixels"]),
        archive_provider=archive_provider,
    )
    directory = cache_root / chip.collection / chip.product_id / key
    directory.mkdir(parents=True, exist_ok=True)
    reflectance_path = directory / "reflectance.tif"
    fmask_path = directory / "fmask.tif"
    if reflectance_path.exists() and fmask_path.exists():
        try:
            with rasterio.open(reflectance_path) as image, rasterio.open(fmask_path) as mask:
                valid_hit = (
                    image.tags().get("cache_key") == key
                    and mask.tags().get("cache_key") == key
                    and (image.count, image.height, image.width) == (6, int(eo_config["chip_pixels"]), int(eo_config["chip_pixels"]))
                    and (mask.count, mask.height, mask.width) == (1, int(eo_config["chip_pixels"]), int(eo_config["chip_pixels"]))
                )
            if valid_hit:
                return {
                    "cache_key": key,
                    "local_chip": str(reflectance_path),
                    "local_fmask": str(fmask_path),
                    "chip_sha256": sha256_file(reflectance_path),
                    "fmask_sha256": sha256_file(fmask_path),
                    "chip_bytes": reflectance_path.stat().st_size,
                    "fmask_bytes": fmask_path.stat().st_size,
                    "cache_hit": True,
                }
        except (OSError, rasterio.errors.RasterioError):
            pass
        stamp = str(int(datetime.now(timezone.utc).timestamp()))
        if reflectance_path.exists():
            reflectance_path.replace(directory / f"reflectance.corrupt-{stamp}.tif")
        if fmask_path.exists():
            fmask_path.replace(directory / f"fmask.corrupt-{stamp}.tif")
    temporary_reflectance = directory / "reflectance.tif.tmp"
    temporary_fmask = directory / "fmask.tif.tmp"
    common = {
        "driver": "GTiff",
        "height": chip.data.shape[1],
        "width": chip.data.shape[2],
        "crs": chip.crs,
        "transform": chip.transform,
        "compress": "deflate",
    }
    with rasterio.open(
        temporary_reflectance,
        "w",
        count=6,
        dtype="int16",
        nodata=int(eo_config["nodata_value"]),
        predictor=2,
        **common,
    ) as dst:
        dst.write(chip.data)
        for index, name in enumerate(eo_config["canonical_band_order"], start=1):
            dst.set_band_description(index, name)
        dst.update_tags(product_id=chip.product_id, collection=chip.collection, cache_key=key)
    with rasterio.open(
        temporary_fmask,
        "w",
        count=1,
        dtype="uint8",
        nodata=int(eo_config["fill_fmask_value"]),
        **common,
    ) as dst:
        dst.write(chip.fmask, 1)
        dst.set_band_description(1, "HLS Fmask")
        dst.update_tags(product_id=chip.product_id, collection=chip.collection, cache_key=key)
    temporary_reflectance.replace(reflectance_path)
    temporary_fmask.replace(fmask_path)
    return {
        "cache_key": key,
        "local_chip": str(reflectance_path),
        "local_fmask": str(fmask_path),
        "chip_sha256": sha256_file(reflectance_path),
        "fmask_sha256": sha256_file(fmask_path),
        "chip_bytes": reflectance_path.stat().st_size,
        "fmask_bytes": fmask_path.stat().st_size,
        "cache_hit": False,
    }


def stack_inputs(inputs: list[Any]) -> Any:
    """Chronologically concatenate validated T1 inputs into one Tn input."""

    if not inputs:
        raise ValueError("At least one temporal frame is required")
    import torch

    location = inputs[0].location_coords
    if any(not torch.equal(item.location_coords, location) for item in inputs[1:]):
        raise ValueError("All temporal frames must use identical location metadata")
    pixels = torch.cat([item.pixels for item in inputs], dim=2)
    temporal = torch.cat([item.temporal_coords for item in inputs], dim=1)
    valid_patches = torch.cat([item.valid_patch_mask for item in inputs], dim=1)
    if not torch.all(temporal[:, 1:, 0] * 1000 + temporal[:, 1:, 1] > temporal[:, :-1, 0] * 1000 + temporal[:, :-1, 1]):
        raise ValueError("Temporal metadata is not strictly chronological")
    return type(inputs[0])(
        pixels=pixels,
        temporal_coords=temporal,
        location_coords=location,
        valid_patch_mask=valid_patches,
        valid_fraction=float(np.mean([item.valid_fraction for item in inputs])),
    )
