"""Small-chip HLS retrieval for the Step 3 Prithvi smoke test.

Only cloud/quality flags and pre-event timing drive scene selection. Labels are
never passed to the selection or chip-construction functions.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from planetary_computer import sign_inplace
from pystac_client import Client
from rasterio.transform import Affine
from rasterio.windows import Window
from rasterio.warp import transform as transform_coordinates


@dataclass(frozen=True)
class Observation:
    source_row_id: int
    latitude: float
    longitude: float
    target_date: str


@dataclass
class SceneChip:
    product_id: str
    collection: str
    acquisition_time: datetime
    stac_created: str
    stac_item_url: str
    band_assets: list[str]
    data: np.ndarray
    fmask: np.ndarray
    valid_mask: np.ndarray
    valid_fraction: float
    cloud_fraction: float
    transform: Affine
    crs: Any


def open_catalog(stac_api: str) -> Client:
    """Open Planetary Computer STAC with per-item asset signing."""

    return Client.open(stac_api, modifier=sign_inplace)


def _bit_mask(bits: list[int]) -> int:
    return sum(1 << bit for bit in bits)


def quality_masks(fmask: np.ndarray, eo_config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return clear/valid and cloud-like masks using HLS v2 Fmask bits."""

    fill = fmask == int(eo_config["fill_fmask_value"])
    rejected = (fmask & _bit_mask(eo_config["rejected_fmask_bits"])) != 0
    cloudy = (fmask & _bit_mask(eo_config["cloud_fmask_bits"])) != 0
    return (~fill) & (~rejected), (~fill) & cloudy


def _center_window(dataset: rasterio.io.DatasetReader, latitude: float, longitude: float, size: int) -> Window:
    xs, ys = transform_coordinates("EPSG:4326", dataset.crs, [longitude], [latitude])
    row, col = dataset.index(xs[0], ys[0])
    half = size // 2
    return Window(col - half, row - half, size, size)


def _read_asset(
    href: str,
    latitude: float,
    longitude: float,
    size: int,
    fill_value: int,
    expected_crs: Any | None = None,
    expected_transform: Affine | None = None,
) -> tuple[np.ndarray, Affine, Any]:
    with rasterio.open(href) as src:
        window = _center_window(src, latitude, longitude, size)
        array = src.read(1, window=window, boundless=True, fill_value=fill_value)
        chip_transform = src.window_transform(window)
        if expected_crs is not None and src.crs != expected_crs:
            raise ValueError(f"Asset CRS mismatch: {src.crs} != {expected_crs}")
        if expected_transform is not None and not chip_transform.almost_equals(expected_transform):
            raise ValueError("Required HLS assets do not share the same native pixel grid")
        return array, chip_transform, src.crs


def _item_datetime(item: Any) -> datetime:
    value = item.datetime
    if value is None:
        raise ValueError(f"STAC item {item.id} has no acquisition datetime")
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def evaluate_item(item: Any, observation: Observation, eo_config: dict[str, Any]) -> SceneChip:
    """Read one 224-pixel QA/band window and calculate sample-local QA."""

    collection = item.collection_id
    band_assets = list(eo_config["collections"][collection]["band_assets"])
    missing = [name for name in band_assets + ["Fmask"] if name not in item.assets]
    if missing:
        raise ValueError(f"Missing required STAC assets: {missing}")

    size = int(eo_config["chip_pixels"])
    fmask, chip_transform, crs = _read_asset(
        item.assets["Fmask"].href,
        observation.latitude,
        observation.longitude,
        size,
        int(eo_config["fill_fmask_value"]),
    )
    qa_valid, cloud = quality_masks(fmask.astype(np.uint8), eo_config)

    arrays: list[np.ndarray] = []
    spectral_valid = np.ones((size, size), dtype=bool)
    nodata = int(eo_config["nodata_value"])
    for asset_name in band_assets:
        band, _, _ = _read_asset(
            item.assets[asset_name].href,
            observation.latitude,
            observation.longitude,
            size,
            nodata,
            expected_crs=crs,
            expected_transform=chip_transform,
        )
        spectral_valid &= np.isfinite(band) & (band != nodata)
        arrays.append(band.astype(np.int16, copy=False))

    valid = qa_valid & spectral_valid
    nonfill_count = int(np.count_nonzero(fmask != int(eo_config["fill_fmask_value"])))
    cloud_fraction = float(np.count_nonzero(cloud) / nonfill_count) if nonfill_count else 1.0
    valid_fraction = float(np.mean(valid))
    data = np.stack(arrays)
    data[:, ~valid] = nodata
    stable_url = f"{eo_config['stac_api']}/collections/{collection}/items/{item.id}"
    return SceneChip(
        product_id=item.id,
        collection=collection,
        acquisition_time=_item_datetime(item),
        stac_created=str(item.properties.get("created", "")),
        stac_item_url=stable_url,
        band_assets=band_assets,
        data=data,
        fmask=fmask.astype(np.uint8, copy=False),
        valid_mask=valid,
        valid_fraction=valid_fraction,
        cloud_fraction=cloud_fraction,
        transform=chip_transform,
        crs=crs,
    )


def select_pre_event_scene(
    catalog: Client,
    observation: Observation,
    eo_config: dict[str, Any],
) -> tuple[SceneChip | None, list[dict[str, Any]]]:
    """Select nearest acceptable pre-event HLS scene, S30 before L30.

    Within each collection candidates are ordered by decreasing acquisition
    time, then product ID. The first sample-local QA-compliant chip wins.
    """

    target = datetime.combine(datetime.fromisoformat(observation.target_date).date(), time.min, timezone.utc)
    start = target - timedelta(days=int(eo_config["lookback_days"]))
    audit: list[dict[str, Any]] = []
    point = {"type": "Point", "coordinates": [observation.longitude, observation.latitude]}

    for collection in eo_config["collection_priority"]:
        search = catalog.search(
            collections=[collection],
            intersects=point,
            datetime=f"{start.isoformat()}/{target.isoformat()}",
        )
        items = [item for item in search.items() if start <= _item_datetime(item) < target]
        items.sort(key=lambda item: (-_item_datetime(item).timestamp(), item.id))
        for item in items:
            base = {
                "source_row_id": observation.source_row_id,
                "target_date": observation.target_date,
                "collection": collection,
                "product_id": item.id,
                "eo_acquisition_time": _item_datetime(item).isoformat(),
            }
            try:
                chip = evaluate_item(item, observation, eo_config)
                accepted = (
                    chip.valid_fraction >= float(eo_config["min_valid_fraction"])
                    and chip.cloud_fraction <= float(eo_config["max_cloud_fraction"])
                )
                audit.append(
                    base
                    | {
                        "valid_fraction": chip.valid_fraction,
                        "cloud_fraction": chip.cloud_fraction,
                        "status": "selected" if accepted else "rejected_quality",
                        "reason": "" if accepted else "sample_local_quality_threshold",
                    }
                )
                if accepted:
                    return chip, audit
            except Exception as exc:  # retain exact failed candidate in the machine-readable audit
                audit.append(
                    base
                    | {
                        "valid_fraction": "",
                        "cloud_fraction": "",
                        "status": "asset_error",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
    return None, audit


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_scene_chip(chip: SceneChip, source_row_id: int, output_dir: Path, eo_config: dict[str, Any]) -> tuple[Path, Path]:
    """Write native-grid six-band reflectance DN and its original Fmask chip."""

    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / f"{source_row_id}.tif"
    fmask_path = output_dir / f"{source_row_id}_fmask.tif"
    common = {
        "driver": "GTiff",
        "height": chip.data.shape[1],
        "width": chip.data.shape[2],
        "crs": chip.crs,
        "transform": chip.transform,
        "compress": "deflate",
    }
    with rasterio.open(
        image_path,
        "w",
        count=chip.data.shape[0],
        dtype="int16",
        nodata=int(eo_config["nodata_value"]),
        predictor=2,
        **common,
    ) as dst:
        dst.write(chip.data)
        for index, name in enumerate(eo_config["canonical_band_order"], start=1):
            dst.set_band_description(index, name)
        dst.update_tags(
            product_id=chip.product_id,
            collection=chip.collection,
            acquisition_time=chip.acquisition_time.isoformat(),
            reflectance_scale_factor="0.0001",
            stored_units="HLS scaled surface-reflectance integer DN",
        )
    with rasterio.open(
        fmask_path,
        "w",
        count=1,
        dtype="uint8",
        nodata=int(eo_config["fill_fmask_value"]),
        **common,
    ) as dst:
        dst.write(chip.fmask, 1)
        dst.set_band_description(1, "HLS Fmask")
        dst.update_tags(product_id=chip.product_id, collection=chip.collection)
    return image_path, fmask_path
