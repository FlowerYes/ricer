"""Bounded helpers for the metadata-QA Step 6 contract-v2 validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .authenticated_hls import HLSCandidate, read_remote_window
from .eo_retrieval import Observation
from .preprocessing import PrithviInput, prepare_spectral_prithvi_input


@dataclass(frozen=True)
class SpectralRead:
    data: np.ndarray
    logical_asset_opens: int
    bytes_read_approximate: int
    elapsed_seconds: float


def candidate_from_product_row(row: Any) -> HLSCandidate:
    acquisition = datetime.fromisoformat(str(row["acquisition_time"]).replace("Z", "+00:00"))
    if acquisition.tzinfo is None:
        acquisition = acquisition.replace(tzinfo=timezone.utc)
    assets = json.loads(str(row["assets_json"]))
    return HLSCandidate(
        product_id=str(row["product_id"]),
        collection=str(row["collection"]),
        acquisition_time=acquisition,
        assets={str(key): str(value) for key, value in assets.items()},
        granule_cloud_percent=(
            None if row["granule_cloud_percent"] is None else float(row["granule_cloud_percent"])
        ),
        stable_item_url=str(row["stable_item_url"] or ""),
    )


def spectral_asset_names(contract: dict[str, Any], collection: str) -> list[str]:
    if collection == str(contract["eo_primary_collection"]["id"]):
        return [str(band["s30_asset"]) for band in contract["bands"]]
    if collection == str(contract["eo_fallback_collection"]["id"]):
        return [str(band["l30_asset"]) for band in contract["bands"]]
    raise ValueError(f"Unsupported collection {collection}")


def read_spectral_window(
    candidate: HLSCandidate,
    observation: Observation,
    contract: dict[str, Any],
    access: Any,
    retrieval_config: dict[str, Any],
) -> SpectralRead:
    """Read the six frozen bands in canonical order, with no Fmask request."""

    assets = spectral_asset_names(contract, candidate.collection)
    missing = [asset for asset in assets if asset not in candidate.assets]
    if missing:
        raise ValueError(f"Missing required spectral assets: {','.join(missing)}")
    size = int(contract["chip_height"])
    nodata = int(contract["nodata_value"])
    kwargs = {
        "block_size": int(retrieval_config["fsspec_block_size_bytes"]),
        "cache_type": str(retrieval_config["fsspec_cache_type"]),
    }
    arrays: list[np.ndarray] = []
    expected_crs = None
    expected_transform = None
    elapsed = 0.0
    transferred = 0
    for asset in assets:
        array, transform, crs, metrics = read_remote_window(
            access,
            candidate.assets[asset],
            observation,
            size,
            nodata,
            expected_crs=expected_crs,
            expected_transform=expected_transform,
            **kwargs,
        )
        if expected_crs is None:
            expected_crs = crs
            expected_transform = transform
        arrays.append(array.astype(np.int16, copy=False))
        elapsed += float(metrics.elapsed_seconds)
        transferred += int(metrics.bytes_read_by_client)
    return SpectralRead(
        data=np.stack(arrays),
        logical_asset_opens=len(assets),
        bytes_read_approximate=transferred,
        elapsed_seconds=elapsed,
    )


def spectral_input(
    data: np.ndarray,
    candidate: HLSCandidate,
    observation: Observation,
    contract: dict[str, Any],
    model_config: dict[str, Any],
) -> PrithviInput:
    return prepare_spectral_prithvi_input(
        data,
        candidate.acquisition_time.date().isoformat(),
        observation.latitude,
        observation.longitude,
        contract,
        model_config,
    )
