"""Prithvi-EO-2.0 HLS preprocessing with explicit metadata validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch

from .eo_retrieval import quality_masks


CANONICAL_BANDS = ("Blue", "Green", "Red", "Narrow NIR", "SWIR1", "SWIR2")


@dataclass(frozen=True)
class PrithviInput:
    pixels: torch.Tensor
    temporal_coords: torch.Tensor
    location_coords: torch.Tensor
    valid_patch_mask: torch.Tensor
    valid_fraction: float


def validate_metadata(acquisition_date: str, latitude: float, longitude: float) -> tuple[int, int]:
    parsed = date.fromisoformat(acquisition_date)
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError(f"Invalid latitude/longitude: {latitude}, {longitude}")
    return parsed.year, parsed.timetuple().tm_yday


def prepare_spectral_prithvi_input(
    data: np.ndarray,
    acquisition_date: str,
    latitude: float,
    longitude: float,
    eo_config: dict[str, Any],
    model_config: dict[str, Any],
) -> PrithviInput:
    """Prepare a v2 frame using six-band spectral nodata validity only.

    This is deliberately separate from :func:`load_prithvi_input`: the scalable
    metadata-QA contract does not retrieve an Fmask raster, so it cannot apply
    Fmask pixel rejection during scene selection or preprocessing.
    """

    expected_size = int(eo_config["chip_height"])
    values = np.asarray(data)
    if values.shape != (6, expected_size, expected_size):
        raise ValueError(f"Expected six-band {expected_size}x{expected_size} chip; got {values.shape}")
    nodata = int(eo_config["nodata_value"])
    valid = np.all(np.isfinite(values) & (values != nodata), axis=0)
    if not np.any(valid):
        raise ValueError("No spectrally valid pixels remain")

    mean = np.asarray(model_config["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(model_config["std"], dtype=np.float32)[:, None, None]
    normalized = (values.astype(np.float32) - mean) / std
    normalized[:, ~valid] = 0.0
    if not np.isfinite(normalized).all():
        raise ValueError("Preprocessed tensor contains NaN or infinity")

    patch_size = int(model_config["patch_size"])
    if expected_size % patch_size:
        raise ValueError("Chip size must be divisible by the frozen patch size")
    grid = expected_size // patch_size
    patch_fraction = valid.reshape(grid, patch_size, grid, patch_size).mean(axis=(1, 3)).reshape(-1)
    patch_mask = patch_fraction >= float(model_config["minimum_patch_valid_fraction"])
    if not np.any(patch_mask):
        raise ValueError("No valid spatial patch tokens remain after spectral nodata masking")

    year, day_of_year = validate_metadata(acquisition_date, latitude, longitude)
    pixels = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(2)
    temporal = torch.tensor([[[year, day_of_year]]], dtype=torch.float32)
    location = torch.tensor([[latitude, longitude]], dtype=torch.float32)
    valid_patches = torch.from_numpy(patch_mask).unsqueeze(0)
    return PrithviInput(pixels, temporal, location, valid_patches, float(np.mean(valid)))


def load_prithvi_input(
    chip_path: str | Path,
    fmask_path: str | Path,
    acquisition_date: str,
    latitude: float,
    longitude: float,
    eo_config: dict[str, Any],
    model_config: dict[str, Any],
) -> PrithviInput:
    """Load HLS scaled integers into B,C,T,H,W normalized float32 tensors."""

    chip_path = Path(chip_path)
    fmask_path = Path(fmask_path)
    expected_size = int(eo_config["chip_pixels"])
    with rasterio.open(chip_path) as src:
        data = src.read()
        descriptions = tuple(src.descriptions)
        nodata = src.nodata
    with rasterio.open(fmask_path) as src:
        fmask = src.read(1)

    if data.shape != (6, expected_size, expected_size):
        raise ValueError(f"Expected six-band {expected_size}x{expected_size} chip; got {data.shape}")
    if descriptions != CANONICAL_BANDS:
        raise ValueError(f"Unexpected band order {descriptions}; expected {CANONICAL_BANDS}")
    if nodata != float(eo_config["nodata_value"]):
        raise ValueError(f"Unexpected nodata value {nodata}")

    qa_valid, _ = quality_masks(fmask.astype(np.uint8), eo_config)
    spectral_valid = np.all(np.isfinite(data) & (data != int(eo_config["nodata_value"])), axis=0)
    valid = qa_valid & spectral_valid
    if float(np.mean(valid)) < float(eo_config["min_valid_fraction"]):
        raise ValueError("Chip no longer satisfies configured valid-pixel threshold")

    mean = np.asarray(model_config["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(model_config["std"], dtype=np.float32)[:, None, None]
    normalized = (data.astype(np.float32) - mean) / std
    normalized[:, ~valid] = 0.0  # mean-impute rejected/nodata pixels in normalized space
    if not np.isfinite(normalized).all():
        raise ValueError("Preprocessed tensor contains NaN or infinity")

    patch_size = int(model_config["patch_size"])
    grid = expected_size // patch_size
    patch_fraction = valid.reshape(grid, patch_size, grid, patch_size).mean(axis=(1, 3)).reshape(-1)
    patch_mask = patch_fraction >= float(model_config["minimum_patch_valid_fraction"])
    if not np.any(patch_mask):
        raise ValueError("No valid spatial patch tokens remain after QA")

    year, day_of_year = validate_metadata(acquisition_date, latitude, longitude)
    pixels = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(2)
    temporal = torch.tensor([[[year, day_of_year]]], dtype=torch.float32)
    # TerraTorch LocationEncoder explicitly expects [latitude, longitude].
    location = torch.tensor([[latitude, longitude]], dtype=torch.float32)
    valid_patches = torch.from_numpy(patch_mask).unsqueeze(0)
    expected_shape = tuple(int(v) for v in model_config["input_shape"])
    if tuple(pixels.shape) != expected_shape:
        raise ValueError(f"Unexpected Prithvi tensor shape {tuple(pixels.shape)} != {expected_shape}")
    return PrithviInput(pixels, temporal, location, valid_patches, float(np.mean(valid)))
