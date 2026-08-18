from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.metadata_t4 import MetadataCandidate, select_metadata_t4  # noqa: E402
from prithvi.preprocessing import prepare_spectral_prithvi_input  # noqa: E402


def item(product: str, collection: str, when: str, cloud: float = 0.0) -> MetadataCandidate:
    return MetadataCandidate(
        product_id=product,
        collection=collection,
        acquisition_time=datetime.fromisoformat(when).replace(tzinfo=timezone.utc),
        granule_cloud_percent=cloud,
        required_assets_present=True,
    )


def test_metadata_t4_preserves_cutoff_spacing_and_s30_preference() -> None:
    contract = yaml.safe_load((ROOT / "configs/eo_contract_v1.yaml").read_text())
    candidates = [
        item("s30-1", "HLSS30_2.0", "2020-05-01T10:00:00"),
        item("s30-too-close", "HLSS30_2.0", "2020-05-03T10:00:00"),
        item("s30-2", "HLSS30_2.0", "2020-05-07T10:00:00"),
        item("s30-cloud", "HLSS30_2.0", "2020-05-13T10:00:00", cloud=11.0),
        item("l30-3", "HLSL30_2.0", "2020-05-14T10:00:00"),
        item("l30-4", "HLSL30_2.0", "2020-05-21T10:00:00"),
        item("event-day", "HLSS30_2.0", "2020-06-01T10:00:00"),
    ]
    selected = select_metadata_t4(candidates, "2020-06-01", contract)
    assert [candidate.product_id for candidate in selected] == ["s30-1", "s30-2", "l30-3", "l30-4"]
    dates = [candidate.acquisition_time.date() for candidate in selected]
    assert all((right - left).days >= 5 for left, right in zip(dates, dates[1:]))
    assert all(candidate.acquisition_time.date().isoformat() < "2020-06-01" for candidate in selected)


def test_metadata_t4_is_label_free_and_deterministic() -> None:
    contract = yaml.safe_load((ROOT / "configs/eo_contract_v1.yaml").read_text())
    candidates = [
        item(f"p-{day}", "HLSS30_2.0", f"2020-05-{day:02d}T10:00:00")
        for day in [1, 7, 13, 19, 25]
    ]
    first = select_metadata_t4(candidates, "2020-06-01", contract)
    second = select_metadata_t4(list(reversed(candidates)), "2020-06-01", contract)
    assert [candidate.product_id for candidate in first] == [candidate.product_id for candidate in second]


def test_spectral_only_preprocessing_keeps_frozen_shape_and_metadata() -> None:
    contract = yaml.safe_load((ROOT / "configs/eo_contract_v1.yaml").read_text())
    model = yaml.safe_load((ROOT / "configs/step3_prithvi.yaml").read_text())["model"]
    data = np.full((6, 224, 224), 1000, dtype=np.int16)
    data[:, :16, :16] = -9999
    item = prepare_spectral_prithvi_input(
        data, "2020-05-01", 31.2, -7.1, contract, model
    )
    assert tuple(item.pixels.shape) == (1, 6, 1, 224, 224)
    assert tuple(item.temporal_coords.shape) == (1, 1, 2)
    assert item.temporal_coords.tolist() == [[[2020.0, 122.0]]]
    assert tuple(item.valid_patch_mask.shape) == (1, 196)
    assert not bool(item.valid_patch_mask[0, 0])
    assert np.isfinite(item.pixels.numpy()).all()


def test_v2_contract_is_explicit_delta_and_v1_remains_frozen() -> None:
    v1 = yaml.safe_load((ROOT / "configs/eo_contract_v1.yaml").read_text())
    v2 = yaml.safe_load((ROOT / "configs/eo_contract_v2.yaml").read_text())
    assert v1["contract_version"] == 1
    assert v1["contract_status"] == "frozen"
    assert v2["contract_version"] == 2
    assert v2["reference_contract"] == "configs/eo_contract_v1.yaml"
    assert v2["scene_selection"]["fmask_raster_retrieval"] is False
    assert v2["scene_selection"]["maximum_granule_cloud_percent"] == 10.0
    assert v2["temporal_selection"]["candidate_interval"] == "[D-90 days, D)"
    assert v2["temporal_selection"]["num_frames"] == 4
    assert v2["temporal_selection"]["minimum_frame_separation_days"] == 5
    assert v2["raster"]["band_order"] == [
        "Blue", "Green", "Red", "Narrow NIR", "SWIR1", "SWIR2"
    ]
    assert v2["representation"]["embedding_dimension"] == 192
