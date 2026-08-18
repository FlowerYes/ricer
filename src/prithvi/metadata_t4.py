"""Label-free metadata-only T4 selection for the scalable EO contract candidate."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class MetadataCandidate:
    product_id: str
    collection: str
    acquisition_time: datetime
    granule_cloud_percent: float | None
    required_assets_present: bool


def metadata_proxy_accepts(candidate: MetadataCandidate, maximum_cloud_percent: float) -> bool:
    cloud = candidate.granule_cloud_percent
    return (
        candidate.required_assets_present
        and cloud is not None
        and np.isfinite(cloud)
        and float(cloud) <= float(maximum_cloud_percent)
    )


def select_metadata_t4(
    candidates: Iterable[MetadataCandidate],
    target_date: str,
    contract: dict[str, Any],
) -> list[MetadataCandidate]:
    """Apply the frozen timing/sensor selector after the established metadata proxy."""

    target = date.fromisoformat(str(target_date)[:10])
    start = target - timedelta(days=int(contract["lookback_window_days"]))
    maximum_cloud = float(contract["cloud_policy"]["maximum_cloud_fraction"]) * 100.0
    selected: list[MetadataCandidate] = []
    for collection in contract["temporal_selection_rule"]["collection_order"]:
        ordered = sorted(
            (
                candidate
                for candidate in candidates
                if candidate.collection == collection
                and start <= candidate.acquisition_time.date() < target
                and metadata_proxy_accepts(candidate, maximum_cloud)
            ),
            key=lambda candidate: (-candidate.acquisition_time.timestamp(), candidate.product_id),
        )
        for candidate in ordered:
            if all(
                abs((candidate.acquisition_time.date() - other.acquisition_time.date()).days)
                >= int(contract["minimum_frame_separation_days"])
                for other in selected
            ):
                selected.append(candidate)
                if len(selected) == int(contract["num_frames"]):
                    return sorted(selected, key=lambda candidate: candidate.acquisition_time)
    return sorted(selected, key=lambda candidate: candidate.acquisition_time)
