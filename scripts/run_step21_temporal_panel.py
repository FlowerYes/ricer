#!/usr/bin/env python3
"""Step 21: immutable, metadata-only temporal-panel feasibility gate."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.neighbors import BallTree


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "fire_dataset_v1.0.0.parquet"
EMBEDDINGS = ROOT / "artifacts" / "step9" / "v2_full_embeddings.parquet"
STEP15_MANIFEST = ROOT / "artifacts" / "step15" / "backtest_manifest.csv"
OUT = ROOT / "artifacts" / "step21"
FIG = OUT / "figures"
REPORT = ROOT / "reports" / "step21_temporal_panel.md"
CONFIG = ROOT / "configs" / "step21_temporal_panel.yaml"

SOURCE_SHA256 = "266f5e2e385a4695c30f02446950ffb016c9b12b5140636906788d8a3c508c7e"
CELL_SIZES_KM = [2.0, 5.0, 10.0]
SELECTED_DIAGNOSTIC_CELL_KM = 10.0
EVENT_DISTANCE_KM = 10.0
EVENT_DAYS = 14
EXCLUSION_DAYS = 14
MAX_CONTROLS = 10
EARTH_RADIUS_KM = 6371.0088


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False, compression="zstd")
    else:
        frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=float) + "\n")
    temporary.replace(path)


def file_state(path: Path, include_hash: bool = True) -> dict[str, Any]:
    stat = path.stat()
    result: dict[str, Any] = {"path": str(path.relative_to(ROOT)), "size": stat.st_size,
                              "mtime_ns": stat.st_mtime_ns}
    if include_hash:
        result["sha256"] = sha256(path)
    return result


def immutable_state() -> dict[str, Any]:
    hashed = [
        SOURCE,
        ROOT / "configs" / "eo_contract_v1.yaml",
        ROOT / "configs" / "eo_contract_v2.yaml",
        EMBEDDINGS,
        ROOT / "artifacts" / "step20" / "frozen_model.json",
        ROOT / "artifacts" / "step20" / "final_predictions.parquet",
        ROOT / "artifacts" / "step20" / "result_summary.json",
        ROOT / "reports" / "step20_uncertainty_weighted_eo.md",
    ]
    sqlite = [
        ROOT / "artifacts" / "step6" / "retrieval_state.sqlite",
        ROOT / "artifacts" / "step6" / "v2_bounded_state.sqlite",
        ROOT / "artifacts" / "step9" / "v2_full_state.sqlite",
    ]
    return {"hashed_files": [file_state(path) for path in hashed],
            "sqlite_metadata": [file_state(path, include_hash=False) for path in sqlite]}


def load_population() -> pd.DataFrame:
    embedding = pd.read_parquet(
        EMBEDDINGS,
        columns=["source_row_id", "target_date", "sensor_composition", "embedding_sha256"],
    )
    columns = [
        "row_id", "acq_date", "latitude", "longitude", "station_lat", "station_lon",
        "year", "month", "season", "is_fire", "source_file", "ml_split",
    ]
    source = pd.read_parquet(SOURCE, columns=columns)
    source.insert(0, "source_row_id", np.arange(len(source), dtype=np.int64))
    frame = embedding.merge(source, on="source_row_id", validate="one_to_one")
    frame.acq_date = pd.to_datetime(frame.acq_date)
    frame.target_date = pd.to_datetime(frame.target_date)
    if len(frame) != 104_068 or frame.source_row_id.nunique() != len(frame):
        raise RuntimeError("existing 2020+ embedding population changed")
    if set(frame.year) != {2020, 2021, 2022}:
        raise RuntimeError("unexpected temporal population")
    if not (frame.acq_date == frame.target_date).all():
        raise RuntimeError("embedding/source target-date alignment failed")
    manifest = pd.read_csv(STEP15_MANIFEST, usecols=["source_row_id", "step15_role", "backtest_period"])
    frame = frame.merge(manifest, on="source_row_id", how="left", validate="one_to_one")
    return frame.sort_values("source_row_id").reset_index(drop=True)


def make_cell_ids(latitude: Iterable[float], longitude: Iterable[float], size_km: float) -> np.ndarray:
    """Label-blind fixed-origin equirectangular grid."""
    latitude = np.asarray(latitude, dtype=float)
    longitude = np.asarray(longitude, dtype=float)
    reference_latitude = math.radians(32.0)
    northing = EARTH_RADIUS_KM * np.radians(latitude)
    easting = EARTH_RADIUS_KM * np.radians(longitude) * math.cos(reference_latitude)
    row = np.floor(northing / size_km).astype(np.int64)
    column = np.floor(easting / size_km).astype(np.int64)
    label = str(int(size_km)) if float(size_km).is_integer() else str(size_km).replace(".", "p")
    return np.asarray([f"g{label}km_r{r}_c{c}" for r, c in zip(row, column)], dtype=object)


def add_cell(frame: pd.DataFrame, size_km: float) -> pd.DataFrame:
    result = frame.copy()
    result["cell_id"] = make_cell_ids(result.latitude, result.longitude, size_km)
    return result


def simple_cell_episodes(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    positives = frame.loc[frame.is_fire == 1].sort_values(["cell_id", "acq_date", "source_row_id"])
    for cell_id, part in positives.groupby("cell_id", sort=True):
        episode = -1
        prior_date = None
        for row in part.itertuples():
            if prior_date is None or (row.acq_date - prior_date).days > EVENT_DAYS:
                episode += 1
            records.append({"cell_id": cell_id, "episode": episode, "source_row_id": row.source_row_id,
                            "date": row.acq_date, "year": row.year})
            prior_date = row.acq_date
    return pd.DataFrame(records)


def potential_controls(frame: pd.DataFrame, episodes: pd.DataFrame) -> pd.DataFrame:
    negatives = {cell: part.copy() for cell, part in frame.loc[frame.is_fire == 0].groupby("cell_id")}
    fire_dates = {
        cell: np.sort(part.acq_date.to_numpy(dtype="datetime64[D]"))
        for cell, part in frame.loc[frame.is_fire == 1].groupby("cell_id")
    }
    cases = episodes.sort_values(["cell_id", "episode", "date", "source_row_id"]).groupby(
        ["cell_id", "episode"], as_index=False).first()
    rows = []
    for case in cases.itertuples():
        candidate = negatives.get(case.cell_id)
        if candidate is None:
            continue
        dates = candidate.acq_date.to_numpy(dtype="datetime64[D]")
        keep = np.ones(len(candidate), dtype=bool)
        for fire_date in fire_dates[case.cell_id]:
            keep &= np.abs((dates - fire_date).astype("timedelta64[D]").astype(int)) > EXCLUSION_DAYS
        candidate = candidate.loc[keep].copy()
        if not len(candidate):
            continue
        case_date = pd.Timestamp(case.date)
        case_season = frame.loc[frame.source_row_id == case.source_row_id, "season"].iloc[0]
        tiers = [
            candidate.loc[(candidate.year == case_date.year) & (candidate.month == case_date.month)],
            candidate.loc[(candidate.year == case_date.year) & (candidate.season == case_season)],
            candidate.loc[candidate.year.isin([case_date.year - 1, case_date.year + 1]) &
                          (candidate.season == case_season)],
        ]
        selected = None
        tier = None
        for index, values in enumerate(tiers, 1):
            if len(values) >= 3:
                selected, tier = values, index
                break
        if selected is None:
            for index, values in enumerate(tiers, 1):
                if len(values):
                    selected, tier = values, index
                    break
        if selected is None:
            continue
        selected = selected.assign(day_distance=(selected.acq_date - case_date).abs().dt.days).sort_values(
            ["day_distance", "acq_date", "source_row_id"]).head(MAX_CONTROLS)
        rows.append({"cell_id": case.cell_id, "episode": int(case.episode),
                     "case_source_row_id": int(case.source_row_id), "case_date": case_date,
                     "case_year": int(case.year), "matching_tier": int(tier),
                     "controls": len(selected),
                     "control_ids": selected.source_row_id.astype(int).tolist(),
                     "control_dates": selected.acq_date.dt.strftime("%Y-%m-%d").tolist(),
                     "day_distances": selected.day_distance.astype(int).tolist()})
    return pd.DataFrame(rows)


def candidate_summary(frame: pd.DataFrame, size_km: float) -> tuple[dict[str, Any], pd.DataFrame]:
    work = add_cell(frame, size_km)
    grouped = work.groupby("cell_id").agg(
        rows=("source_row_id", "size"), dates=("acq_date", "nunique"), classes=("is_fire", "nunique"),
        fires=("is_fire", "sum"), lat_min=("latitude", "min"), lat_max=("latitude", "max"),
        lon_min=("longitude", "min"), lon_max=("longitude", "max"),
    )
    reference_latitude = np.radians((grouped.lat_min + grouped.lat_max) / 2)
    span = np.sqrt(((grouped.lat_max - grouped.lat_min) * 111.195) ** 2 +
                   ((grouped.lon_max - grouped.lon_min) * 111.195 * np.cos(reference_latitude)) ** 2)
    episodes = simple_cell_episodes(work)
    controls = potential_controls(work, episodes)
    episode_count = episodes.groupby(["cell_id", "episode"]).ngroups
    controls_by_case = controls.controls if len(controls) else pd.Series(dtype=float)
    summary = {
        "cell_size_km": size_km,
        "cell_definition": "fixed-origin equirectangular grid at 32 degrees N; labels unused",
        "maximum_theoretical_diagonal_km": float(size_km * math.sqrt(2)),
        "maximum_observed_span_km": float(span.max()),
        "cells": int(len(grouped)),
        "fire_containing_cells": int((grouped.fires > 0).sum()),
        "cells_with_both_existing_labels": int((grouped.classes == 2).sum()),
        "cells_spanning_multiple_dates": int((grouped.dates > 1).sum()),
        "rows_per_cell_median": float(grouped.rows.median()),
        "rows_per_cell_p90": float(grouped.rows.quantile(.9)),
        "rows_per_cell_maximum": int(grouped.rows.max()),
        "dates_per_cell_median": float(grouped.dates.median()),
        "candidate_fire_episodes": int(episode_count),
        "candidate_matched_cases": int(len(controls)),
        "candidate_matched_cells": int(controls.cell_id.nunique()) if len(controls) else 0,
        "candidate_case_year_counts": ({str(int(k)): int(v) for k, v in controls.case_year.value_counts().sort_index().items()}
                                       if len(controls) else {}),
        "controls_per_case_median": float(controls_by_case.median()) if len(controls) else None,
        "controls_per_case_mean": float(controls_by_case.mean()) if len(controls) else None,
        "controls_per_case_maximum": int(controls_by_case.max()) if len(controls) else None,
        "cases_with_at_least_1_control": int((controls_by_case >= 1).sum()),
        "cases_with_at_least_3_controls": int((controls_by_case >= 3).sum()),
        "cases_with_at_least_5_controls": int((controls_by_case >= 5).sum()),
        "candidate_control_status": "UNVERIFIED; is_fire=0 absence provenance unavailable",
    }
    return summary, controls


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)
        self.rank = np.zeros(n, dtype=np.int8)

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = int(self.parent[value])
        return value

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left == right:
            return
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1


def exact_fire_events(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fires = frame.loc[frame.is_fire == 1].sort_values(["acq_date", "source_row_id"]).reset_index(drop=True)
    days = fires.acq_date.to_numpy(dtype="datetime64[D]").astype(np.int64)
    coordinates = np.radians(fires[["latitude", "longitude"]].to_numpy(float))
    union = UnionFind(len(fires))
    for day in np.unique(days):
        current = np.flatnonzero(days == day)
        active = np.flatnonzero((days >= day - EVENT_DAYS) & (days <= day))
        tree = BallTree(coordinates[active], metric="haversine")
        neighbours = tree.query_radius(coordinates[current], r=EVENT_DISTANCE_KM / EARTH_RADIUS_KM,
                                       return_distance=False)
        for position, near in zip(current, neighbours):
            for other in active[near]:
                union.union(int(position), int(other))
    roots = np.asarray([union.find(index) for index in range(len(fires))])
    ordering = fires.assign(root=roots).groupby("root").agg(
        representative_date=("acq_date", "min"), minimum_source_row_id=("source_row_id", "min")
    ).sort_values(["representative_date", "minimum_source_row_id"])
    event_map = {root: f"event_{index:06d}" for index, root in enumerate(ordering.index)}
    fires["event_id"] = [event_map[root] for root in roots]
    events = fires.groupby("event_id", sort=True).agg(
        representative_event_date=("acq_date", "min"),
        last_event_date=("acq_date", "max"),
        representative_source_row_id=("source_row_id", "min"),
        raw_positive_row_count=("source_row_id", "size"),
        centroid_latitude=("latitude", "mean"), centroid_longitude=("longitude", "mean"),
        affected_cell_count=("cell_id", "nunique"),
        affected_cells=("cell_id", lambda values: ";".join(sorted(set(values)))),
    ).reset_index()
    events["event_rule"] = "connected positive components: <=10 km and <=14 days"
    return events, fires[["source_row_id", "event_id"]]


def candidate_pairs(frame: pd.DataFrame, event_mapping: pd.DataFrame) -> pd.DataFrame:
    work = frame.merge(event_mapping, on="source_row_id", how="left", validate="one_to_one")
    fires = work.loc[work.is_fire == 1].sort_values(["event_id", "cell_id", "acq_date", "source_row_id"])
    cases = fires.groupby(["event_id", "cell_id"], as_index=False).first()
    fire_dates = {
        cell: np.sort(part.acq_date.to_numpy(dtype="datetime64[D]"))
        for cell, part in fires.groupby("cell_id")
    }
    negatives = {cell: part for cell, part in work.loc[work.is_fire == 0].groupby("cell_id")}
    rows = []
    for case in cases.itertuples():
        candidates = negatives.get(case.cell_id)
        if candidates is None:
            continue
        dates = candidates.acq_date.to_numpy(dtype="datetime64[D]")
        keep = np.ones(len(candidates), dtype=bool)
        for fire_date in fire_dates[case.cell_id]:
            keep &= np.abs((dates - fire_date).astype("timedelta64[D]").astype(int)) > EXCLUSION_DAYS
        candidates = candidates.loc[keep].copy()
        if not len(candidates):
            continue
        tiers = [
            candidates.loc[(candidates.year == case.year) & (candidates.month == case.month)],
            candidates.loc[(candidates.year == case.year) & (candidates.season == case.season)],
            candidates.loc[candidates.year.isin([case.year - 1, case.year + 1]) &
                           (candidates.season == case.season)],
        ]
        selected = None
        tier = None
        for index, values in enumerate(tiers, 1):
            if len(values) >= 3:
                selected, tier = values, index
                break
        if selected is None:
            for index, values in enumerate(tiers, 1):
                if len(values):
                    selected, tier = values, index
                    break
        if selected is None:
            continue
        selected = selected.assign(day_distance=(selected.acq_date - case.acq_date).abs().dt.days).sort_values(
            ["day_distance", "acq_date", "source_row_id"]).head(MAX_CONTROLS)
        for rank, control in enumerate(selected.itertuples(), 1):
            rows.append({
                "positive_source_row_id": int(case.source_row_id),
                "control_source_row_id": int(control.source_row_id),
                "cell_id": case.cell_id, "event_id": case.event_id,
                "positive_date": case.acq_date.date(), "control_date": control.acq_date.date(),
                "matching_tier": int(tier), "control_rank": rank,
                "day_distance": int(control.day_distance),
                "year_relationship": "same" if case.year == control.year else "adjacent",
                "season_relationship": "same" if case.season == control.season else "different",
                "scientific_control_status": "CANDIDATE_ONLY_NEGATIVE_ABSENCE_UNVERIFIED",
            })
    columns = ["positive_source_row_id", "control_source_row_id", "cell_id", "event_id",
               "positive_date", "control_date", "matching_tier", "control_rank", "day_distance",
               "year_relationship", "season_relationship", "scientific_control_status"]
    return pd.DataFrame(rows, columns=columns)


def write_empty_downstream() -> None:
    atomic_frame(OUT / "panel_rows.csv", pd.DataFrame(columns=[
        "panel_row_id", "cell_id", "prediction_date", "target", "source_row_id", "event_id",
        "panel_eligibility", "failure_reason",
    ]))
    atomic_frame(OUT / "temporal_split.csv", pd.DataFrame(columns=[
        "panel_row_id", "source_row_id", "cell_id", "event_id", "year", "split",
    ]))
    atomic_frame(OUT / "model_trials.csv", pd.DataFrame(columns=[
        "model", "trial", "status", "reason",
    ]))
    atomic_frame(OUT / "temporal_predictions.parquet", pd.DataFrame(columns=[
        "panel_row_id", "source_row_id", "cell_id", "year", "target", "model", "probability",
    ]))
    atomic_frame(OUT / "within_cell_metrics.csv", pd.DataFrame(columns=[
        "model", "split", "pairwise_concordance", "mean_case_control_difference", "status",
    ]))
    atomic_frame(OUT / "event_metrics.csv", pd.DataFrame(columns=[
        "model", "split", "top_fraction", "event_hit_rate", "mean_reciprocal_rank", "status",
    ]))
    atomic_frame(OUT / "permutation_nulls.csv", pd.DataFrame(columns=[
        "repeat", "model", "roc_auc", "pr_auc", "status",
    ]))
    atomic_frame(OUT / "risk_bands.csv", pd.DataFrame(columns=[
        "risk_band", "rows", "positives", "observed_fire_fraction", "ci_lower", "ci_upper",
        "status",
    ]))


def figures(candidate_table: pd.DataFrame, coverage: dict[str, Any]) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(candidate_table.cell_size_km.astype(str), candidate_table.candidate_matched_cases,
                color="#477998")
    axes[0].set(xlabel="Cell size (km)", ylabel="Candidate fire cases with ≥1 control",
                title="Structural temporal-control availability")
    axes[1].bar(candidate_table.cell_size_km.astype(str), candidate_table.cases_with_at_least_3_controls,
                color="#D1495B")
    axes[1].set(xlabel="Cell size (km)", ylabel="Cases with ≥3 candidate controls",
                title="Controls remain sparse")
    for axis in axes:
        axis.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / "cell_resolution_feasibility.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    values = [coverage["source_rows_with_existing_embeddings"], coverage["structural_candidate_case_control_sets"], 0]
    labels = ["Existing rows", "Candidate sets", "Scientifically valid panel sets"]
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(labels, values, color=["#477998", "#F2CC8F", "#D1495B"])
    axis.set_yscale("symlog", linthresh=1)
    axis.set(ylabel="Count (symlog)", title="Step 21 feasibility gate")
    axis.tick_params(axis="x", rotation=12)
    axis.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / "panel_feasibility_gate.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def md_table(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display.select_dtypes(include=[np.number]).columns:
        display[column] = display[column].map(lambda value: "NA" if pd.isna(value) else f"{value:.3f}")
    columns = list(display.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in display.itertuples(index=False, name=None):
        lines.append("| " + " | ".join("NA" if pd.isna(value) else str(value) for value in row) + " |")
    return "\n".join(lines)


def report_text(candidate_table: pd.DataFrame, coverage: dict[str, Any], events: pd.DataFrame,
                pairs: pd.DataFrame, immutable: dict[str, Any]) -> str:
    compact = candidate_table[[
        "cell_size_km", "cells", "cells_with_both_existing_labels", "candidate_fire_episodes",
        "candidate_matched_cases", "controls_per_case_median", "cases_with_at_least_3_controls",
        "cases_with_at_least_5_controls", "candidate_case_year_counts",
    ]]
    return f"""# Step 21 — temporal spatial-cell panel feasibility audit

## Executive decision

**TEMPORAL PANEL INFEASIBLE.** Step 21 stopped at the mandatory pre-model feasibility gate. No temporal panel labels or splits were materialized, no model was trained, no 2022 model outcome was inspected, and no EO retrieval occurred.

## What the original rows represent

The strongest source-supported interpretation remains a deliberately balanced fire-versus-background case-control table. A positive row is a high-precision sampled point/date labeled as fire; the project has no authoritative event identifier or documented positive-catalogue semantics. A negative row is a high-precision sampled background point/date. Its date is an observed table value, but no generation code, source catalogue, observation-completeness rule, sensor-coverage rule, or spatial/temporal exclusion policy establishes that no fire occurred there.

The exact 1:1 full-dataset balance, absence of any coordinate shared across classes, class-specific date distributions, and severe station/geographic label structure support deliberate independent control sampling—not a longitudinal cell monitoring process. Background-date provenance is fundamentally unknowable from the available artifacts. Consequently, `is_fire=0` cannot be promoted to a rigorous next-day absence label.

## Label-blind spatial cells

Cells were generated without labels using a fixed-origin equirectangular grid at 32°N. The requested 2, 5, and 10 km widths were evaluated only on the 104,068 existing 2020+ rows with frozen embeddings.

{md_table(compact)}

![Cell feasibility](../artifacts/step21/figures/cell_resolution_feasibility.png)

The 10 km grid was retained as the **diagnostic structural candidate** because it maximized repeated dates and candidate controls. It was not accepted as a scientific panel resolution. Its theoretical diagonal is 14.14 km, and it still produced too few future cases for the requested 192-D EO, fusion, event-ranking, permutation, and five-band 2022 analyses.

## Fire-event audit

After the diagnostic cell grid was frozen, {len(events):,} positive connected components were formed using the previously audited 10 km / 14 day rule. Components are deterministic and retain representative dates, affected cells, and raw row counts. This event collapse is scientifically preferable to treating all {coverage['raw_positive_rows']:,} positive rows as independent, but no external event catalogue exists to validate component identity.

## Candidate temporal controls

The matching audit produced {coverage['structural_candidate_case_control_sets']:,} event-cell cases with at least one same-cell candidate background and {len(pairs):,} case-control links. These links are stored solely as **candidate diagnostics**. Every pair is explicitly marked `CANDIDATE_ONLY_NEGATIVE_ABSENCE_UNVERIFIED`.

The absence problem cannot be solved by distance filtering. Excluding existing background dates within ±14 days of every known positive in the same cell only guards against the positive rows present in this sampled table; it does not establish catalogue completeness or verify that an unlabeled/background date is a true fire absence.

![Panel gate](../artifacts/step21/figures/panel_feasibility_gate.png)

## Hard feasibility gate

- Valid panel rows: **0**.
- Valid positive temporal rows: **0**; positive event candidates were not promoted because no valid negative comparison population exists.
- Valid temporal negatives: **0**.
- Valid cells containing both panel classes: **0**.
- No TRAIN/VALIDATION/TEST panel split was frozen.
- Geography-only and all S/T/E/ST/SE/U1/STE models were not run.
- Old coordinate-only TEST ROC-AUC is preserved at 0.895315; a new coordinate-only metric is not estimable without a legitimate panel.
- Old spatial-group Cramér's V is preserved at 0.789425; a new association is not estimable.

## Why coarser cells do not rescue the task

Increasing the cell width raises background overlap by grouping distinct sampled points, but it does not turn those samples into repeated observations of a monitored spatial unit. At 10 km, exact locations still differ within cells, candidate controls remain unverified, and only a small number of 2022 event-cell cases have controls. Treating these as true absences would manufacture the panel semantics the specification forbids.

## Required data to reopen the experiment

A valid panel requires a complete, versioned fire-event catalogue or burned-area product; a declared spatial support and observation window; documented no-fire ascertainment; a reproducible daily candidate grid; and pre-cutoff tabular/EO features for those exact cell-dates. Existing embeddings cover sampled point-dates only and cannot be copied to unobserved cell-dates.

## Immutability

Source SHA-256 remained `{SOURCE_SHA256}`. EO contracts, frozen embeddings, Step 20 outputs, and SQLite file metadata were checked before and after Step 21 and were unchanged. The complete immutable-state manifest is stored in `immutability_manifest.json`.

## Outputs and intentional empty artifacts

`source_row_mapping.csv`, `spatial_cells.csv`, `fire_events.csv`, and `temporal_case_control_pairs.csv` retain the auditable structural evidence. `panel_rows.csv`, `temporal_split.csv`, model trials/predictions, within-cell/event metrics, permutation nulls, and risk bands are schema-only empty artifacts because generating values would violate the feasibility stop.
"""


def main() -> None:
    if OUT.exists() or CONFIG.exists() or REPORT.exists():
        raise SystemExit("STOP: Step 21 outputs already exist; refusing overwrite")
    if sha256(SOURCE) != SOURCE_SHA256:
        raise SystemExit("STOP: immutable source hash changed")
    before = immutable_state()
    OUT.mkdir(parents=True)
    FIG.mkdir(parents=True)
    frame = load_population()

    source_mapping = frame[[
        "source_row_id", "row_id", "acq_date", "latitude", "longitude", "is_fire", "ml_split",
        "step15_role", "backtest_period", "sensor_composition", "embedding_sha256", "source_file",
    ]].copy()
    source_mapping["mapping_status"] = "EXISTING_SOURCE_ROW_AND_FROZEN_EMBEDDING"
    atomic_frame(OUT / "source_row_mapping.csv", source_mapping)

    summaries = []
    controls_by_size: dict[float, pd.DataFrame] = {}
    for size in CELL_SIZES_KM:
        summary, controls = candidate_summary(frame, size)
        summaries.append(summary)
        controls_by_size[size] = controls
    candidate_table = pd.DataFrame([
        {key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
         for key, value in summary.items()} for summary in summaries
    ])
    atomic_frame(OUT / "cell_resolution_candidates.csv", candidate_table)

    selected = add_cell(frame, SELECTED_DIAGNOSTIC_CELL_KM)
    spatial = selected[[
        "source_row_id", "cell_id", "latitude", "longitude", "acq_date", "is_fire", "ml_split",
        "step15_role", "backtest_period", "year", "month", "season",
    ]].rename(columns={"acq_date": "date", "is_fire": "existing_label"})
    spatial["cell_size_km"] = SELECTED_DIAGNOSTIC_CELL_KM
    spatial["cell_status"] = "DIAGNOSTIC_ONLY_NOT_ACCEPTED_AS_LONGITUDINAL_PANEL"
    atomic_frame(OUT / "spatial_cells.csv", spatial)

    events, event_mapping = exact_fire_events(selected)
    atomic_frame(OUT / "fire_events.csv", events)
    pairs = candidate_pairs(selected, event_mapping)
    atomic_frame(OUT / "temporal_case_control_pairs.csv", pairs)
    write_empty_downstream()

    structural_cases = pairs[["event_id", "cell_id", "positive_source_row_id"]].drop_duplicates()
    control_counts = pairs.groupby(["event_id", "cell_id", "positive_source_row_id"]).size()
    cell_group = selected.groupby("cell_id").agg(dates=("acq_date", "nunique"), classes=("is_fire", "nunique"))
    coverage = {
        "status": "STOP_PANEL_INFEASIBLE",
        "decision": "TEMPORAL PANEL INFEASIBLE",
        "source_rows_with_existing_embeddings": len(frame),
        "raw_positive_rows": int(frame.is_fire.sum()),
        "raw_background_rows": int((frame.is_fire == 0).sum()),
        "diagnostic_cell_size_km": SELECTED_DIAGNOSTIC_CELL_KM,
        "accepted_panel_cell_size_km": None,
        "spatial_cells": int(selected.cell_id.nunique()),
        "fire_containing_cells": int(selected.loc[selected.is_fire == 1, "cell_id"].nunique()),
        "cells_spanning_multiple_dates": int((cell_group.dates > 1).sum()),
        "cells_with_both_existing_labels": int((cell_group.classes == 2).sum()),
        "usable_fire_events": int(len(events)),
        "structural_candidate_case_control_sets": int(len(structural_cases)),
        "structural_candidate_pair_links": int(len(pairs)),
        "candidate_controls_per_case": {
            "mean": float(control_counts.mean()) if len(control_counts) else None,
            "median": float(control_counts.median()) if len(control_counts) else None,
            "minimum": int(control_counts.min()) if len(control_counts) else None,
            "maximum": int(control_counts.max()) if len(control_counts) else None,
        },
        "candidate_cases_with_at_least_1_control": int((control_counts >= 1).sum()),
        "candidate_cases_with_at_least_3_controls": int((control_counts >= 3).sum()),
        "candidate_cases_with_at_least_5_controls": int((control_counts >= 5).sum()),
        "candidate_case_year_counts": ({str(int(k)): int(v) for k, v in
                                        structural_cases.merge(selected[["source_row_id", "year"]],
                                                               left_on="positive_source_row_id",
                                                               right_on="source_row_id").year.value_counts().sort_index().items()}
                                       if len(structural_cases) else {}),
        "valid_panel_rows": 0, "valid_positive_temporal_rows": 0,
        "valid_negative_temporal_rows": 0, "valid_cells_with_both_classes": 0,
        "split_counts": {"train": 0, "validation": 0, "test": 0},
        "feasibility_failures": [
            "Background-row dates have no documented no-fire ascertainment or complete event-catalogue provenance.",
            "Existing rows are sampled point-dates, not repeated observations from a declared longitudinal grid.",
            "Coarser cells aggregate distinct coordinates but do not establish identical monitored spatial support.",
            "The candidate 2022 event/control population is too small for the requested confirmatory model suite.",
            "Existing embeddings cannot be copied to missing cell-dates without fabricating EO observations.",
        ],
        "models_run": [], "test_opened_for_modeling": False,
        "new_eo_retrieval": False, "new_embeddings": False,
    }
    atomic_json(OUT / "panel_coverage.json", coverage)

    bias = pd.DataFrame([
        {"measure": "coordinate_only_roc_auc", "old_task": 0.8953152308529231,
         "new_panel": np.nan, "new_status": "NOT_ESTIMABLE_PANEL_INFEASIBLE"},
        {"measure": "nearest_neighbor_label_agreement", "old_task": 0.9805,
         "new_panel": np.nan, "new_status": "NOT_ESTIMABLE_PANEL_INFEASIBLE"},
        {"measure": "spatial_group_cramers_v", "old_task": 0.7894251208863606,
         "new_panel": np.nan, "new_status": "NOT_ESTIMABLE_PANEL_INFEASIBLE"},
        {"measure": "positive_control_geographic_overlap", "old_task": np.nan,
         "new_panel": np.nan, "new_status": "CANDIDATE_CELLS_EXIST_BUT_CONTROLS_UNVERIFIED"},
    ])
    atomic_frame(OUT / "old_vs_new_sampling_bias.csv", bias)
    figures(candidate_table, coverage)

    after = immutable_state()
    if before != after:
        raise RuntimeError("immutable source/prior state changed during Step 21")
    immutable = {"before": before, "after": after, "unchanged": True}
    atomic_json(OUT / "immutability_manifest.json", immutable)
    config = {
        "status": coverage["status"], "decision": coverage["decision"],
        "scope": "existing 2020+ rows and frozen embeddings only",
        "candidate_cell_sizes_km": CELL_SIZES_KM,
        "cell_definition": "fixed-origin equirectangular grid at 32 degrees N; label blind",
        "diagnostic_cell_size_km": SELECTED_DIAGNOSTIC_CELL_KM,
        "accepted_panel_cell_size_km": None,
        "event_definition": {"method": "connected components", "maximum_edge_distance_km": EVENT_DISTANCE_KM,
                             "maximum_edge_time_days": EVENT_DAYS},
        "candidate_control_exclusion_days": EXCLUSION_DAYS,
        "candidate_control_limit": MAX_CONTROLS,
        "negative_label_status": "PLAUSIBLE BUT UNVERIFIED; cannot support true temporal absence",
        "modeling_authorized": False,
        "source_sha256": SOURCE_SHA256,
        "immutable_manifest": "artifacts/step21/immutability_manifest.json",
        "outputs_are_new_only": True,
    }
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    temporary = CONFIG.with_suffix(CONFIG.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    temporary.replace(CONFIG)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temporary_report = REPORT.with_suffix(REPORT.suffix + ".tmp")
    temporary_report.write_text(report_text(candidate_table, coverage, events, pairs, immutable))
    temporary_report.replace(REPORT)
    print(json.dumps(coverage, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
