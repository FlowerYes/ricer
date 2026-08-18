#!/usr/bin/env python3
"""Step 13 location-identity feasibility gate; local metadata only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "fire_dataset_v1.0.0.parquet"
EMBEDDINGS = ROOT / "artifacts" / "step9" / "v2_full_embeddings.parquet"
OUT = ROOT / "artifacts" / "step13"
REPORT = ROOT / "reports" / "step13_case_crossover_dynamic_hazard.md"
EXCLUSION_DAYS = 14


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def load_population() -> pd.DataFrame:
    ids = pd.read_parquet(EMBEDDINGS, columns=["source_row_id"])
    columns = [
        "row_id", "acq_date", "latitude", "longitude", "station_lat", "station_lon",
        "year", "month", "season", "is_fire", "source_file",
    ]
    source = pd.read_parquet(SOURCE, columns=columns)
    source.insert(0, "source_row_id", np.arange(len(source), dtype=np.int64))
    frame = source.merge(ids, on="source_row_id", validate="one_to_one")
    frame = frame.loc[frame.year >= 2020].copy()
    frame.acq_date = pd.to_datetime(frame.acq_date)
    frame["observation_id"] = (
        frame.latitude.map(lambda value: f"{value:.8f}")
        + "_"
        + frame.longitude.map(lambda value: f"{value:.8f}")
    )
    frame["station_id"] = (
        frame.station_lat.map(lambda value: f"{value:.8f}")
        + "_"
        + frame.station_lon.map(lambda value: f"{value:.8f}")
    )
    return frame


def station_distance_km(frame: pd.DataFrame) -> np.ndarray:
    lat = np.radians(frame.latitude.to_numpy(float))
    station_lat = np.radians(frame.station_lat.to_numpy(float))
    delta_lat = lat - station_lat
    delta_lon = np.radians(frame.longitude.to_numpy(float) - frame.station_lon.to_numpy(float))
    value = np.sin(delta_lat / 2) ** 2 + np.cos(lat) * np.cos(station_lat) * np.sin(delta_lon / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(value, 0, 1)))


def location_summary(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    grouped = frame.groupby(column).agg(
        rows=("source_row_id", "size"),
        classes=("is_fire", "nunique"),
        dates=("acq_date", "nunique"),
    )
    return {
        "unique_ids": int(len(grouped)),
        "repeated_ids": int((grouped.rows > 1).sum()),
        "both_class_ids": int((grouped.classes == 2).sum()),
        "median_rows": float(grouped.rows.median()),
        "maximum_rows": int(grouped.rows.max()),
    }


def grid_feasibility(frame: pd.DataFrame, cell_degrees: float) -> dict[str, Any]:
    work = frame.copy()
    work["location_id"] = (
        np.floor(work.latitude / cell_degrees).astype(int).astype(str)
        + "_"
        + np.floor(work.longitude / cell_degrees).astype(int).astype(str)
    )
    grouped = work.groupby("location_id").agg(
        rows=("source_row_id", "size"),
        classes=("is_fire", "nunique"),
        lat_min=("latitude", "min"),
        lat_max=("latitude", "max"),
        lon_min=("longitude", "min"),
        lon_max=("longitude", "max"),
    )
    conservative_span = np.sqrt(
        ((grouped.lat_max - grouped.lat_min) * 111.2) ** 2
        + ((grouped.lon_max - grouped.lon_min) * 111.2) ** 2
    )

    cases: list[dict[str, Any]] = []
    fires = work.loc[work.is_fire == 1].sort_values(["location_id", "acq_date", "source_row_id"])
    for location_id, part in fires.groupby("location_id", sort=True):
        episodes: list[list[Any]] = []
        for row in part.itertuples():
            if not episodes or (row.acq_date - episodes[-1][-1].acq_date).days > EXCLUSION_DAYS:
                episodes.append([row])
            else:
                episodes[-1].append(row)
        for episode in episodes:
            representative = episode[0]
            cases.append(
                {
                    "location_id": location_id,
                    "case_date": representative.acq_date,
                    "case_source_row_id": int(representative.source_row_id),
                    "case_season": representative.season,
                    "episode_rows": len(episode),
                }
            )

    fire_dates = {
        location_id: np.sort(part.acq_date.to_numpy().astype("datetime64[D]"))
        for location_id, part in fires.groupby("location_id")
    }
    negatives = {
        location_id: part.copy()
        for location_id, part in work.loc[work.is_fire == 0].groupby("location_id")
    }
    matched: list[dict[str, Any]] = []
    for case in cases:
        candidates = negatives.get(case["location_id"])
        if candidates is None:
            continue
        dates = candidates.acq_date.to_numpy().astype("datetime64[D]")
        keep = np.ones(len(candidates), dtype=bool)
        for fire_date in fire_dates[case["location_id"]]:
            distance = np.abs((dates - fire_date).astype("timedelta64[D]").astype(int))
            keep &= distance > EXCLUSION_DAYS
        candidates = candidates.loc[keep].copy()
        case_date = case["case_date"]
        tiers = [
            candidates.loc[(candidates.year == case_date.year) & (candidates.month == case_date.month)],
            candidates.loc[(candidates.year == case_date.year) & (candidates.season == case["case_season"])],
            candidates.loc[
                (candidates.month == case_date.month)
                & candidates.year.isin([case_date.year - 1, case_date.year + 1])
            ],
        ]
        selected = None
        tier = None
        for index, candidate_tier in enumerate(tiers, 1):
            if len(candidate_tier) >= 3:
                selected, tier = candidate_tier, index
                break
        if selected is None:
            for index, candidate_tier in enumerate(tiers, 1):
                if len(candidate_tier):
                    selected, tier = candidate_tier, index
                    break
        if selected is None:
            continue
        selected = (
            selected.assign(delta_days=(selected.acq_date - case_date).abs().dt.days)
            .sort_values(["delta_days", "acq_date", "source_row_id"])
            .head(5)
        )
        matched.append(
            {
                **case,
                "matching_tier": int(tier),
                "controls": int(len(selected)),
                "case_year": int(case_date.year),
            }
        )

    matched_frame = pd.DataFrame(matched)
    raw_month_cases = work.loc[work.is_fire == 1, ["location_id", "year", "month"]]
    month_controls = work.loc[work.is_fire == 0].groupby(["location_id", "year", "month"]).size()
    raw_month_available = raw_month_cases.join(
        month_controls.rename("controls"), on=["location_id", "year", "month"]
    ).controls.fillna(0)
    return {
        "cell_degrees": cell_degrees,
        "conservative_maximum_within_cell_span_km": float(conservative_span.max()),
        "unique_locations": int(len(grouped)),
        "locations_with_both_classes": int((grouped.classes == 2).sum()),
        "raw_fire_rows": int((work.is_fire == 1).sum()),
        "raw_fire_rows_with_same_month_control": int((raw_month_available > 0).sum()),
        "fire_episodes": int(len(cases)),
        "rows_collapsed_into_existing_episode": int((work.is_fire == 1).sum() - len(cases)),
        "matched_risk_sets": int(len(matched_frame)),
        "matched_locations": int(matched_frame.location_id.nunique()) if len(matched_frame) else 0,
        "controls_median": float(matched_frame.controls.median()) if len(matched_frame) else None,
        "controls_minimum": int(matched_frame.controls.min()) if len(matched_frame) else None,
        "controls_maximum": int(matched_frame.controls.max()) if len(matched_frame) else None,
        "risk_sets_with_at_least_3_controls": int((matched_frame.controls >= 3).sum()) if len(matched_frame) else 0,
        "matching_tier_counts": {
            str(int(key)): int(value)
            for key, value in matched_frame.matching_tier.value_counts().sort_index().items()
        } if len(matched_frame) else {},
        "risk_set_year_counts": {
            str(int(key)): int(value)
            for key, value in matched_frame.case_year.value_counts().sort_index().items()
        } if len(matched_frame) else {},
    }


def main() -> None:
    forbidden = [
        OUT / "risk_sets.csv",
        OUT / "test_riskset_predictions.parquet",
        ROOT / "configs" / "step13_case_crossover_frozen.yaml",
    ]
    if any(path.exists() for path in forbidden):
        raise SystemExit("STOP: Step 13 modeling artifacts already exist")
    frame = load_population()
    station_distance = station_distance_km(frame)
    station_centers = frame.groupby("station_id").observation_id.nunique()
    exact = location_summary(frame, "observation_id")
    station = location_summary(frame, "station_id")
    row = location_summary(frame, "row_id")
    grid_005 = grid_feasibility(frame, 0.005)
    grid_010 = grid_feasibility(frame, 0.010)
    payload = {
        "status": "STOP_LOCATION_IDENTITY_UNRELIABLE",
        "decision": "DO_NOT_RUN_CASE_CROSSOVER_MODELS",
        "population_rows_with_existing_2020plus_embeddings": int(len(frame)),
        "raw_confirmed_fire_rows": int(frame.is_fire.sum()),
        "preferred_identifier_audit": {
            "row_id": {**row, "scientific_assessment": "unique observation identifier; cannot define repeated location"},
            "exact_observation_coordinates": {
                **exact,
                "scientific_assessment": "effectively unique; no exact-coordinate ID contains both classes",
            },
            "weather_station_coordinates": {
                **station,
                "observation_centers_per_station_median": float(station_centers.median()),
                "observation_centers_per_station_minimum": int(station_centers.min()),
                "observation_centers_per_station_maximum": int(station_centers.max()),
                "observation_to_station_distance_km": {
                    "minimum": float(np.min(station_distance)),
                    "median": float(np.median(station_distance)),
                    "p90": float(np.quantile(station_distance, 0.90)),
                    "p95": float(np.quantile(station_distance, 0.95)),
                    "p99": float(np.quantile(station_distance, 0.99)),
                    "maximum": float(np.max(station_distance)),
                },
                "scientific_assessment": "physical weather station exists, but it does not identify the EO observation location",
            },
            "source_file": "partition filename, not a location identifier",
        },
        "tight_geographic_fallbacks": {"0.005_degree": grid_005, "0.010_degree": grid_010},
        "selected_location_identity": None,
        "stop_reasons": [
            "No stable source or exact-coordinate identifier has repeated fire and non-fire observations.",
            "Weather-station identity groups EO centers tens to hundreds of kilometres apart and does not condition away static geography.",
            "The defensible 0.005-degree fallback yields only 33 matched sets, one control each, and six 2022 cases.",
            "The 0.010-degree boundary still yields only 53 sets, no set with three controls, and already spans up to 1.57 km.",
            "Broadening further would violate the extremely-tight-location requirement and reintroduce geographic confounding.",
        ],
        "new_eo_retrieval": False,
        "test_created_or_opened": False,
    }
    write_json(OUT / "location_definition.json", payload)
    diagnostic_rows = []
    for name, result in [("grid_0.005_degree", grid_005), ("grid_0.010_degree", grid_010)]:
        diagnostic_rows.append({"candidate_location_definition": name, **{key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value for key, value in result.items()}})
    write_csv(OUT / "control_matching_diagnostics.csv", pd.DataFrame(diagnostic_rows))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        f"""# Step 13 — Same-location case-crossover feasibility gate

## Decision

**STOPPED: reliable same-location identity could not be established.** No risk-set
split was frozen, no model was trained, and no TEST set was created or opened.

The existing 2020+ embedding cohort contains {len(frame):,} rows and
{int(frame.is_fire.sum()):,} confirmed-fire rows. `row_id` is unique. Exact observation
coordinates are also effectively unique ({exact['unique_ids']:,} IDs), and no exact
coordinate contains both a fire and non-fire observation.

Weather-station coordinates define 24 physical stations, but they do not define the
EO observation location: a station represents a median {station_centers.median():,.0f}
distinct observation centers, and observation-to-station distance is
{np.median(station_distance):.1f} km at the median, {np.quantile(station_distance,.95):.1f}
km at p95, and {np.max(station_distance):.1f} km at maximum. Matching on station would
therefore leave major static geography differences inside each risk set.

The permitted tight fallback was also infeasible. A 0.005-degree cell (maximum observed
span {grid_005['conservative_maximum_within_cell_span_km']:.3f} km) reduced
{grid_005['raw_fire_rows']:,} fire rows to {grid_005['fire_episodes']:,} episodes and
only {grid_005['matched_risk_sets']} matched sets after the frozen-style ±14-day
exclusion and tier hierarchy. Every set had exactly one control; year counts were
{grid_005['risk_set_year_counts']}. A 0.010-degree cell yielded only
{grid_010['matched_risk_sets']} sets with one to two controls and already permitted
spans up to {grid_010['conservative_maximum_within_cell_span_km']:.3f} km.

These samples cannot support the requested temporal TRAIN/VALIDATION/TEST ranking,
fusion, bootstrap, conditional-odds, and susceptibility-interaction analyses.
Broadening location matching further would contradict the Step 13 design and recreate
the geographic shortcut. The experiment therefore stops at the mandatory location
gate, as required.
"""
    )
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
