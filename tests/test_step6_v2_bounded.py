from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_bounded_v2_cohort_is_frozen_and_preserves_primary_membership() -> None:
    cohort = pd.read_csv(ROOT / "artifacts/step6/v2_bounded_cohort.csv")
    summary = json.loads((ROOT / "artifacts/step6/v2_bounded_cohort_summary.json").read_text())
    primary = pd.read_csv(
        ROOT / "artifacts/splits/spatiotemporal_primary.csv",
        usecols=["source_row_id", "split", "target", "year"],
    )
    assert len(cohort) == 20_000
    assert cohort.source_row_id.nunique() == 20_000
    assert cohort.year.min() >= 2020
    assert summary["status"] == "FROZEN"
    assert summary["total_rows"] == 20_000
    check = cohort.merge(primary, on="source_row_id", suffixes=("", "_primary"), validate="one_to_one")
    assert (check.split == check.split_primary).all()
    assert (check.year == check.year_primary).all()
    assert (check.is_fire.astype(int) == check.target.astype(int)).all()
    eligible = cohort[cohort.v2_t4_available.astype(bool)]
    assert eligible.selected_product_ids.map(lambda value: len(str(value).split("|")) == 4).all()
    assert eligible.selected_product_ids.map(lambda value: len(set(str(value).split("|"))) == 4).all()


def test_bounded_state_is_isolated_label_free_and_checkpointed() -> None:
    state = sqlite3.connect(ROOT / "artifacts/step6/v2_bounded_state.sqlite")
    try:
        columns = {row[1] for row in state.execute("pragma table_info(row_state)")}
        assert "is_fire" not in columns
        assert state.execute("pragma journal_mode").fetchone()[0].lower() == "wal"
        assert state.execute("select count(*) from row_state").fetchone()[0] == 20_000
        assert state.execute("select count(*) from row_state where year<2020").fetchone()[0] == 0
        assert state.execute("select count(*) from row_candidates").fetchone()[0] == 4 * state.execute(
            "select count(*) from row_state where status<>'terminal_ineligible'"
        ).fetchone()[0]
        version = json.loads(
            state.execute("select value from metadata where key='eo_contract_version'").fetchone()[0]
        )
        assert version == 2
    finally:
        state.close()


def test_bounded_runner_is_planetary_computer_and_fmask_free() -> None:
    contract = yaml.safe_load((ROOT / "configs/eo_contract_v2.yaml").read_text())
    source = (ROOT / "scripts/run_step6_v2_bounded_retrieval.py").read_text()
    assert contract["scene_selection"]["fmask_raster_retrieval"] is False
    assert "planetary_computer_raster_access" in source
    assert "read_spectral_window" in source
    assert "evaluate_candidate" not in source
    assert "authenticated_raster_access" not in source
    assert "EARTHDATA_PASSWORD" not in source
