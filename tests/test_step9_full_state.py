from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/"artifacts/step9/v2_full_state.sqlite"


def ro(path:Path)->sqlite3.Connection:
    connection=sqlite3.connect(f"file:{path}?mode=ro",uri=True);connection.row_factory=sqlite3.Row;return connection


def test_full_2020plus_scope_launch_counts_and_completed_state() -> None:
    state=ro(STATE)
    assert state.execute("SELECT count(*) FROM row_state").fetchone()[0]==108_881
    assert state.execute("SELECT count(*) FROM row_state WHERE year<2020").fetchone()[0]==0
    counts={row[0]:row[1] for row in state.execute("SELECT status,count(*) FROM row_state GROUP BY status")}
    assert counts=={"embedding_complete":104_068,"terminal_ineligible":4_813}
    assert json.loads(state.execute("SELECT value FROM metadata WHERE key='step9_rows_already_complete'").fetchone()[0])==23_930
    assert json.loads(state.execute("SELECT value FROM metadata WHERE key='step9_rows_remaining_at_launch'").fetchone()[0])==84_951
    state.close()


def test_completed_20k_state_is_preserved_exactly() -> None:
    bounded=ro(ROOT/"artifacts/step6/v2_bounded_state.sqlite");full=ro(STATE)
    bounded_rows={row[0]:(row[1],row[2]) for row in bounded.execute("SELECT source_row_id,status,embedding_sha256 FROM row_state")}
    full_rows={row[0]:(row[1],row[2]) for row in full.execute("SELECT source_row_id,status,embedding_sha256 FROM row_state WHERE source_row_id IN (SELECT source_row_id FROM embeddings) OR provenance_source='eo_contract_v2_local_selector'")}
    for source_row_id,value in bounded_rows.items():assert full_rows[source_row_id]==value
    assert len(bounded_rows)==20_000
    bounded.close();full.close()


def test_every_pending_row_has_exact_frozen_t4_and_no_fmask_state() -> None:
    state=ro(STATE)
    assert state.execute("SELECT count(*) FROM row_state rs WHERE status='pending_fmask' AND (SELECT count(*) FROM row_candidates rc WHERE rc.source_row_id=rs.source_row_id)<>4").fetchone()[0]==0
    assert state.execute("SELECT count(*) FROM candidate_qa").fetchone()[0]==0
    assert state.execute("SELECT count(*) FROM selected_frames WHERE fmask_sha256<>'not_applicable_eo_contract_v2'").fetchone()[0]==0
    state.close()


def test_selection_and_primary_membership_are_unchanged() -> None:
    selection=pd.read_parquet(ROOT/"artifacts/step6/v2_2020_selection.parquet")
    primary=pd.read_csv(ROOT/"artifacts/splits/spatiotemporal_primary.csv",usecols=["source_row_id","split"])
    joined=selection.merge(primary,on="source_row_id",suffixes=("","_primary"),validate="one_to_one")
    assert len(joined)==108_881
    assert (joined.split==joined.split_primary).all()
    assert selection.split.value_counts().to_dict()=={"train":82_716,"validation":16_043,"test":10_122}


def test_no_signed_urls_or_credentials_persisted_in_step9_files() -> None:
    state=ro(STATE)
    assert state.execute("SELECT count(*) FROM products WHERE lower(assets_json) LIKE '%sig=%' OR lower(assets_json) LIKE '%token=%'").fetchone()[0]==0
    state.close()
    forbidden=["EARTHDATA_PASSWORD=","Authorization:"]
    for path in [ROOT/"scripts/prepare_step9_full_state.py",ROOT/"scripts/run_step9_unattended.py",ROOT/"scripts/start_step9_v2_full.sh",ROOT/"src/prithvi/step9_full.py"]:
        text=path.read_text(errors="ignore")
        assert not any(value in text for value in forbidden)
