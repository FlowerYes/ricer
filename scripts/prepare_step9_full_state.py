#!/usr/bin/env python3
"""Create an idempotent full-2020+ state by backing up and extending the completed 20k state."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from prithvi.step6_state import connect,initialize_rows,metadata_value,transaction,utc_now  # noqa:E402
from prithvi.v2_bounded import ensure_counters  # noqa:E402

SOURCE=ROOT/"artifacts/step6/retrieval_state.sqlite"
BOUNDED=ROOT/"artifacts/step6/v2_bounded_state.sqlite"
STATE=ROOT/"artifacts/step9/v2_full_state.sqlite"
SELECTION=ROOT/"artifacts/step6/v2_2020_selection.parquet"


def fetch_rows(source: sqlite3.Connection,table: str,ids: list[int],columns: str="*") -> list[tuple]:
    output=[]
    for start in range(0,len(ids),800):
        batch=ids[start:start+800]; placeholders=",".join("?" for _ in batch)
        output.extend(tuple(row) for row in source.execute(f"SELECT {columns} FROM {table} WHERE source_row_id IN ({placeholders})",batch))
    return output


def validate_existing() -> dict:
    state=connect(STATE)
    try:
        total=state.execute("SELECT count(*) FROM row_state").fetchone()[0]
        terminal=state.execute("SELECT count(*) FROM row_state WHERE status IN ('terminal_ineligible','embedding_complete')").fetchone()[0]
        if total!=108881:raise RuntimeError("Existing Step 9 state row count changed")
        if int(json.loads(state.execute("SELECT value FROM metadata WHERE key='eo_contract_version'").fetchone()[0]))!=2:raise RuntimeError("Step 9 state contract changed")
        metadata_value(state,"step9_rows_already_complete",23930)
        metadata_value(state,"step9_rows_remaining_at_launch",84951)
        return {"rows_total":total,"terminal":terminal,"state":"existing_valid"}
    finally:state.close()


def main() -> None:
    selection=pd.read_parquet(SELECTION).sort_values("source_row_id").reset_index(drop=True)
    if len(selection)!=108881 or selection.source_row_id.nunique()!=len(selection):raise RuntimeError("Frozen 2020+ selection identity changed")
    if STATE.exists():
        print(json.dumps(validate_existing(),sort_keys=True));return
    STATE.parent.mkdir(parents=True,exist_ok=True); temporary=STATE.with_suffix(".sqlite.tmp")
    if temporary.exists():temporary.unlink()
    source_bounded=sqlite3.connect(f"file:{BOUNDED}?mode=ro",uri=True); destination=sqlite3.connect(temporary)
    source_bounded.backup(destination); destination.close(); source_bounded.close(); temporary.replace(STATE)
    source=sqlite3.connect(f"file:{SOURCE}?mode=ro",uri=True); source.row_factory=sqlite3.Row
    state=connect(STATE)
    try:
        original={int(row[0]) for row in state.execute("SELECT source_row_id FROM row_state")}
        if len(original)!=20000:raise RuntimeError("Completed bounded state no longer contains exactly 20,000 rows")
        if state.execute("SELECT count(*) FROM row_state WHERE status NOT IN ('terminal_ineligible','embedding_complete')").fetchone()[0]:raise RuntimeError("Bounded state is not fully terminal")
        missing=selection[~selection.source_row_id.isin(original)].copy(); missing_ids=missing.source_row_id.astype(int).tolist()
        source_rows=[]
        for start in range(0,len(missing_ids),800):
            batch=missing_ids[start:start+800]; placeholders=",".join("?" for _ in batch)
            source_rows.extend(dict(row) for row in source.execute(f"SELECT * FROM row_state WHERE source_row_id IN ({placeholders})",batch))
        if len(source_rows)!=88881:raise RuntimeError("A remaining 2020+ row is absent from preserved materialization")
        initialize_rows(state,source_rows)
        with transaction(state):
            state.executemany("UPDATE row_state SET status='pending_fmask',terminal_reason=NULL,attempt_count=0,last_error_code=NULL,candidate_count=4,selected_frame_count=0,embedding_sha256=NULL,provenance_source='step9_v2_full_planetary_computer',updated_at=? WHERE source_row_id=?",[(utc_now(),value) for value in missing_ids])
        ineligible=missing.loc[~missing.v2_t4_available.astype(bool),"source_row_id"].astype(int).tolist()
        with transaction(state):
            state.executemany("UPDATE row_state SET status='terminal_ineligible',terminal_reason='metadata_proxy_fewer_than_four_spaced_frames',candidate_count=0,selected_frame_count=0,provenance_source='eo_contract_v2_local_selector',updated_at=? WHERE source_row_id=?",[(utc_now(),value) for value in ineligible])
        eligible=missing[missing.v2_t4_available.astype(bool)]
        associations=[]; product_ids=set()
        for row in eligible.itertuples(index=False):
            products=str(row.selected_product_ids).split("|")
            if len(products)!=4 or len(set(products))!=4:raise RuntimeError("Frozen Step 9 eligible row lacks exact unique T4")
            for order,product in enumerate(products):associations.append((int(row.source_row_id),product,order));product_ids.add(product)
        ordered=sorted(product_ids); products=[]
        for start in range(0,len(ordered),800):
            batch=ordered[start:start+800]; placeholders=",".join("?" for _ in batch)
            products.extend(tuple(row) for row in source.execute(f"SELECT product_id,collection,acquisition_time,assets_json,granule_cloud_percent,stable_item_url FROM products WHERE product_id IN ({placeholders})",batch))
        if len(products)!=len(product_ids):raise RuntimeError("Selected product absent from materialization")
        with transaction(state):
            state.executemany("INSERT OR IGNORE INTO products(product_id,collection,acquisition_time,assets_json,granule_cloud_percent,stable_item_url) VALUES(?,?,?,?,?,?)",products)
            state.executemany("INSERT OR IGNORE INTO row_candidates(source_row_id,product_id,candidate_order) VALUES(?,?,?)",associations)
        ensure_counters(state); counter=state.execute("SELECT * FROM v2_counters WHERE singleton=1").fetchone()
        baseline={"requests":int(counter[1]),"bytes_transferred":int(counter[2]),"errors":int(counter[3]),"throttles":int(counter[4]),"retries":int(counter[5])}
        metadata_value(state,"eo_contract_version",2);metadata_value(state,"eo_contract_path","configs/eo_contract_v2.yaml")
        metadata_value(state,"v2_bounded_rows_total",108881);metadata_value(state,"v2_bounded_eligible_total",int(selection.v2_t4_available.sum()))
        metadata_value(state,"step9_rows_total_2020plus",108881);metadata_value(state,"step9_rows_already_complete",23930)
        metadata_value(state,"step9_rows_remaining_at_launch",84951);metadata_value(state,"step9_metadata_eligible_total",int(selection.v2_t4_available.sum()))
        metadata_value(state,"step9_counter_baseline",baseline);metadata_value(state,"step9_exploratory_ids_preserved",20000)
        if state.execute("SELECT count(*) FROM row_state WHERE year<2020").fetchone()[0]:raise RuntimeError("Historical row entered Step 9 state")
        if state.execute("SELECT count(*) FROM row_state rs WHERE status='pending_fmask' AND (SELECT count(*) FROM row_candidates rc WHERE rc.source_row_id=rs.source_row_id)<>4").fetchone()[0]:raise RuntimeError("Pending row lacks exact four selected products")
        print(json.dumps({"rows_total":108881,"rows_already_complete":23930,"rows_remaining":84951,"metadata_eligible":int(selection.v2_t4_available.sum()),"new_metadata_ineligible":len(ineligible),"state":"created"},sort_keys=True))
    finally:state.close();source.close()


if __name__=="__main__":main()
