"""Progress accounting for the full 2020+ eo_contract_v2 mining run."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .grouped_cmr import atomic_json
from .step6_state import transaction
from .v2_bounded import ensure_counters, metadata_json


def set_run_started(state: sqlite3.Connection) -> str:
    existing=state.execute("SELECT value FROM metadata WHERE key='step9_run_started_at'").fetchone()
    if existing is not None:
        return str(json.loads(existing[0]))
    started=datetime.now(timezone.utc).isoformat()
    with transaction(state):
        state.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES('step9_run_started_at',?)",(json.dumps(started),))
        state.execute("UPDATE v2_counters SET last_error=NULL WHERE singleton=1")
    return started


def write_step9_progress(state: sqlite3.Connection,path: Path,status: str,*,last_error: str|None=None) -> dict[str,Any]:
    ensure_counters(state)
    counts={str(row[0]):int(row[1]) for row in state.execute("SELECT status,count(*) FROM row_state GROUP BY status")}
    counter=state.execute("SELECT * FROM v2_counters WHERE singleton=1").fetchone()
    baseline=metadata_json(state,"step9_counter_baseline")
    total=int(metadata_json(state,"step9_rows_total_2020plus"))
    already=int(metadata_json(state,"step9_rows_already_complete"))
    remaining_at_launch=int(metadata_json(state,"step9_rows_remaining_at_launch"))
    eligible=int(metadata_json(state,"step9_metadata_eligible_total"))
    embeddings=counts.get("embedding_complete",0); terminal=counts.get("terminal_ineligible",0)
    assessed_total=embeddings+terminal; assessed_this=max(0,assessed_total-already)
    started=metadata_json(state,"step9_run_started_at") if state.execute("SELECT 1 FROM metadata WHERE key='step9_run_started_at'").fetchone() else None
    rate=0.0; eta=None
    if started and assessed_this:
        elapsed=max(1e-6,(datetime.now(timezone.utc)-datetime.fromisoformat(str(started))).total_seconds())
        rate=3600.0*assessed_this/elapsed
        eta=max(0,total-assessed_total)/rate if rate else None
    checkpoint=state.execute("SELECT max(updated_at) FROM row_state WHERE status IN ('terminal_ineligible','embedding_complete')").fetchone()[0]
    latest=state.execute("SELECT last_error_code FROM row_state WHERE last_error_code IS NOT NULL ORDER BY updated_at DESC LIMIT 1").fetchone()
    payload={
        "status":status,"rows_total_2020plus":total,"rows_already_complete":already,
        "rows_remaining_at_launch":remaining_at_launch,"rows_assessed_this_run":assessed_this,
        "EO_eligible_total":eligible,"terminally_ineligible_total":terminal,
        "embeddings_complete_total":embeddings,
        "pending":counts.get("pending_fmask",0),"processing":counts.get("processing",0),
        "retryable_failures":counts.get("retryable_failure",0),
        "requests":max(0,int(counter[1])-int(baseline["requests"])),
        "bytes_transferred":max(0,int(counter[2])-int(baseline["bytes_transferred"])),
        "errors":max(0,int(counter[3])-int(baseline["errors"])),
        "throttles":max(0,int(counter[4])-int(baseline["throttles"])),
        "retries":max(0,int(counter[5])-int(baseline["retries"])),
        "rows_per_hour":rate,"ETA_hours":eta,"last_successful_checkpoint":checkpoint,
        "last_error":last_error or counter[7] or (latest[0] if latest else None),
        "updated_at":datetime.now(timezone.utc).isoformat(),"eo_contract_version":2,
        "raster_backend":"Planetary Computer","io_workers":8,"fmask_requests":0,
        "contains_credentials":False,"contains_signed_urls":False,
    }
    atomic_json(path,payload); return payload
