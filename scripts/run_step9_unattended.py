#!/usr/bin/env python3
"""Detached supervisor for remaining full 2020+ eo_contract_v2 mining."""

from __future__ import annotations

import argparse,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from prithvi.step6_state import connect,recover_interrupted_rows  # noqa:E402
from prithvi.step9_full import set_run_started,write_step9_progress  # noqa:E402
from prithvi.v2_bounded import export_v2_artifacts  # noqa:E402

STATE=ROOT/"artifacts/step9/v2_full_state.sqlite";PROGRESS=ROOT/"artifacts/step9/v2_full_progress.json"
EMBEDDINGS=ROOT/"artifacts/step9/v2_full_embeddings.parquet";PROVENANCE=ROOT/"artifacts/step9/v2_full_provenance.parquet"

def runnable(state:object)->int:
    return int(state.execute("SELECT count(*) FROM row_state WHERE year>=2020 AND status IN ('pending_fmask','retryable_failure') AND attempt_count<3").fetchone()[0])

def main()->None:
    parser=argparse.ArgumentParser();parser.add_argument("--chunk-size",type=int,default=512);parser.add_argument("--io-workers",type=int,default=8);args=parser.parse_args()
    if args.chunk_size!=512 or args.io_workers!=8:raise SystemExit("STOP: Step 9 approved configuration is exactly 512-row chunks and 8 I/O workers")
    state=connect(STATE)
    if state.execute("SELECT count(*) FROM row_state WHERE year<2020").fetchone()[0]:raise SystemExit("STOP: pre-2020 row in Step 9 state")
    recover_interrupted_rows(state,minimum_year=2020);set_run_started(state);write_step9_progress(state,PROGRESS,"RUNNING")
    first=True;since_export=0
    try:
        while runnable(state):
            size=min(runnable(state),8 if first else args.chunk_size);first=False
            command=[sys.executable,str(ROOT/"scripts/run_step6_v2_bounded_retrieval.py"),"--max-new-rows",str(size),"--io-workers","8","--state-database",str(STATE),"--progress-output",str(PROGRESS),"--step9-mode"]
            completed=subprocess.run(command,cwd=ROOT,check=False)
            if completed.returncode:
                write_step9_progress(state,PROGRESS,"FAILED",last_error=f"step9_child_exit_{completed.returncode}");raise SystemExit(completed.returncode)
            since_export+=size
            if since_export>=4096 or size==8:
                export_v2_artifacts(state,EMBEDDINGS,PROVENANCE);since_export=0
            write_step9_progress(state,PROGRESS,"RUNNING");time.sleep(2)
        total=state.execute("SELECT count(*) FROM row_state").fetchone()[0]
        terminal=state.execute("SELECT count(*) FROM row_state WHERE status IN ('terminal_ineligible','embedding_complete')").fetchone()[0]
        unresolved=state.execute("SELECT count(*) FROM row_state WHERE status NOT IN ('terminal_ineligible','embedding_complete')").fetchone()[0]
        status="COMPLETE" if terminal==total and unresolved==0 else "FAILED"
        error=None if status=="COMPLETE" else "no_runnable_rows_before_full_terminal_state"
        export_v2_artifacts(state,EMBEDDINGS,PROVENANCE);write_step9_progress(state,PROGRESS,status,last_error=error)
    finally:state.close()


if __name__=="__main__":main()
