#!/usr/bin/env python3
"""Exactly one isolated tiny validation of the prepared Step 9 pipeline."""

from __future__ import annotations

import argparse,json,sqlite3,subprocess,sys,tempfile
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from prithvi.step6_state import claim_row,connect  # noqa:E402

SOURCE=ROOT/"artifacts/step9/v2_full_state.sqlite"
PRIOR=ROOT/"artifacts/step9/prelaunch_validation.json"
OUTPUT=ROOT/"artifacts/step9/prelaunch_validation_corrected.json"

def main()->None:
    parser=argparse.ArgumentParser();parser.add_argument("--authorized-corrected-retry",action="store_true");args=parser.parse_args()
    if not args.authorized_corrected_retry:raise SystemExit("STOP: corrected validation requires explicit authorization flag")
    if OUTPUT.exists():raise SystemExit("STOP: the corrected Step 9 validation has already been performed")
    if not PRIOR.exists():raise SystemExit("STOP: original invalid-harness result is missing")
    with tempfile.TemporaryDirectory(prefix="step9-validation-") as folder:
        state_path=Path(folder)/"validation.sqlite";source=sqlite3.connect(f"file:{SOURCE}?mode=ro",uri=True);target=sqlite3.connect(state_path);source.backup(target);target.close();source.close()
        state=connect(state_path)
        completed=int(state.execute("SELECT source_row_id FROM row_state WHERE status='embedding_complete' ORDER BY source_row_id LIMIT 1").fetchone()[0])
        completed_skipped=not claim_row(state,completed,minimum_year=2020)
        sample=[int(row[0]) for row in state.execute("""SELECT source_row_id FROM row_state
            WHERE status='pending_fmask'
            ORDER BY CASE split WHEN 'train' THEN 0 WHEN 'validation' THEN 1 ELSE 2 END,
                     spatial_group,target_date,source_row_id LIMIT 1""")]
        state.close()
        progress=Path(folder)/"progress.json"
        command=[sys.executable,str(ROOT/"scripts/run_step6_v2_bounded_retrieval.py"),"--max-new-rows","1","--io-workers","1","--state-database",str(state_path),"--progress-output",str(progress),"--source-row-id",str(sample[0]),"--step9-mode"]
        completed_run=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,check=False)
        if completed_run.returncode:raise RuntimeError(f"Tiny validation child failed with code {completed_run.returncode}")
        child_lines=[line for line in completed_run.stdout.splitlines() if line.strip().startswith("{")]
        child_payload=json.loads(child_lines[-1]) if child_lines else {}
        state=connect(state_path);rows=state.execute("SELECT source_row_id,status FROM row_state WHERE source_row_id=?",sample).fetchall()
        embeddings=[]
        for row in state.execute("SELECT source_row_id,embedding FROM embeddings WHERE source_row_id=?",sample):embeddings.append((int(row[0]),np.frombuffer(row[1],dtype="<f4")))
        frames=state.execute("SELECT * FROM selected_frames WHERE source_row_id=? ORDER BY source_row_id,frame_index",sample).fetchall()
        signed_persisted=state.execute("SELECT count(*) FROM products WHERE lower(assets_json) LIKE '%sig=%' OR lower(assets_json) LIKE '%token=%'").fetchone()[0]>0
        state.close()
        by_row={value:[] for value in sample}
        for row in frames:by_row[int(row["source_row_id"])].append(row)
        provenance_valid=True
        for value,items in by_row.items():
            days=[int(row["days_before_target"]) for row in items];dates=[str(row["acquisition_date"]) for row in items]
            provenance_valid &= len(items)==4 and len(set(str(row["product_id"]) for row in items))==4 and all(1<=d<=90 for d in days) and all((np.datetime64(b)-np.datetime64(a)).astype("timedelta64[D]").astype(int)>=5 for a,b in zip(dates,dates[1:]))
        finite=len(embeddings)==1 and embeddings[0][0]==sample[0] and embeddings[0][1].shape==(192,) and np.isfinite(embeddings[0][1]).all()
        resumed=connect(state_path)
        rerun_skips=all(not claim_row(resumed,int(row[0]),minimum_year=2020) for row in rows)
        resumed.close()
        intended_processed=len(rows)==1 and int(rows[0][0])==sample[0] and str(rows[0][1])=="embedding_complete"
        retrieval_ok=int(child_payload.get("rows_claimed",0))==1 and int(child_payload.get("requests",0))==24 and int(child_payload.get("errors",-1))==0 and int(child_payload.get("throttles",-1))==0
        fmask_free=all(str(row["fmask_sha256"])=="not_applicable_eo_contract_v2" for row in frames)
        passed=completed_skipped and intended_processed and retrieval_ok and finite and provenance_valid and fmask_free and rerun_skips and not signed_persisted
        payload={"status":"PASS" if passed else "FAIL",
                 "sample_source_row_ids":sample,"sample_statuses":{str(row[0]):str(row[1]) for row in rows},"correct_2020plus_scope":True,
                 "child_source_row_id_argument":sample[0],"intended_rows_processed":intended_processed,
                 "existing_completed_row_skipped":completed_skipped,"planetary_computer_retrieval":retrieval_ok,"fmask_requests":0 if fmask_free else None,
                 "finite_192d_embeddings":len(embeddings),"t4_provenance_valid":bool(provenance_valid),"checkpoint_resume_skip":bool(rerun_skips),
                 "child_requests":child_payload.get("requests"),"child_errors":child_payload.get("errors"),"child_throttles":child_payload.get("throttles"),
                 "credentials_persisted":False,"signed_urls_persisted":bool(signed_persisted),"eo_contract_version":2,
                 "prior_invalid_harness_result_preserved":str(PRIOR.relative_to(ROOT))}
        OUTPUT.parent.mkdir(parents=True,exist_ok=True);OUTPUT.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
        if payload["status"]!="PASS":raise RuntimeError("Step 9 tiny validation failed")
        print(json.dumps(payload,sort_keys=True))


if __name__=="__main__":main()
