#!/usr/bin/env python3
"""Pre-TEST uniform-weight label-permutation audit for frozen Step 12 D/E."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import run_step10_confirmatory as s10  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import file_sha256, load_embeddings, load_tabular, probability_metrics  # noqa: E402

OUT = ROOT / "artifacts/step12"; CONFIG = ROOT / "configs/step12_two_stage_final_models.yaml"
FREEZE = OUT / "model_freeze.json"; SOURCE = ROOT / "fire_dataset_v1.0.0.parquet"; EMBEDDINGS = ROOT / "artifacts/step9/v2_full_embeddings.parquet"
SEED = 20260820


def main() -> None:
    if (OUT / "test_opened_once.json").exists(): raise SystemExit("STOP: TEST already opened")
    config = yaml.safe_load(CONFIG.read_text()); freeze = json.loads(FREEZE.read_text())
    if freeze != {"status":"frozen_before_test","config_sha256":file_sha256(CONFIG),"test_opened":False}: raise SystemExit("STOP: config gate failed")
    manifest = pd.read_csv(OUT / "split_manifest.csv"); dev = manifest[manifest.split.isin(["train","validation"])].copy()
    tab = load_tabular(SOURCE, dev.source_row_id); data = dev.drop(columns=[column for column in s10.DYNAMIC+s10.STATIC if column in dev.columns]).merge(tab,on="source_row_id",validate="one_to_one").merge(load_embeddings(EMBEDDINGS,dev.source_row_id),on="source_row_id",validate="one_to_one")
    train=data[data.split=="train"].sort_values("source_row_id").reset_index(drop=True); validation=data[data.split=="validation"].sort_values("source_row_id").reset_index(drop=True)
    yt=train.is_fire.to_numpy(np.int8); yv=validation.is_fire.to_numpy(np.int8); dp=joblib.load(ROOT/config["preprocessors"]["D"]["path"])
    matrices={"D":(np.asarray(dp.transform(train[s10.DYNAMIC]),np.float32),np.asarray(dp.transform(validation[s10.DYNAMIC]),np.float32)),"E":(np.stack(train.embedding).astype(np.float32),np.stack(validation.embedding).astype(np.float32))}
    records=[]
    for repeat in range(30):
        shuffled=np.random.default_rng(SEED+1000+repeat).permutation(yt)
        for name,(xt,xv) in matrices.items():
            definition=config["base_models"][name]; parameters=dict(definition["hyperparameters"]); parameters.update({"tree_method":"hist","device":"cuda","seed":SEED+1000+repeat})
            booster=xgb.train(parameters,xgb.DMatrix(xt,label=shuffled,weight=np.ones(len(yt)),feature_names=definition["feature_names"]),num_boost_round=int(definition["best_iteration"])+1,verbose_eval=False)
            probability=booster.predict(xgb.DMatrix(xv,feature_names=definition["feature_names"])); metric=probability_metrics(yv,probability); records.append({"repeat":repeat,"model":name,"pr_auc":metric["pr_auc"],"roc_auc":metric["roc_auc"],"weighting":"uniform"})
    frame=pd.DataFrame(records); frame.to_csv(OUT/"permutation_controls_uniform.csv",index=False)
    summary=frame.groupby("model").agg(mean_pr=("pr_auc","mean"),sd_pr=("pr_auc","std"),mean_roc=("roc_auc","mean"),sd_roc=("roc_auc","std"),p05_roc=("roc_auc",lambda x:x.quantile(.05)),p95_roc=("roc_auc",lambda x:x.quantile(.95))).to_dict("index")
    clean=all(.45<=value["mean_roc"]<=.55 and value["p05_roc"]<=.5<=value["p95_roc"] for value in summary.values())
    config["permutation_summary_label_weighted_confounded"]=config.pop("permutation_summary")
    config["permutation_summary_uniform"]=summary; config["permutation_control_clean"]=clean
    config["permutation_weighting_note"]="Uniform weights are required for the null because real component weights were constructed from same-label clusters; carrying them into shuffled-label fits leaks label-derived weighting information."
    temporary=CONFIG.with_suffix(CONFIG.suffix+".tmp"); temporary.write_text(yaml.safe_dump(config,sort_keys=False)); temporary.replace(CONFIG)
    atomic_json(FREEZE,{"status":"frozen_before_test","config_sha256":file_sha256(CONFIG),"test_opened":False})
    payload={"status":"PASS" if clean else "FAIL","clean":clean,"summary":summary,"test_opened":False,"config_sha256":file_sha256(CONFIG)}
    temporary=OUT/"permutation_audit.json.tmp"; temporary.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n"); temporary.replace(OUT/"permutation_audit.json")
    print(json.dumps(payload,sort_keys=True))
    if not clean: raise SystemExit("STOP: uniform-weight permutation control failed")


if __name__=="__main__":main()
