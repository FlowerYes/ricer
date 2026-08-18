#!/usr/bin/env python3
"""Step 12: local-only static susceptibility plus dynamic hazard architecture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import BallTree
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import run_step10_confirmatory as s10  # noqa: E402
import run_step11_fusion_holdout as s11  # noqa: E402
from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import (  # noqa: E402
    calibration_bins, file_sha256, load_embeddings, load_tabular,
    probability_metrics, select_f1_threshold, threshold_metrics,
)

OUT = ROOT / "artifacts/step12"; MODELS = OUT / "models"; FIGURES = OUT / "figures"
SOURCE = ROOT / "fire_dataset_v1.0.0.parquet"
EMBEDDINGS = ROOT / "artifacts/step9/v2_full_embeddings.parquet"
PROVENANCE = ROOT / "artifacts/step9/v2_full_provenance.parquet"
EO_CONTRACT = ROOT / "configs/eo_contract_v2.yaml"; FEATURE_POLICY = ROOT / "configs/feature_policy.yaml"
FINAL_CONFIG = ROOT / "configs/step12_two_stage_final_models.yaml"
DESIGN_FREEZE = OUT / "design_freeze.json"; MODEL_FREEZE = OUT / "model_freeze.json"; TEST_MARKER = OUT / "test_opened_once.json"
SEED = 20260820
DYNAMIC = s10.DYNAMIC
STATIC_BASE = ["latitude", "longitude", "sea_distance"]
STATIC_PRIOR = ["latitude", "longitude", "sea_distance", "prior_fire_rate", "coarse_prior_fire_rate", "prior_support_log1p"]
RISK_BANDS = s10.RISK_BANDS
TRAIN_END = pd.Timestamp("2020-12-31"); VALID_START = pd.Timestamp("2021-02-01"); VALID_END = pd.Timestamp("2021-06-30"); TEST_START = pd.Timestamp("2021-08-01")


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet": frame.to_parquet(temporary, index=False, compression="zstd")
    else: frame.to_csv(temporary, index=False)
    temporary.replace(path)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n"); temporary.replace(path)


def row_hash(frame: pd.DataFrame) -> str:
    return hashlib.sha256("\n".join(map(str, frame.source_row_id.sort_values().astype(int))).encode()).hexdigest()


class UnionFind:
    def __init__(self, n: int) -> None: self.parent=np.arange(n); self.rank=np.zeros(n,dtype=np.int8)
    def find(self, x: int) -> int:
        while self.parent[x]!=x: self.parent[x]=self.parent[self.parent[x]]; x=int(self.parent[x])
        return x
    def union(self, a: int, b: int) -> None:
        a,b=self.find(a),self.find(b)
        if a==b:return
        if self.rank[a]<self.rank[b]:a,b=b,a
        self.parent[b]=a
        if self.rank[a]==self.rank[b]:self.rank[a]+=1


def components(frame: pd.DataFrame) -> pd.DataFrame:
    outputs=[]
    for (split,label),part in frame.groupby(["split","is_fire"],sort=True):
        part=part.sort_values(["target_date","source_row_id"]).reset_index(drop=True)
        dates=part.target_date.to_numpy(dtype="datetime64[D]").astype(np.int64)
        coordinates=np.radians(part[["latitude","longitude"]].to_numpy(float)); union=UnionFind(len(part))
        for day in np.unique(dates):
            current=np.flatnonzero(dates==day); active=np.flatnonzero((dates>=day-14)&(dates<=day))
            tree=BallTree(coordinates[active],metric="haversine")
            neighbours=tree.query_radius(coordinates[current],r=10/6371.0088,return_distance=False)
            for position,near in zip(current,neighbours):
                for other in active[near]: union.union(int(position),int(other))
        roots=np.array([union.find(i) for i in range(len(part))]); mapping={root:f"{split}_{label}_c{index:07d}" for index,root in enumerate(sorted(set(roots)))}
        identifiers=np.array([mapping[root] for root in roots]); sizes=pd.Series(identifiers).value_counts().to_dict(); weight=np.array([1/sizes[value] for value in identifiers],float); weight/=weight.mean()
        outputs.append(pd.DataFrame({"source_row_id":part.source_row_id.astype(np.int64),"component_id":identifiers,"component_size":[sizes[value] for value in identifiers],"component_weight":weight}))
    return pd.concat(outputs,ignore_index=True)


def spent_test_ids() -> set[int]:
    paths=[ROOT/"artifacts/step6/model_benchmark/matched_cohort.csv",ROOT/"artifacts/step10/matched_cohort.csv",ROOT/"artifacts/step11/fresh_matched_cohort.csv"]
    result:set[int]=set()
    for path in paths:
        frame=pd.read_csv(path,usecols=["source_row_id","split"]); result|=set(frame.loc[frame.split=="test","source_row_id"].astype(int))
    return result


def assign_split(date: pd.Series) -> pd.Series:
    values=np.full(len(date),"embargo",dtype=object)
    values[date<=TRAIN_END]="train"; values[date.between(VALID_START,VALID_END)]="validation"; values[date>=TEST_START]="test"
    return pd.Series(values,index=date.index)


def manifests() -> None:
    static={"policy":"persistent context only","features":[
        {"name":"latitude","source":"source parquet","why_static":"fixed observation location","leakage_justification":"coordinate known before D; legitimate susceptibility context"},
        {"name":"longitude","source":"source parquet","why_static":"fixed observation location","leakage_justification":"coordinate known before D; legitimate susceptibility context"},
        {"name":"sea_distance","source":"source parquet","why_static":"persistent coastal/geographic context","leakage_justification":"not target-day or post-event"},
        {"name":"prior_fire_rate","source":"TRAIN labels only, 1-degree cell","why_static":"smoothed historical local propensity","leakage_justification":"validation/test labels never enter mapping; fine cell shrunk to TRAIN coarse prior"},
        {"name":"coarse_prior_fire_rate","source":"TRAIN labels only, 3-degree cell","why_static":"hierarchical regional propensity","leakage_justification":"TRAIN-only beta shrinkage toward global TRAIN rate"},
        {"name":"prior_support_log1p","source":"TRAIN observations only","why_static":"reliability/support of local prior","leakage_justification":"counts exclude validation/test"},
    ],"excluded":["current weather","calendar","Prithvi embeddings","target/post-event information"]}
    dynamic={"policy":"time-varying hazard only","tabular_features":[
        {"name":name,"source":"feature_policy.yaml ALLOWED_DYNAMIC","leakage_justification":"known at prediction cutoff before D"} for name in DYNAMIC
    ],"eo_feature":{"name":"Prithvi T4 192-D embedding","source":"eo_contract_v2 frozen pre-event acquisitions","leakage_justification":"four frames strictly in [D-90,D); no D/post-D"},"excluded_static":["latitude","longitude","sea_distance","station","cell","TRAIN-derived fire prior"],"weather_exclusion":"All 170 weather/environmental fields remain UNCERTAIN_TIMING in feature_policy.yaml and are excluded."}
    write_json(OUT/"static_feature_manifest.json",static); write_json(OUT/"dynamic_feature_manifest.json",dynamic)


def design() -> None:
    if DESIGN_FREEZE.exists() or MODEL_FREEZE.exists() or TEST_MARKER.exists(): raise SystemExit("STOP: Step 12 design already frozen/evaluated")
    OUT.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True); FIGURES.mkdir(parents=True,exist_ok=True); manifests()
    meta=pd.read_parquet(EMBEDDINGS,columns=["source_row_id","target_date","sensor_composition","embedding_sha256"]); spent=spent_test_ids(); meta=meta[~meta.source_row_id.isin(spent)].copy(); meta.target_date=pd.to_datetime(meta.target_date); meta["split"]=assign_split(meta.target_date); meta=meta[meta.split!="embargo"].copy()
    tabular=load_tabular(SOURCE,meta.source_row_id); labels=pd.read_parquet(SOURCE,columns=["is_fire"]); labels.insert(0,"source_row_id",np.arange(len(labels),dtype=np.int64))
    data=meta.merge(tabular,on="source_row_id",validate="one_to_one").merge(labels[labels.source_row_id.isin(set(meta.source_row_id.astype(int)))],on="source_row_id",validate="one_to_one")
    component=components(data); data=data.merge(component,on="source_row_id",validate="one_to_one")
    if data.groupby("component_id").split.nunique().max()!=1: raise RuntimeError("component crosses split")
    data["fine_cell"]=[f"f{math.floor(a)}_{math.floor(o)}" for a,o in zip(data.latitude,data.longitude)]; data["coarse_cell"]=[f"c{math.floor(a/3)}_{math.floor(o/3)}" for a,o in zip(data.latitude,data.longitude)]
    columns=["source_row_id","split","is_fire","target_date","year","month","season","latitude","longitude","sea_distance","fine_cell","coarse_cell","component_id","component_size","component_weight","sensor_composition","embedding_sha256"]
    data=data[columns].sort_values(["split","source_row_id"]).reset_index(drop=True); write_frame(OUT/"split_manifest.csv",data); write_frame(OUT/"spatiotemporal_components.csv",data[["source_row_id","split","component_id","component_size","component_weight"]])
    counts=data.groupby("split").agg(rows=("source_row_id","size"),positives=("is_fire","sum"),components=("component_id","nunique"),fine_cells=("fine_cell","nunique")).to_dict("index")
    effective={split:float(part.component_weight.sum()**2/(part.component_weight.pow(2).sum())) for split,part in data.groupby("split")}
    summary={"status":"split_frozen_before_modeling","eligible_embeddings":104068,"spent_test_rows_excluded":len(spent),"embargo_rows_excluded":2483,"counts":counts,"effective_sample_size":effective,"component_rule":{"distance_km":10,"days":14,"same_label":True},"row_hashes":{split:row_hash(part) for split,part in data.groupby("split")},"time_windows":{"train_end":str(TRAIN_END.date()),"validation":[str(VALID_START.date()),str(VALID_END.date())],"test_start":str(TEST_START.date())},"test_metrics_opened":False,"eo_contract_sha256":file_sha256(EO_CONTRACT),"feature_policy_sha256":file_sha256(FEATURE_POLICY),"embedding_sha256":file_sha256(EMBEDDINGS)}
    write_json(OUT/"design_summary.json",summary); atomic_json(DESIGN_FREEZE,{"status":summary["status"],"summary_sha256":file_sha256(OUT/"design_summary.json"),"split_sha256":file_sha256(OUT/"split_manifest.csv"),"row_hashes":summary["row_hashes"],"test_metrics_opened":False}); print(json.dumps(summary,sort_keys=True,default=str))


def load_data(ids: pd.DataFrame, embeddings: bool=True) -> pd.DataFrame:
    frame=ids.copy(); frame.target_date=pd.to_datetime(frame.target_date); tab=load_tabular(SOURCE,frame.source_row_id); frame=frame.drop(columns=[column for column in STATIC_BASE+DYNAMIC if column in frame.columns]); frame=frame.merge(tab,on="source_row_id",validate="one_to_one")
    if embeddings: frame=frame.merge(load_embeddings(EMBEDDINGS,frame.source_row_id),on="source_row_id",validate="one_to_one")
    return frame


def fit_prior(train: pd.DataFrame, weight: np.ndarray|None=None) -> dict[str,Any]:
    work=train.copy(); w=np.ones(len(work)) if weight is None else np.asarray(weight,float); work["_w"]=w; work["_wy"]=w*work.is_fire.to_numpy(float); global_rate=float(work._wy.sum()/work._w.sum())
    coarse=work.groupby("coarse_cell").agg(weighted_rows=("_w","sum"),weighted_fires=("_wy","sum")); coarse["coarse_prior_fire_rate"]=(coarse.weighted_fires+50*global_rate)/(coarse.weighted_rows+50)
    fine=work.groupby(["fine_cell","coarse_cell"]).agg(weighted_rows=("_w","sum"),weighted_fires=("_wy","sum")).reset_index(); fine=fine.merge(coarse[["coarse_prior_fire_rate"]],left_on="coarse_cell",right_index=True); fine["prior_fire_rate"]=(fine.weighted_fires+20*fine.coarse_prior_fire_rate)/(fine.weighted_rows+20)
    return {"global_rate":global_rate,"coarse":coarse.reset_index(),"fine":fine}


def apply_prior(frame: pd.DataFrame, mapping: dict[str,Any]) -> pd.DataFrame:
    result=frame.copy(); coarse=mapping["coarse"].set_index("coarse_cell"); fine=mapping["fine"].set_index("fine_cell")
    result["coarse_prior_fire_rate"]=result.coarse_cell.map(coarse.coarse_prior_fire_rate).fillna(mapping["global_rate"])
    result["prior_fire_rate"]=result.fine_cell.map(fine.prior_fire_rate).fillna(result.coarse_prior_fire_rate)
    result["prior_support_log1p"]=np.log1p(result.fine_cell.map(fine.weighted_rows).fillna(0).astype(float)); return result


def static_preprocessor(columns: list[str]) -> ColumnTransformer:
    return ColumnTransformer([("static",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),columns)],remainder="drop",verbose_feature_names_out=True)


def tune_one(name: str,xt:np.ndarray,yt:np.ndarray,xv:np.ndarray,yv:np.ndarray,names:list[str],weights:np.ndarray,backend:dict[str,Any]) -> tuple[dict[str,Any],list[dict[str,Any]],xgb.Booster,np.ndarray,np.ndarray]:
    best=None; records=[]
    for index,search in enumerate(s10.trial_grid()):
        booster,pt,pv,iteration,parameters=s10.fit_one(xt,yt,xv,yv,names,search,backend,weights,early_stopping=75); vm=probability_metrics(yv,pv); tm=probability_metrics(yt,pt); row={"model":name,"trial":index,**search,"best_iteration":iteration,"validation_pr_auc":vm["pr_auc"],"validation_roc_auc":vm["roc_auc"],"validation_brier":vm["brier_score"],"train_pr_auc":tm["pr_auc"],"train_roc_auc":tm["roc_auc"]}; records.append(row); rank=(row["validation_pr_auc"],-vm["log_loss"],-index)
        if best is None or rank>best[0]: best=(rank,booster,pt,pv,iteration,parameters,search)
    _,booster,pt,pv,iteration,parameters,search=best; definition={"hyperparameters":parameters,"selected_search":search,"best_iteration":iteration,"feature_names":names,"threshold":select_f1_threshold(yv,pv),"train_metrics":probability_metrics(yt,pt),"validation_metrics":probability_metrics(yv,pv)}; return definition,records,booster,pt,pv


def oof_predictions(train:pd.DataFrame,definitions:dict[str,Any],selected_static:list[str],backend:dict[str,Any],background_weight:float) -> pd.DataFrame:
    work=train.sort_values("source_row_id").reset_index(drop=True); y=work.is_fire.to_numpy(np.int8); groups=work.component_id.astype(str).to_numpy(); density=work.component_weight.to_numpy(float); sample=density*np.where(y==1,1.0,background_weight); emb=np.stack(work.embedding).astype(np.float32); output={name:np.full(len(work),np.nan) for name in ["G","D","E"]}; folds=np.full(len(work),-1); splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    for fold,(fit,hold) in enumerate(splitter.split(work,y,groups)):
        folds[hold]=fold; mapping=fit_prior(work.loc[fit],density[fit]); fit_prior_frame=apply_prior(work.loc[fit],mapping); hold_prior_frame=apply_prior(work.loc[hold],mapping)
        gp=static_preprocessor(selected_static); xg=np.asarray(gp.fit_transform(fit_prior_frame[selected_static]),np.float32); hg=np.asarray(gp.transform(hold_prior_frame[selected_static]),np.float32); gnames=list(gp.get_feature_names_out())
        dp=s10.dynamic_preprocessor(); xd=np.asarray(dp.fit_transform(work.loc[fit,DYNAMIC]),np.float32); hd=np.asarray(dp.transform(work.loc[hold,DYNAMIC]),np.float32); dnames=list(dp.get_feature_names_out())
        for name,x,h,names in [("G",xg,hg,gnames),("D",xd,hd,dnames),("E",emb[fit],emb[hold],definitions["E"]["feature_names"])]:
            definition=definitions[name]; parameters=dict(definition["hyperparameters"]); parameters.update(backend); booster=xgb.train(parameters,xgb.DMatrix(x,label=y[fit],weight=sample[fit],feature_names=names),num_boost_round=int(definition["best_iteration"])+1,verbose_eval=False); output[name][hold]=booster.predict(xgb.DMatrix(h,feature_names=names))
    if not all(np.isfinite(value).all() for value in output.values()): raise RuntimeError("OOF incomplete")
    return work[["source_row_id","is_fire","component_id","component_weight","fine_cell","coarse_cell"]].assign(fold=folds,p_G=output["G"],p_D=output["D"],p_E=output["E"])


def meta_matrix(frame:pd.DataFrame,models:list[str]) -> np.ndarray:
    return np.column_stack([logit(np.clip(frame[f"p_{model}"].to_numpy(float),1e-6,1-1e-6)) for model in models])


def develop() -> None:
    if not DESIGN_FREEZE.exists(): raise SystemExit("STOP: design freeze required")
    if MODEL_FREEZE.exists() or FINAL_CONFIG.exists() or TEST_MARKER.exists(): raise SystemExit("STOP: Step 12 models already frozen/evaluated")
    freeze=json.loads(DESIGN_FREEZE.read_text()); manifest=pd.read_csv(OUT/"split_manifest.csv"); dev=manifest[manifest.split.isin(["train","validation"])]; data=load_data(dev,True); train=data[data.split=="train"].sort_values("source_row_id").reset_index(drop=True); validation=data[data.split=="validation"].sort_values("source_row_id").reset_index(drop=True); yt=train.is_fire.to_numpy(np.int8); yv=validation.is_fire.to_numpy(np.int8); density=train.component_weight.to_numpy(float); backend_name,backend=s10.backend()
    prior=fit_prior(train,density); prior_table=prior["fine"].merge(prior["coarse"][["coarse_cell","weighted_rows","weighted_fires"]].rename(columns={"weighted_rows":"coarse_weighted_rows","weighted_fires":"coarse_weighted_fires"}),on="coarse_cell",how="left"); prior_table["global_train_rate"]=prior["global_rate"]; write_frame(OUT/"geographic_prior.csv",prior_table)
    train_prior=apply_prior(train,prior); valid_prior=apply_prior(validation,prior); joblib.dump(prior,MODELS/"geographic_prior.joblib")
    # TRAIN-only prior inclusion diagnostic with one fixed, predeclared parameter set.
    diagnostic=[]; fixed=s10.trial_grid()[8]; fixed_weight=density*np.where(yt==1,1.0,.25)
    for version,columns in [("without_prior",STATIC_BASE),("with_prior",STATIC_PRIOR)]:
        prep=static_preprocessor(columns); xt=np.asarray(prep.fit_transform(train_prior[columns]),np.float32); xv=np.asarray(prep.transform(valid_prior[columns]),np.float32); _,_,pv,it,_=s10.fit_one(xt,yt,xv,yv,list(prep.get_feature_names_out()),fixed,backend,fixed_weight); metric=probability_metrics(yv,pv); diagnostic.append({"version":version,"columns_json":json.dumps(columns),"validation_pr_auc":metric["pr_auc"],"validation_roc_auc":metric["roc_auc"],"best_iteration":it})
    prior_diag=pd.DataFrame(diagnostic); write_frame(OUT/"geographic_prior_comparison.csv",prior_diag); with_row=prior_diag[prior_diag.version=="with_prior"].iloc[0]; without_row=prior_diag[prior_diag.version=="without_prior"].iloc[0]; selected_static=STATIC_PRIOR if (with_row.validation_pr_auc>=without_row.validation_pr_auc+.002 or with_row.validation_roc_auc>=without_row.validation_roc_auc+.01) else STATIC_BASE
    # Small shared background-weight sensitivity using fixed settings.
    gp=static_preprocessor(selected_static); xgt=np.asarray(gp.fit_transform(train_prior[selected_static]),np.float32); xgv=np.asarray(gp.transform(valid_prior[selected_static]),np.float32); gnames=list(gp.get_feature_names_out())
    dp=s10.dynamic_preprocessor(); xdt=np.asarray(dp.fit_transform(train[DYNAMIC]),np.float32); xdv=np.asarray(dp.transform(validation[DYNAMIC]),np.float32); dnames=list(dp.get_feature_names_out()); xet=np.stack(train.embedding).astype(np.float32); xev=np.stack(validation.embedding).astype(np.float32); enames=[f"prithvi_{i:03d}" for i in range(192)]
    sensitivity=[]
    for factor in [.25,.5,1.0]:
        weight=density*np.where(yt==1,1.0,factor)
        for name,xt,xv,names in [("G",xgt,xgv,gnames),("D",xdt,xdv,dnames),("E",xet,xev,enames)]:
            _,_,pv,it,_=s10.fit_one(xt,yt,xv,yv,names,fixed,backend,weight); metric=probability_metrics(yv,pv); sensitivity.append({"background_weight":factor,"model":name,"validation_pr_auc":metric["pr_auc"],"validation_roc_auc":metric["roc_auc"],"best_iteration":it})
    sensitivity_frame=pd.DataFrame(sensitivity); write_frame(OUT/"background_weight_sensitivity.csv",sensitivity_frame); scores=sensitivity_frame.groupby("background_weight").validation_pr_auc.mean().sort_values(ascending=False); selected_weight=.25 if float(scores.iloc[0])-float(scores.loc[.25])<=.005 else float(scores.index[0]); sample=density*np.where(yt==1,1.0,selected_weight)
    definitions={}; trial_rows=[]; probabilities={}; preprocessors={"G":gp,"D":dp}; matrices={"G":(xgt,xgv,gnames),"D":(xdt,xdv,dnames),"E":(xet,xev,enames)}
    for name,(xt,xv,names) in matrices.items():
        definition,records,booster,pt,pv=tune_one(name,xt,yt,xv,yv,names,sample,backend); path=MODELS/f"model_{name}.json"; booster.save_model(path); definition.update({"model_path":str(path.relative_to(ROOT)),"model_sha256":file_sha256(path)}); definitions[name]=definition; trial_rows.extend(records); probabilities[name]={"train":pt,"validation":pv}
    joblib.dump(gp,MODELS/"static_preprocessor.joblib"); joblib.dump(dp,MODELS/"dynamic_preprocessor.joblib"); write_frame(OUT/"model_trials.csv",pd.DataFrame(trial_rows))
    oof=oof_predictions(train,definitions,selected_static,backend,selected_weight); write_frame(OUT/"oof_predictions.parquet",oof)
    validation_predictions=validation[["source_row_id","is_fire","component_id","fine_cell","coarse_cell","year"]].copy(); validation_predictions["p_G"]=probabilities["G"]["validation"]; validation_predictions["p_D"]=probabilities["D"]["validation"]; validation_predictions["p_E"]=probabilities["E"]["validation"]
    meta_defs={}; meta_trials=[]; meta_models={"GD":["G","D"],"GE":["G","E"],"GDE":["G","D","E"]}; train_meta_weight=oof.component_weight.to_numpy(float)*np.where(oof.is_fire.to_numpy()==1,1.0,selected_weight)
    for name,inputs in meta_models.items():
        xt=meta_matrix(oof,inputs); xv=meta_matrix(validation_predictions,inputs); best=None
        for regularization in [.001,.01,.1,1.,10.,100.]:
            model=LogisticRegression(C=regularization,max_iter=5000,random_state=SEED).fit(xt,oof.is_fire,sample_weight=train_meta_weight); pv=model.predict_proba(xv)[:,1]; metric=probability_metrics(yv,pv); meta_trials.append({"model":name,"C":regularization,"validation_pr_auc":metric["pr_auc"],"validation_roc_auc":metric["roc_auc"],"validation_brier":metric["brier_score"]}); rank=(metric["pr_auc"],-metric["log_loss"],-regularization)
            if best is None or rank>best[0]:best=(rank,model,pv,metric,regularization)
        _,model,pv,metric,regularization=best; path=MODELS/f"meta_{name}.joblib"; joblib.dump(model,path); standard=np.std(xt,axis=0)*model.coef_[0]; meta_defs[name]={"inputs":inputs,"C":regularization,"model_path":str(path.relative_to(ROOT)),"model_sha256":file_sha256(path),"coefficients":dict(zip(inputs,map(float,model.coef_[0]))),"intercept":float(model.intercept_[0]),"standardized_coefficients":dict(zip(inputs,map(float,standard))),"threshold":select_f1_threshold(yv,pv),"validation_metrics":metric}; validation_predictions[f"p_{name}"]=pv
    write_frame(OUT/"meta_model_trials.csv",pd.DataFrame(meta_trials)); write_frame(OUT/"validation_predictions.parquet",validation_predictions)
    # Ten deterministic dynamic-label permutations; G remains frozen and unchanged.
    permutation=[]
    for repeat in range(10):
        rng=np.random.default_rng(SEED+100+repeat); yp=rng.permutation(yt); perm_weight=density*np.where(yp==1,1.0,selected_weight)
        for name,xt,xv,names in [("D",xdt,xdv,dnames),("E",xet,xev,enames)]:
            definition=definitions[name]; parameters=dict(definition["hyperparameters"]); parameters.update(backend); booster=xgb.train(parameters,xgb.DMatrix(xt,label=yp,weight=perm_weight,feature_names=names),num_boost_round=int(definition["best_iteration"])+1,verbose_eval=False); pv=booster.predict(xgb.DMatrix(xv,feature_names=names)); metric=probability_metrics(yv,pv); permutation.append({"repeat":repeat,"model":name,"pr_auc":metric["pr_auc"],"roc_auc":metric["roc_auc"]})
    write_frame(OUT/"permutation_controls.csv",pd.DataFrame(permutation))
    thresholds={name:definitions[name]["threshold"] for name in ["G","D","E"]}; thresholds.update({name:meta_defs[name]["threshold"] for name in meta_defs}); risk=np.quantile(validation_predictions.p_GDE,[.2,.4,.6,.8]).tolist(); susceptibility=np.quantile(validation_predictions.p_G,[.2,.4,.6,.8]).tolist()
    config={"status":"frozen_before_test","test_opened":False,"random_seed":SEED,"backend":backend_name,"row_hashes":freeze["row_hashes"],"split_sha256":file_sha256(OUT/"split_manifest.csv"),"component_rule":{"distance_km":10,"days":14,"same_label":True},"background_weight":selected_weight,"background_sensitivity":[.25,.5,1.0],"static_features":selected_static,"dynamic_features":DYNAMIC,"weather_features_used":[],"prior":{"method":"hierarchical empirical Bayes","fine_cell":"1 degree","fine_strength":20,"coarse_cell":"3 degrees","coarse_strength":50,"global_rate":prior["global_rate"],"mapping_path":"artifacts/step12/models/geographic_prior.joblib","mapping_sha256":file_sha256(MODELS/"geographic_prior.joblib")},"preprocessors":{"G":{"path":"artifacts/step12/models/static_preprocessor.joblib","sha256":file_sha256(MODELS/"static_preprocessor.joblib")},"D":{"path":"artifacts/step12/models/dynamic_preprocessor.joblib","sha256":file_sha256(MODELS/"dynamic_preprocessor.joblib")}},"base_models":definitions,"meta_models":meta_defs,"thresholds":thresholds,"risk_band_cutoffs":risk,"susceptibility_stratum_cutoffs":susceptibility,"bootstrap":{"method":"paired spatiotemporal-component bootstrap","replicates":2000,"seed":SEED+500},"permutation_summary":pd.DataFrame(permutation).groupby("model").agg(mean_pr=("pr_auc","mean"),mean_roc=("roc_auc","mean"),sd_roc=("roc_auc","std")).to_dict("index"),"eo_contract_sha256":file_sha256(EO_CONTRACT),"feature_policy_sha256":file_sha256(FEATURE_POLICY),"embedding_sha256":file_sha256(EMBEDDINGS),"design_freeze_sha256":file_sha256(DESIGN_FREEZE),"python_version":platform.python_version(),"xgboost_version":xgb.__version__}
    temporary=FINAL_CONFIG.with_suffix(FINAL_CONFIG.suffix+".tmp"); temporary.write_text(yaml.safe_dump(config,sort_keys=False)); temporary.replace(FINAL_CONFIG); atomic_json(MODEL_FREEZE,{"status":"frozen_before_test","config_sha256":file_sha256(FINAL_CONFIG),"test_opened":False})
    print(json.dumps({"status":"frozen_before_test","train_rows":len(train),"validation_rows":len(validation),"selected_background_weight":selected_weight,"selected_static_features":selected_static,"validation":{name:(definitions[name]["validation_metrics"] if name in definitions else meta_defs[name]["validation_metrics"]) for name in ["G","D","E","GD","GE","GDE"]},"permutation":config["permutation_summary"]},sort_keys=True,default=str))


def predict_meta(config:dict[str,Any],name:str,frame:pd.DataFrame) -> np.ndarray:
    definition=config["meta_models"][name]; model=joblib.load(ROOT/definition["model_path"]); return model.predict_proba(meta_matrix(frame,definition["inputs"]))[:,1]


def bootstrap(predictions:pd.DataFrame,config:dict[str,Any]) -> pd.DataFrame:
    groups=sorted(predictions.component_id.astype(str).unique()); parts={g:predictions[predictions.component_id.astype(str)==g] for g in groups}; rng=np.random.default_rng(config["bootstrap"]["seed"]); models=["G","D","E","GD","GE","GDE"]; values={metric:{m:[] for m in models} for metric in ["pr_auc","roc_auc"]}; observed={m:probability_metrics(predictions.is_fire,predictions[f"p_{m}"]) for m in models}
    for _ in range(config["bootstrap"]["replicates"]):
        boot=pd.concat([parts[g] for g in rng.choice(groups,size=len(groups),replace=True)],ignore_index=True)
        if boot.is_fire.nunique()<2:continue
        for m in models:
            metric=probability_metrics(boot.is_fire,boot[f"p_{m}"])
            for key in values:values[key][m].append(metric[key])
    rows=[]
    for metric in values:
        for left,right in [("GD","G"),("GE","G"),("GDE","GD"),("GDE","GE"),("GDE","G")]:
            distribution=np.asarray(values[metric][left])-np.asarray(values[metric][right]); rows.append({"metric":metric,"comparison":f"{left}-{right}","observed":observed[left][metric]-observed[right][metric],"ci_lower":float(np.quantile(distribution,.025)),"ci_upper":float(np.quantile(distribution,.975)),"valid_replicates":len(distribution),"bootstrap_groups":len(groups)})
    return pd.DataFrame(rows)


def figures(predictions:pd.DataFrame,metrics:pd.DataFrame,paired:pd.DataFrame,risk:pd.DataFrame,strata:pd.DataFrame,config:dict[str,Any]) -> None:
    FIGURES.mkdir(parents=True,exist_ok=True); models=["G","D","E","GD","GE","GDE"]
    fig,axis=plt.subplots(figsize=(9,3)); axis.axis("off"); axis.text(.12,.65,"Static susceptibility\nG: geography + TRAIN prior",ha="center",va="center",bbox=dict(boxstyle="round",facecolor="#d9edf7")); axis.text(.50,.78,"Dynamic tabular hazard\nD",ha="center",va="center",bbox=dict(boxstyle="round",facecolor="#fcf8e3")); axis.text(.50,.35,"Dynamic EO hazard\nE: Prithvi T4",ha="center",va="center",bbox=dict(boxstyle="round",facecolor="#fcf8e3")); axis.text(.86,.57,"Final relative risk\nGDE logit combination",ha="center",va="center",bbox=dict(boxstyle="round",facecolor="#dff0d8")); axis.annotate("",(.73,.57),(.25,.65),arrowprops=dict(arrowstyle="->")); axis.annotate("",(.73,.62),(.59,.76),arrowprops=dict(arrowstyle="->")); axis.annotate("",(.73,.51),(.59,.37),arrowprops=dict(arrowstyle="->")); fig.tight_layout(); fig.savefig(FIGURES/"architecture.png",dpi=200); plt.close(fig)
    indexed=metrics.set_index("model"); fig,axes=plt.subplots(1,2,figsize=(10,4)); axes[0].bar(models,[indexed.loc[m,"pr_auc"] for m in models]); axes[0].set_title("TEST PR-AUC"); axes[1].bar(models,[indexed.loc[m,"roc_auc"] for m in models]); axes[1].set_title("TEST ROC-AUC"); fig.tight_layout(); fig.savefig(FIGURES/"test_metrics.png",dpi=200); plt.close(fig)
    selected=paired[(paired.metric=="pr_auc")&paired.comparison.isin(["GD-G","GE-G","GDE-GD"])]; fig,axis=plt.subplots(figsize=(7,4)); center=selected.observed.to_numpy(); axis.errorbar(selected.comparison,center,yerr=[center-selected.ci_lower.to_numpy(),selected.ci_upper.to_numpy()-center],fmt="o",capsize=5); axis.axhline(0,color="black",linestyle="--"); axis.set_title("Incremental PR-AUC (95% CI)"); fig.tight_layout(); fig.savefig(FIGURES/"incremental_value.png",dpi=200); plt.close(fig)
    fig,axis=plt.subplots(figsize=(7,4)); axis.bar(risk.risk_band,risk.observed_fire_fraction); axis.tick_params(axis="x",rotation=20); axis.set_title("GDE relative-risk bands"); fig.tight_layout(); fig.savefig(FIGURES/"risk_bands.png",dpi=200); plt.close(fig)
    robust=strata[(strata.model=="GDE")&strata.warning.eq("")]; fig,axis=plt.subplots(figsize=(7,4)); axis.bar(robust.stratum,robust.roc_auc); axis.tick_params(axis="x",rotation=20); axis.set_title("GDE by susceptibility stratum"); fig.tight_layout(); fig.savefig(FIGURES/"stratum_robustness.png",dpi=200); plt.close(fig)
    coefficients=config["meta_models"]["GDE"]["standardized_coefficients"]; fig,axis=plt.subplots(figsize=(6,4)); axis.bar(coefficients.keys(),[abs(v) for v in coefficients.values()]); axis.set_title("GDE standardized coefficient magnitudes"); fig.tight_layout(); fig.savefig(FIGURES/"static_dynamic_contribution.png",dpi=200); plt.close(fig)


def evaluate() -> None:
    if TEST_MARKER.exists():raise SystemExit("STOP: Step 12 TEST already opened")
    if not FINAL_CONFIG.exists() or not MODEL_FREEZE.exists():raise SystemExit("STOP: models not frozen")
    config=yaml.safe_load(FINAL_CONFIG.read_text()); marker=json.loads(MODEL_FREEZE.read_text())
    if marker!={"status":"frozen_before_test","config_sha256":file_sha256(FINAL_CONFIG),"test_opened":False}:raise SystemExit("STOP: config hash gate failed")
    manifest=pd.read_csv(OUT/"split_manifest.csv"); test_meta=manifest[manifest.split=="test"].copy()
    if row_hash(test_meta)!=config["row_hashes"]["test"]:raise RuntimeError("TEST identity changed")
    immutable_definitions=[config["prior"],*config["preprocessors"].values(),*config["base_models"].values(),*config["meta_models"].values()]
    for definition in immutable_definitions:
        path=ROOT/definition.get("mapping_path",definition.get("path",definition.get("model_path","")))
        expected=definition.get("mapping_sha256",definition.get("sha256",definition.get("model_sha256")))
        if not path.is_file() or file_sha256(path)!=expected:raise RuntimeError(f"Frozen artifact changed: {path}")
    atomic_json(TEST_MARKER,{"status":"test_opened_evaluation_in_progress","config_sha256":file_sha256(FINAL_CONFIG),"test_row_hash":row_hash(test_meta),"test_rows":len(test_meta)})
    test=load_data(test_meta,True); timing=s11.fresh_timing_audit(test); write_json(OUT/"eo_timing_audit.json",timing)
    if not timing["passed"]:raise SystemExit("STOP: timing audit failed")
    prior=joblib.load(ROOT/config["prior"]["mapping_path"]); test_prior=apply_prior(test,prior); y=test.is_fire.to_numpy(np.int8); probability={}
    gp=joblib.load(ROOT/config["preprocessors"]["G"]["path"]); dp=joblib.load(ROOT/config["preprocessors"]["D"]["path"]); matrices={"G":np.asarray(gp.transform(test_prior[config["static_features"]]),np.float32),"D":np.asarray(dp.transform(test[DYNAMIC]),np.float32),"E":np.stack(test.embedding).astype(np.float32)}
    for name in ["G","D","E"]:
        definition=config["base_models"][name]; path=ROOT/definition["model_path"]
        if file_sha256(path)!=definition["model_sha256"]:raise RuntimeError(f"Model {name} changed")
        booster=xgb.Booster(); booster.load_model(path); probability[name]=booster.predict(xgb.DMatrix(matrices[name],feature_names=definition["feature_names"]),iteration_range=(0,int(definition["best_iteration"])+1))
    predictions=test[["source_row_id","is_fire","split","target_date","year","fine_cell","coarse_cell","component_id","component_size"]].copy()
    for name in ["G","D","E"]:predictions[f"p_{name}"]=probability[name]
    for name in ["GD","GE","GDE"]:predictions[f"p_{name}"]=predict_meta(config,name,predictions)
    models=["G","D","E","GD","GE","GDE"]; metric_rows=[]
    for name in models:metric_rows.append({"model":name,"rows":len(y),"positives":int(y.sum()),"negatives":int((y==0).sum()),"prevalence":float(y.mean()),**probability_metrics(y,predictions[f"p_{name}"]),**threshold_metrics(y,predictions[f"p_{name}"],float(config["thresholds"][name]))})
    metrics=pd.DataFrame(metric_rows); write_frame(OUT/"test_predictions.parquet",predictions); write_frame(OUT/"test_metrics.csv",metrics); paired=bootstrap(predictions,config); write_frame(OUT/"incremental_differences.csv",paired); write_frame(OUT/"paired_bootstrap.csv",paired)
    risk_assignment=pd.cut(predictions.p_GDE,[-np.inf,*config["risk_band_cutoffs"],np.inf],labels=RISK_BANDS,include_lowest=True,ordered=True); risk_rows=[]
    for band in RISK_BANDS:
        part=predictions[risk_assignment==band]; lower,upper=s10.wilson_interval(int(part.is_fire.sum()),len(part)); risk_rows.append({"risk_band":band,"rows":len(part),"positives":int(part.is_fire.sum()),"observed_fire_fraction":float(part.is_fire.mean()) if len(part) else np.nan,"ci_lower":lower,"ci_upper":upper})
    risk=pd.DataFrame(risk_rows); monotonic=bool(np.all(np.diff(risk.observed_fire_fraction.to_numpy())>=0)); risk["monotonic"]=monotonic; write_frame(OUT/"risk_bands.csv",risk)
    susceptibility=pd.cut(predictions.p_G,[-np.inf,*config["susceptibility_stratum_cutoffs"],np.inf],labels=RISK_BANDS,include_lowest=True,ordered=True); strata_rows=[]
    for stratum in RISK_BANDS:
        part=predictions[susceptibility==stratum]; stable=len(part)>=200 and part.is_fire.sum()>=30 and (part.is_fire==0).sum()>=30
        for name in ["G","GD","GE","GDE"]:
            result=probability_metrics(part.is_fire,part[f"p_{name}"]) if part.is_fire.nunique()==2 else {"pr_auc":np.nan,"roc_auc":np.nan,"log_loss":np.nan,"brier_score":np.nan}; strata_rows.append({"stratum":stratum,"model":name,"rows":len(part),"positives":int(part.is_fire.sum()),"prevalence":float(part.is_fire.mean()) if len(part) else np.nan,"warning":"" if stable else "unstable_small_or_single_class",**result})
    strata=pd.DataFrame(strata_rows); write_frame(OUT/"stratum_metrics.csv",strata)
    temporal=[]
    for year,part in predictions.groupby("year",sort=True):
        for name in models:
            result=probability_metrics(part.is_fire,part[f"p_{name}"]) if part.is_fire.nunique()==2 else {"pr_auc":np.nan,"roc_auc":np.nan,"log_loss":np.nan,"brier_score":np.nan}; temporal.append({"year":year,"model":name,"rows":len(part),"positives":int(part.is_fire.sum()),**result})
    temporal_frame=pd.DataFrame(temporal); write_frame(OUT/"temporal_metrics.csv",temporal_frame); calibration=pd.concat([calibration_bins(y,predictions[f"p_{name}"],10).assign(model=name) for name in models],ignore_index=True); write_frame(OUT/"calibration.csv",calibration); figures(predictions,metrics,paired,risk,strata,config)
    index=paired.set_index(["comparison","metric"]); gd=index.loc[("GD-G","pr_auc")]; ge=index.loc[("GE-G","pr_auc")]; eo=index.loc[("GDE-GD","pr_auc")]
    gde_g=index.loc[("GDE-G","pr_auc")]; gde_ge=index.loc[("GDE-GE","pr_auc")]
    if gde_g.ci_lower>0 and eo.ci_lower>0 and gde_ge.ci_lower>0: verdict="MULTIMODAL DYNAMIC HAZARD ADDS VALUE"
    elif eo.ci_lower>0 or ge.ci_lower>0: verdict="PRITHVI EO ADDS VALUE"
    elif gd.ci_lower>0: verdict="TABULAR HAZARD ADDS VALUE"
    else: verdict="STATIC SUSCEPTIBILITY DOMINATES"
    stable_strata=strata[(strata.warning=="")&strata.model.isin(["G","GDE"])].pivot(index="stratum",columns="model",values="roc_auc").dropna(); stable_strata["gain"]=stable_strata.GDE-stable_strata.G; strongest=(stable_strata.gain.idxmax(),float(stable_strata.gain.max())) if len(stable_strata) else ("none",float("nan"))
    summary={"status":"complete","local_only":True,"new_eo_retrieval":False,"split_counts":manifest.split.value_counts().to_dict(),"components":int(manifest.component_id.nunique()),"test_prevalence":float(y.mean()),"metrics":metrics.set_index("model").to_dict("index"),"incremental":paired.to_dict("records"),"background_weight":config["background_weight"],"GDE_coefficients":config["meta_models"]["GDE"]["coefficients"],"GDE_standardized_coefficients":config["meta_models"]["GDE"]["standardized_coefficients"],"risk_rates":dict(zip(risk.risk_band,risk.observed_fire_fraction)),"risk_monotonic":monotonic,"strongest_stratum":{"stratum":strongest[0],"GDE_minus_G_roc_auc":strongest[1]},"temporal":temporal_frame.to_dict("records"),"verdict":verdict,"timing_audit":timing,"contains_credentials":False,"contains_signed_urls":False}; write_json(OUT/"result_summary.json",summary)
    report=f"""# Step 12 — Two-stage wildfire risk architecture

This entirely local experiment separated static susceptibility G from dynamic tabular D and Prithvi EO E. Previously opened TEST rows were excluded, the split was temporal with event-component embargoes, and all priors used TRAIN labels only with hierarchical beta shrinkage (fine strength 20; coarse strength 50).

TEST G PR/ROC {metrics.set_index('model').loc['G','pr_auc']:.6f}/{metrics.set_index('model').loc['G','roc_auc']:.6f}; D {metrics.set_index('model').loc['D','pr_auc']:.6f}/{metrics.set_index('model').loc['D','roc_auc']:.6f}; E {metrics.set_index('model').loc['E','pr_auc']:.6f}/{metrics.set_index('model').loc['E','roc_auc']:.6f}; GD {metrics.set_index('model').loc['GD','pr_auc']:.6f}/{metrics.set_index('model').loc['GD','roc_auc']:.6f}; GE {metrics.set_index('model').loc['GE','pr_auc']:.6f}/{metrics.set_index('model').loc['GE','roc_auc']:.6f}; GDE {metrics.set_index('model').loc['GDE','pr_auc']:.6f}/{metrics.set_index('model').loc['GDE','roc_auc']:.6f}.

All scores are relative susceptibility within the observed case/background construction, not absolute population probabilities. Verdict: **{verdict}**.
"""; (ROOT/"reports/step12_two_stage_wildfire_risk.md").write_text(report); atomic_json(TEST_MARKER,{"status":"test_evaluated_exactly_once","config_sha256":file_sha256(FINAL_CONFIG),"test_row_hash":row_hash(test),"test_rows":len(test),"summary_sha256":file_sha256(OUT/"result_summary.json")}); print(json.dumps(summary,sort_keys=True,default=str))


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--phase",choices=["design","develop","evaluate"],required=True); args=parser.parse_args(); {"design":design,"develop":develop,"evaluate":evaluate}[args.phase]()


if __name__=="__main__":main()
