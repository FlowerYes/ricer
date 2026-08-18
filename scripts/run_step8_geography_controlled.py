#!/usr/bin/env python3
"""Two-phase, artifact-only Step 8 geography-controlled risk experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from scipy.special import logit
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.grouped_cmr import atomic_json  # noqa: E402
from prithvi.step6_modeling import (  # noqa: E402
    file_sha256, load_embeddings, load_tabular, probability_metrics,
    select_f1_threshold, threshold_metrics,
)

OUT = ROOT / "artifacts/step8"
MODELS = OUT / "models"
FINAL = ROOT / "configs/step8_final_design.yaml"
FREEZE = OUT / "development_freeze.json"
TEST_MARKER = OUT / "exploratory_test_complete.json"
SEED = 20260818
STATIC = ["latitude", "longitude", "sea_distance"]
DYNAMIC = ["is_holiday", "day_of_week", "day_of_year", "is_weekend", "year", "month", "season"]
BACKGROUND_WEIGHTS = [1.0, .75, .5, .25]
RISK_BANDS = ["Very Low", "Low", "Moderate", "High", "Very High"]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet": frame.to_parquet(temporary, index=False, compression="zstd")
    else: frame.to_csv(temporary, index=False)
    temporary.replace(path)


def row_hash(frame: pd.DataFrame) -> str:
    payload = "\n".join(map(str, frame.source_row_id.sort_values().astype(int))).encode()
    return hashlib.sha256(payload).hexdigest()


def prepare_rows(frame: pd.DataFrame, source: Path, embeddings: Path) -> pd.DataFrame:
    tab = load_tabular(source, frame.source_row_id)
    emb = load_embeddings(embeddings, frame.source_row_id)
    frame = frame.drop(columns=[c for c in STATIC + DYNAMIC if c in frame.columns])
    result = frame.merge(tab, on="source_row_id", validate="one_to_one").merge(emb, on="source_row_id", validate="one_to_one")
    result["target_date"] = pd.to_datetime(result.target_date)
    return result


def fit_stratifiers(train: pd.DataFrame) -> dict[str, Any]:
    scaler = StandardScaler().fit(train[STATIC])
    kmeans = KMeans(n_clusters=16, random_state=SEED, n_init=20).fit(scaler.transform(train[STATIC]))
    sea_edges = np.unique(np.quantile(train.sea_distance.astype(float), [0, .25, .5, .75, 1]))
    return {"static_scaler": scaler, "static_kmeans": kmeans, "sea_edges": sea_edges.tolist()}


def assign_strata(frame: pd.DataFrame, method: str, objects: dict[str, Any]) -> pd.Series:
    lat = frame.latitude.to_numpy(dtype=float); lon = frame.longitude.to_numpy(dtype=float)
    if method == "grid_1deg":
        return pd.Series([f"g_{math.floor(a)}_{math.floor(o)}" for a, o in zip(lat, lon)], index=frame.index)
    if method == "static_kmeans_16":
        values = objects["static_kmeans"].predict(objects["static_scaler"].transform(frame[STATIC]))
        return pd.Series([f"k_{value:02d}" for value in values], index=frame.index)
    if method == "grid_1p5deg_sea_quartile":
        edges = np.asarray(objects["sea_edges"], dtype=float)
        bins = np.clip(np.digitize(frame.sea_distance.to_numpy(dtype=float), edges[1:-1]), 0, len(edges)-2)
        return pd.Series([f"gs_{math.floor(a/1.5)}_{math.floor(o/1.5)}_q{q}" for a,o,q in zip(lat,lon,bins)], index=frame.index)
    raise ValueError(method)


def greedy_match(frame: pd.DataFrame) -> pd.DataFrame:
    """One-to-one case/control matching, with no cross-stratum fallback."""
    records = []
    static_scaler = StandardScaler().fit(frame[STATIC])
    z = static_scaler.transform(frame[STATIC])
    work = frame.copy(); work["_z"] = list(z)
    pair_index = 0
    for (split, stratum), part in work.groupby(["split", "stratum"], sort=True):
        fires = part[part.is_fire == 1].sort_values("source_row_id")
        controls = part[part.is_fire == 0].sort_values("source_row_id")
        available = set(controls.source_row_id.astype(int))
        control_map = controls.set_index("source_row_id")
        for _, fire in fires.iterrows():
            if not available: break
            candidates = control_map.loc[sorted(available)]
            tiers = [
                (1, (candidates.year == fire["year"]) & (candidates.month == fire["month"])),
                (2, (candidates.year == fire["year"]) & (candidates.season == fire["season"])),
                (3, candidates.year == fire["year"]),
            ]
            chosen = None; tier = None
            for current_tier, mask in tiers:
                eligible = candidates.loc[mask]
                if len(eligible):
                    distances = np.array([np.linalg.norm(np.asarray(v)-np.asarray(fire["_z"])) for v in eligible._z])
                    minimum = distances.min()
                    chosen = int(eligible.iloc[np.flatnonzero(np.isclose(distances,minimum))[0]].name)
                    distance = float(minimum); tier = current_tier; break
            if chosen is None: continue
            background = control_map.loc[chosen]
            available.remove(chosen); pair_index += 1
            records.append({"pair_id": f"{split}_{pair_index:06d}", "split": split,
                            "fire_source_row_id": int(fire["source_row_id"]), "background_source_row_id": chosen,
                            "stratum": stratum, "year": int(fire["year"]), "fire_month": int(fire["month"]),
                            "background_month": int(background.month), "fire_season": str(fire["season"]),
                            "background_season": str(background.season), "matching_distance": distance,
                            "matching_tier": tier})
    return pd.DataFrame(records)


class UnionFind:
    def __init__(self, n: int) -> None: self.parent=np.arange(n); self.rank=np.zeros(n,dtype=np.int8)
    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]; x=int(self.parent[x])
        return x
    def union(self, a: int, b: int) -> None:
        a,b=self.find(a),self.find(b)
        if a==b:return
        if self.rank[a]<self.rank[b]:a,b=b,a
        self.parent[b]=a
        if self.rank[a]==self.rank[b]:self.rank[a]+=1


def haversine(lat: float, lon: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1,lon1=np.radians(lat),np.radians(lon); a2,o2=np.radians(lat2),np.radians(lon2)
    value=np.sin((a2-lat1)/2)**2+np.cos(lat1)*np.cos(a2)*np.sin((o2-lon1)/2)**2
    return 2*6371.0088*np.arcsin(np.sqrt(np.minimum(value,1)))


def density_weights(frame: pd.DataFrame) -> pd.DataFrame:
    outputs=[]
    for split, part in frame.groupby("split", sort=True):
        part=part.sort_values("target_date").reset_index(drop=True)
        dates=part.target_date.to_numpy(dtype="datetime64[D]").astype(np.int64)
        lat=part.latitude.to_numpy(float); lon=part.longitude.to_numpy(float); y=part.is_fire.to_numpy(np.int8)
        uf=UnionFind(len(part))
        for i in range(len(part)):
            stop=int(np.searchsorted(dates,dates[i]+14,side="right")); idx=np.arange(i+1,stop); idx=idx[y[idx]==y[i]]
            if len(idx):
                for j in idx[haversine(lat[i],lon[i],lat[idx],lon[idx])<=10]: uf.union(i,int(j))
        roots=np.array([uf.find(i) for i in range(len(part))]); counts=pd.Series(roots).value_counts().to_dict()
        raw=np.array([1/counts[r] for r in roots],dtype=float)
        for label in [0,1]:
            selected=y==label
            if selected.any(): raw[selected] /= raw[selected].mean()
        for i,row in part.iterrows():
            outputs.append({"source_row_id":int(row.source_row_id),"split":split,"component_id":f"{split}_{y[i]}_{roots[i]}",
                            "component_size":int(counts[roots[i]]),"density_weight":float(raw[i])})
    return pd.DataFrame(outputs)


def matched_rows(data: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    ids=set(pairs.fire_source_row_id.astype(int))|set(pairs.background_source_row_id.astype(int))
    result=data[data.source_row_id.isin(ids)].copy()
    if len(result)!=2*len(pairs) or result.source_row_id.nunique()!=len(result):
        raise RuntimeError("One-to-one matching invariant failed")
    return result.sort_values("source_row_id").reset_index(drop=True)


def dynamic_preprocessor() -> ColumnTransformer:
    categorical=["season","day_of_week","month"]
    numeric=["day_of_year","year"]
    binary=["is_holiday","is_weekend"]
    return ColumnTransformer([
        ("categorical",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
         ("onehot",OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32))]),categorical),
        ("binary",Pipeline([("imputer",SimpleImputer(strategy="most_frequent"))]),binary),
        ("numeric",Pipeline([("imputer",SimpleImputer(strategy="median"))]),numeric),
    ],remainder="drop",verbose_feature_names_out=True)


def simple_preprocessor(columns: list[str], categorical: bool=False) -> ColumnTransformer:
    if categorical:
        pipe=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                       ("onehot",OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32))])
    else: pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    return ColumnTransformer([("features",pipe,columns)],remainder="drop",verbose_feature_names_out=True)


def params(final6: dict[str,Any], model: str) -> dict[str,Any]:
    value=dict(final6["models"][model]["hyperparameters"])
    value["scale_pos_weight"]=1.0; value["seed"]=SEED
    return value


def fit_booster(xtrain: np.ndarray, ytrain: np.ndarray, xvalid: np.ndarray, yvalid: np.ndarray,
                names: list[str], parameters: dict[str,Any], weights: np.ndarray|None=None) -> tuple[xgb.Booster,np.ndarray,int]:
    dtrain=xgb.DMatrix(xtrain,label=ytrain,weight=weights,feature_names=names)
    dvalid=xgb.DMatrix(xvalid,label=yvalid,feature_names=names)
    booster=xgb.train(parameters,dtrain,num_boost_round=1500,evals=[(dvalid,"validation")],early_stopping_rounds=75,verbose_eval=False)
    iteration=int(booster.best_iteration)
    return booster,booster.predict(dvalid,iteration_range=(0,iteration+1)),iteration


def model_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str,Any]:
    return {**probability_metrics(y,p),**threshold_metrics(y,p,threshold)}


def feature_manifest() -> dict[str,Any]:
    entries={
        "latitude":{"class":"STATIC_BASELINE_GEOGRAPHY","policy":"ALLOWED_STATIC","justification":"Persistent geographic coordinate; used only for strata/matching and geography diagnostics."},
        "longitude":{"class":"STATIC_BASELINE_GEOGRAPHY","policy":"ALLOWED_STATIC","justification":"Persistent geographic coordinate; used only for strata/matching and geography diagnostics."},
        "sea_distance":{"class":"STATIC_BASELINE_GEOGRAPHY","policy":"ALLOWED_STATIC","justification":"Persistent geographic context; units unresolved, so used only for strata/matching/static diagnostic."},
        "is_holiday":{"class":"DYNAMIC_TEMPORAL","policy":"ALLOWED_DYNAMIC","justification":"Target-calendar attribute known before D."},
        "day_of_week":{"class":"DYNAMIC_TEMPORAL","policy":"ALLOWED_DYNAMIC","justification":"Target-calendar attribute known before D."},
        "day_of_year":{"class":"DYNAMIC_TEMPORAL","policy":"ALLOWED_DYNAMIC","justification":"Seasonal calendar position known before D."},
        "is_weekend":{"class":"DYNAMIC_TEMPORAL","policy":"ALLOWED_DYNAMIC","justification":"Target-calendar attribute known before D."},
        "year":{"class":"DYNAMIC_TEMPORAL","policy":"ALLOWED_DYNAMIC","justification":"Calendar trend field; interpreted cautiously under future-year shift."},
        "month":{"class":"DYNAMIC_TEMPORAL","policy":"ALLOWED_DYNAMIC","justification":"Seasonal calendar field known before D."},
        "season":{"class":"DYNAMIC_TEMPORAL","policy":"ALLOWED_DYNAMIC","justification":"Seasonal calendar field known before D."},
        "t4_embedding":{"class":"DYNAMIC_TEMPORAL_EO","policy":"eo_contract_v2","justification":"Frozen four-frame pre-event representation; no raw coordinates, labels, D, or post-D imagery used."},
    }
    return {"policy_version":1,"entries":entries,"weather_features_used":[],
            "weather_exclusion":"All 170 environmental/weather fields remain UNCERTAIN_TIMING and are not used.",
            "target_derived_features_used":[],"stratum_id_primary_predictor":False}


def candidate_development(data: pd.DataFrame, objects: dict[str,Any], final6: dict[str,Any]) -> tuple[str,pd.DataFrame,dict[str,pd.DataFrame]]:
    methods=["grid_1deg","static_kmeans_16","grid_1p5deg_sea_quartile"]
    rows=[]; pairs_by_method={}
    for method in methods:
        assigned=data.copy(); assigned["stratum"]=assign_strata(assigned,method,objects)
        pairs=greedy_match(assigned); pairs_by_method[method]=pairs
        matched=matched_rows(assigned,pairs)
        train=matched[matched.split=="train"]; valid=matched[matched.split=="validation"]
        prep=simple_preprocessor(["latitude","longitude"]); xt=np.asarray(prep.fit_transform(train),dtype=np.float32); xv=np.asarray(prep.transform(valid),dtype=np.float32)
        booster,pv,it=fit_booster(xt,train.is_fire.to_numpy(np.int8),xv,valid.is_fire.to_numpy(np.int8),list(prep.get_feature_names_out()),params(final6,"A"))
        rows.append({"method":method,"strata_train_validation":int(assigned.stratum.nunique()),"train_pairs":int((pairs.split=="train").sum()),
                     "validation_pairs":int((pairs.split=="validation").sum()),"validation_coordinate_pr_auc":float(average_precision_score(valid.is_fire,pv)),
                     "validation_coordinate_roc_auc":float(roc_auc_score(valid.is_fire,pv)),"coordinate_best_iteration":it})
    comparison=pd.DataFrame(rows)
    feasible=comparison[(comparison.train_pairs>=500)&(comparison.validation_pairs>=250)].copy()
    if feasible.empty: raise RuntimeError("No candidate stratification retained a usable development cohort")
    feasible["distance_from_chance"]=abs(feasible.validation_coordinate_roc_auc-.5)
    selected=feasible.sort_values(["distance_from_chance","validation_pairs","train_pairs"],ascending=[True,False,False]).iloc[0].method
    return str(selected),comparison,pairs_by_method


def develop() -> None:
    if FREEZE.exists() or TEST_MARKER.exists(): raise SystemExit("STOP: Step 8 already frozen/evaluated")
    OUT.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    config=yaml.safe_load((ROOT/"configs/step6_model_benchmark.yaml").read_text())
    final6=yaml.safe_load((ROOT/"configs/step6_final_models.yaml").read_text())
    development=pd.read_parquet(ROOT/config["outputs"]["development_cohort"])
    if set(development.split)!={"train","validation"}: raise RuntimeError("Development artifact contains non-development rows")
    data=prepare_rows(development,ROOT/config["source_parquet"],ROOT/config["bounded_embeddings"])
    train_all=data[data.split=="train"]
    objects=fit_stratifiers(train_all); joblib.dump(objects,MODELS/"stratifier_objects.joblib")
    selected,comparison,pairs_by_method=candidate_development(data,objects,final6)
    write_frame(OUT/"stratification_candidates.csv",comparison)
    data["stratum"]=assign_strata(data,selected,objects)
    pairs=pairs_by_method[selected]; write_frame(OUT/"development_matches.csv",pairs)
    matched=matched_rows(data,pairs)
    weights=density_weights(matched); matched=matched.merge(weights,on=["source_row_id","split"],validate="one_to_one")
    write_frame(OUT/"development_matched_rows.parquet",matched.drop(columns="embedding"))
    write_frame(OUT/"development_density_weights.csv",weights)
    write_json(OUT/"static_dynamic_feature_manifest.json",feature_manifest())

    train=matched[matched.split=="train"].sort_values("source_row_id").reset_index(drop=True)
    valid=matched[matched.split=="validation"].sort_values("source_row_id").reset_index(drop=True)
    yt=train.is_fire.to_numpy(np.int8); yv=valid.is_fire.to_numpy(np.int8)
    density=train.density_weight.to_numpy(float)

    # Geography diagnostics on the controlled development cohort.
    diagnostic_predictions={}; diagnostic_models={}; diagnostic_rows=[]
    for name,columns,categorical in [("G1_coordinates",["latitude","longitude"],False),("G2_static",STATIC,False),("G3_stratum",["stratum"],True)]:
        prep=simple_preprocessor(columns,categorical); xt=np.asarray(prep.fit_transform(train),dtype=np.float32); xv=np.asarray(prep.transform(valid),dtype=np.float32)
        booster,pv,it=fit_booster(xt,yt,xv,yv,list(prep.get_feature_names_out()),params(final6,"A"),density)
        threshold=select_f1_threshold(yv,pv); pt=booster.predict(xgb.DMatrix(xt,feature_names=list(prep.get_feature_names_out())),iteration_range=(0,it+1))
        for split,y,p in [("train",yt,pt),("validation",yv,pv)]: diagnostic_rows.append({"model":name,"split":split,**model_metrics(y,p,threshold)})
        booster.save_model(MODELS/f"{name}.json"); joblib.dump(prep,MODELS/f"{name}_preprocessor.joblib")
        diagnostic_predictions[name]=(pt,pv); diagnostic_models[name]={"iteration":it,"threshold":threshold,"features":list(prep.get_feature_names_out())}

    # Dynamic and EO representations under a shared uncertain-background policy.
    dprep=dynamic_preprocessor(); xta=np.asarray(dprep.fit_transform(train[DYNAMIC]),dtype=np.float32); xva=np.asarray(dprep.transform(valid[DYNAMIC]),dtype=np.float32)
    names_a=list(dprep.get_feature_names_out()); joblib.dump(dprep,MODELS/"dynamic_preprocessor.joblib")
    xtb=np.stack(train.embedding).astype(np.float32); xvb=np.stack(valid.embedding).astype(np.float32); names_b=[f"prithvi_{i:03d}" for i in range(192)]
    weighting_rows=[]; candidates={}
    for factor in BACKGROUND_WEIGHTS:
        sample_weight=density*np.where(yt==1,1.0,factor)
        model_results={}
        for name,xt,xv,names,base in [("R1_A",xta,xva,names_a,"A"),("R1_B",xtb,xvb,names_b,"B")]:
            booster,pv,it=fit_booster(xt,yt,xv,yv,names,params(final6,base),sample_weight)
            metrics=probability_metrics(yv,pv)
            weighting_rows.append({"background_weight":factor,"model":name,"validation_pr_auc":metrics["pr_auc"],"validation_roc_auc":metrics["roc_auc"],"best_iteration":it})
            model_results[name]=(booster,pv,it,names)
        candidates[factor]=model_results
    weighting=pd.DataFrame(weighting_rows)
    scores=weighting.groupby("background_weight").agg(mean_pr=("validation_pr_auc","mean"),mean_roc=("validation_roc_auc","mean")).reset_index()
    selected_weight=float(scores.sort_values(["mean_pr","mean_roc","background_weight"],ascending=[False,False,False]).iloc[0].background_weight)
    write_frame(OUT/"uncertain_background_weighting.csv",weighting.merge(scores,on="background_weight"))
    selected_models=candidates[selected_weight]

    base_predictions={}; base_configs={}
    for name in ["R1_A","R1_B"]:
        booster,pv,it,names=selected_models[name]; threshold=select_f1_threshold(yv,pv)
        path=MODELS/f"{name}.json"; booster.save_model(path)
        base_predictions[name]={"validation":pv}
        base_configs[name]={"model_path":str(path.relative_to(ROOT)),"model_sha256":file_sha256(path),"best_iteration":it,"feature_names":names,"threshold":threshold}

    # Component-aware OOF base predictions for leakage-clean logit stacking.
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    oof_a=np.full(len(train),np.nan); oof_b=np.full(len(train),np.nan); folds=np.full(len(train),-1)
    groups=train.component_id.astype(str).to_numpy(); selected_train_weight=density*np.where(yt==1,1.0,selected_weight)
    for fold,(fit,hold) in enumerate(splitter.split(train,yt,groups)):
        folds[hold]=fold
        prep=dynamic_preprocessor(); fa=np.asarray(prep.fit_transform(train.loc[fit,DYNAMIC]),dtype=np.float32); ha=np.asarray(prep.transform(train.loc[hold,DYNAMIC]),dtype=np.float32)
        for name,xfit,xhold,names,base,target in [
            ("R1_A",fa,ha,list(prep.get_feature_names_out()),"A",oof_a),
            ("R1_B",xtb[fit],xtb[hold],names_b,"B",oof_b)]:
            rounds=base_configs[name]["best_iteration"]+1
            booster=xgb.train(params(final6,base),xgb.DMatrix(xfit,label=yt[fit],weight=selected_train_weight[fit],feature_names=names),num_boost_round=rounds,verbose_eval=False)
            target[hold]=booster.predict(xgb.DMatrix(xhold,feature_names=names))
    if not np.isfinite(oof_a).all() or not np.isfinite(oof_b).all(): raise RuntimeError("OOF base predictions incomplete")
    write_frame(OUT/"train_oof_predictions.parquet",pd.DataFrame({"source_row_id":train.source_row_id,"is_fire":yt,"fold":folds,"p_dynamic":oof_a,"p_prithvi":oof_b,"component_id":groups}))
    xmeta=np.column_stack([logit(np.clip(oof_a,1e-6,1-1e-6)),logit(np.clip(oof_b,1e-6,1-1e-6))])
    xvmeta=np.column_stack([logit(np.clip(base_predictions["R1_A"]["validation"],1e-6,1-1e-6)),logit(np.clip(base_predictions["R1_B"]["validation"],1e-6,1-1e-6))])
    late_rows=[]; best=None
    for c in [.01,.1,1.,10.,100.]:
        meta=LogisticRegression(C=c,max_iter=5000,random_state=SEED).fit(xmeta,yt,sample_weight=selected_train_weight)
        pv=meta.predict_proba(xvmeta)[:,1]; metrics=probability_metrics(yv,pv)
        row={"method":"logit_stacking","C":c,"alpha":np.nan,"validation_pr_auc":metrics["pr_auc"],"validation_roc_auc":metrics["roc_auc"]}
        late_rows.append(row)
        candidate=(metrics["pr_auc"],metrics["roc_auc"],-c,meta,pv,row)
        if best is None or candidate[:3]>best[:3]:best=candidate
    for alpha in np.arange(0,1.0001,.1):
        pv=alpha*base_predictions["R1_B"]["validation"]+(1-alpha)*base_predictions["R1_A"]["validation"]
        metrics=probability_metrics(yv,pv); row={"method":"weighted_blend","C":np.nan,"alpha":float(alpha),"validation_pr_auc":metrics["pr_auc"],"validation_roc_auc":metrics["roc_auc"]}
        late_rows.append(row)
    meta=best[3]; pv_late=best[4]; joblib.dump(meta,MODELS/"late_fusion.joblib")
    write_frame(OUT/"late_fusion_development.csv",pd.DataFrame(late_rows))

    # Freeze risk-score source and validation-only quintile thresholds.
    validation_scores={"R1_A":base_predictions["R1_A"]["validation"],"R1_B":base_predictions["R1_B"]["validation"],"R1_L":pv_late}
    validation_pr={name:float(average_precision_score(yv,p)) for name,p in validation_scores.items()}
    risk_model=max(validation_pr,key=validation_pr.get); risk_thresholds=np.quantile(validation_scores[risk_model],[.2,.4,.6,.8]).tolist()
    predictions=valid[["source_row_id","is_fire","split","stratum"]].copy()
    predictions["prob_R1_A"]=base_predictions["R1_A"]["validation"]; predictions["prob_R1_B"]=base_predictions["R1_B"]["validation"]; predictions["prob_R1_L"]=pv_late
    for name,(pt,pv) in diagnostic_predictions.items(): predictions[f"prob_{name}"]=pv
    write_frame(OUT/"development_validation_predictions.parquet",predictions)
    write_frame(OUT/"development_diagnostic_metrics.csv",pd.DataFrame(diagnostic_rows))

    final={"status":"frozen_before_exploratory_test","test_rows_read":False,"exploratory_only":True,
           "selected_stratification":selected,"stratifier_path":"artifacts/step8/models/stratifier_objects.joblib",
           "development_train_row_hash":row_hash(train),"development_validation_row_hash":row_hash(valid),
           "density_component_rule":{"distance_km":10,"days":14,"same_label":True,"weight":"inverse component size, normalized within split/class"},
           "effective_sample_size":{"train":float(train.density_weight.sum()**2/(train.density_weight.pow(2).sum())),
                                    "validation":float(valid.density_weight.sum()**2/(valid.density_weight.pow(2).sum()))},
           "selected_background_weight":selected_weight,"base_models":base_configs,
           "diagnostic_models":diagnostic_models,"late_fusion":{"method":"logit_stacking","C":float(best[5]["C"]),"model_path":"artifacts/step8/models/late_fusion.joblib","model_sha256":file_sha256(MODELS/"late_fusion.joblib"),"threshold":select_f1_threshold(yv,pv_late)},
           "risk_model":risk_model,"risk_band_thresholds":risk_thresholds,"validation_pr_auc":validation_pr,
           "eo_contract_sha256":file_sha256(ROOT/"configs/eo_contract_v2.yaml"),"feature_policy_sha256":file_sha256(ROOT/"configs/feature_policy.yaml")}
    temporary=FINAL.with_suffix(".yaml.tmp"); temporary.write_text(yaml.safe_dump(final,sort_keys=False)); temporary.replace(FINAL)
    atomic_json(FREEZE,{"status":"frozen_before_exploratory_test","final_sha256":file_sha256(FINAL),"test_rows_read":False})
    print(json.dumps({"status":"frozen","selected_stratification":selected,"train_pairs":int((pairs.split=="train").sum()),"validation_pairs":int((pairs.split=="validation").sum()),"selected_background_weight":selected_weight,"test_rows_read":False},sort_keys=True))


def strata_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for (split,stratum),part in data.groupby(["split","stratum"],sort=True):
        rows.append({"split":split,"stratum":stratum,"rows":len(part),"positives":int(part.is_fire.sum()),"prevalence":float(part.is_fire.mean()),
                     "latitude_min":float(part.latitude.min()),"latitude_max":float(part.latitude.max()),"longitude_min":float(part.longitude.min()),"longitude_max":float(part.longitude.max()),
                     "sea_distance_mean":float(part.sea_distance.mean()),"sea_distance_variance":float(part.sea_distance.var(ddof=0))})
    return pd.DataFrame(rows)


def evaluate() -> None:
    if TEST_MARKER.exists():raise SystemExit("STOP: Step 8 exploratory TEST already evaluated")
    final=yaml.safe_load(FINAL.read_text()); freeze=json.loads(FREEZE.read_text())
    if freeze!={"status":"frozen_before_exploratory_test","final_sha256":file_sha256(FINAL),"test_rows_read":False}:raise RuntimeError("Freeze gate failed")
    if file_sha256(ROOT/"configs/eo_contract_v2.yaml")!=final["eo_contract_sha256"]:raise RuntimeError("eo_contract_v2 changed")
    config=yaml.safe_load((ROOT/"configs/step6_model_benchmark.yaml").read_text()); final6=yaml.safe_load((ROOT/"configs/step6_final_models.yaml").read_text())
    cohort=pd.read_csv(ROOT/config["outputs"]["matched_cohort"]); test_meta=cohort[cohort.split=="test"].copy()
    test=prepare_rows(test_meta,ROOT/config["source_parquet"],ROOT/config["bounded_embeddings"])
    objects=joblib.load(ROOT/final["stratifier_path"]); test["stratum"]=assign_strata(test,final["selected_stratification"],objects)
    test_pairs=greedy_match(test); test_matched=matched_rows(test,test_pairs); test_weights=density_weights(test_matched); test_matched=test_matched.merge(test_weights,on=["source_row_id","split"],validate="one_to_one")

    dev_pairs=pd.read_csv(OUT/"development_matches.csv"); all_pairs=pd.concat([dev_pairs,test_pairs],ignore_index=True)
    write_frame(OUT/"matched_case_background.csv",all_pairs)
    dev_noemb=pd.read_parquet(OUT/"development_matched_rows.parquet")
    all_assign=pd.concat([dev_noemb,test_matched.drop(columns="embedding")],ignore_index=True)
    write_frame(OUT/"stratum_assignments.parquet",all_assign)
    write_frame(OUT/"geographic_strata.csv",strata_summary(all_assign))
    all_weights=pd.concat([pd.read_csv(OUT/"development_density_weights.csv"),test_weights],ignore_index=True)
    write_frame(OUT/"density_weights.csv",all_weights)

    train_full=prepare_rows(pd.read_parquet(ROOT/config["outputs"]["development_cohort"]),ROOT/config["source_parquet"],ROOT/config["bounded_embeddings"])
    train_full["stratum"]=assign_strata(train_full,final["selected_stratification"],objects)
    dev_ids=set(dev_noemb.source_row_id.astype(int)); dev=train_full[train_full.source_row_id.isin(dev_ids)].merge(pd.read_csv(OUT/"development_density_weights.csv"),on=["source_row_id","split"],validate="one_to_one")
    train=dev[dev.split=="train"].sort_values("source_row_id").reset_index(drop=True); valid=dev[dev.split=="validation"].sort_values("source_row_id").reset_index(drop=True); test_matched=test_matched.sort_values("source_row_id").reset_index(drop=True)
    splits={"train":train,"validation":valid,"test":test_matched}

    # Base and diagnostic probabilities.
    probabilities={split:{} for split in splits}
    oof=pd.read_parquet(OUT/"train_oof_predictions.parquet").sort_values("source_row_id")
    if oof.source_row_id.tolist()!=train.source_row_id.tolist():raise RuntimeError("OOF TRAIN identity mismatch")
    probabilities["train"]["R1_A"]=oof.p_dynamic.to_numpy(); probabilities["train"]["R1_B"]=oof.p_prithvi.to_numpy()
    dprep=joblib.load(MODELS/"dynamic_preprocessor.joblib")
    for name,base in [("R1_A","A"),("R1_B","B")]:
        cfg=final["base_models"][name]; booster=xgb.Booster(); booster.load_model(ROOT/cfg["model_path"])
        for split in ["validation","test"]:
            part=splits[split]
            matrix=np.asarray(dprep.transform(part[DYNAMIC]),dtype=np.float32) if name=="R1_A" else np.stack(part.embedding).astype(np.float32)
            probabilities[split][name]=booster.predict(xgb.DMatrix(matrix,feature_names=cfg["feature_names"]),iteration_range=(0,int(cfg["best_iteration"])+1))
    meta=joblib.load(ROOT/final["late_fusion"]["model_path"])
    for split in splits:
        x=np.column_stack([logit(np.clip(probabilities[split]["R1_A"],1e-6,1-1e-6)),logit(np.clip(probabilities[split]["R1_B"],1e-6,1-1e-6))])
        probabilities[split]["R1_L"]=meta.predict_proba(x)[:,1]

    diag_defs=[("G1_coordinates",["latitude","longitude"],False),("G2_static",STATIC,False),("G3_stratum",["stratum"],True)]
    for name,columns,categorical in diag_defs:
        prep=joblib.load(MODELS/f"{name}_preprocessor.joblib"); booster=xgb.Booster(); booster.load_model(MODELS/f"{name}.json")
        for split,part in splits.items():
            matrix=np.asarray(prep.transform(part),dtype=np.float32); cfg=final["diagnostic_models"][name]
            probabilities[split][name]=booster.predict(xgb.DMatrix(matrix,feature_names=cfg["features"]),iteration_range=(0,int(cfg["iteration"])+1))

    # Validation-frozen thresholds; calculate all requested metrics.
    thresholds={name:(final["base_models"][name]["threshold"] if name in {"R1_A","R1_B"} else final["late_fusion"]["threshold"] if name=="R1_L" else final["diagnostic_models"][name]["threshold"])
                for name in ["R1_A","R1_B","R1_L","G1_coordinates","G2_static","G3_stratum"]}
    metrics=[]
    for split,part in splits.items():
        y=part.is_fire.to_numpy(np.int8)
        for name,p in probabilities[split].items():metrics.append({"model":name,"split":split,"rows":len(part),"exploratory_test":split=="test",**model_metrics(y,p,thresholds[name])})
    metrics=pd.DataFrame(metrics); write_frame(OUT/"matched_model_metrics.csv",metrics)
    write_frame(OUT/"shortcut_baselines.csv",metrics[metrics.model.str.startswith("G")].copy())
    write_frame(OUT/"late_fusion_metrics.csv",metrics[metrics.model=="R1_L"].copy())

    # Predictions, calibration, bands, and within-stratum metrics.
    prediction_frames=[]
    for split,part in splits.items():
        pred=part[["source_row_id","is_fire","split","stratum"]].copy()
        for name,p in probabilities[split].items():pred[f"prob_{name}"]=p
        prediction_frames.append(pred)
    predictions=pd.concat(prediction_frames,ignore_index=True); write_frame(OUT/"predictions.parquet",predictions)
    risk_model=final["risk_model"]; test_pred=predictions[predictions.split=="test"].copy(); edges=[-np.inf,*final["risk_band_thresholds"],np.inf]
    test_pred["risk_band"]=pd.cut(test_pred[f"prob_{risk_model}"],bins=edges,labels=RISK_BANDS,include_lowest=True,ordered=True)
    risk=test_pred.groupby("risk_band",observed=False).agg(rows=("source_row_id","size"),observed_fire_fraction=("is_fire","mean"),mean_score=(f"prob_{risk_model}","mean")).reset_index()
    risk["monotonic_non_decreasing"]=bool(np.all(np.diff(risk.observed_fire_fraction.fillna(-np.inf))>=0)); risk["score_model"]=risk_model
    write_frame(OUT/"risk_band_analysis.csv",risk)
    calibration=[]
    for model in ["R1_A","R1_B","R1_L"]:
        q=pd.qcut(test_pred[f"prob_{model}"],10,duplicates="drop")
        for index,(_,part) in enumerate(test_pred.assign(_bin=q).groupby("_bin",observed=False)):
            calibration.append({"model":model,"bin":index+1,"rows":len(part),"mean_score":float(part[f"prob_{model}"].mean()),"observed_fire_fraction":float(part.is_fire.mean())})
    write_frame(OUT/"calibration.csv",pd.DataFrame(calibration))
    stratum_rows=[]
    for stratum,part in test_pred.groupby("stratum",sort=True):
        warning="" if len(part)>=100 and part.is_fire.sum()>=20 and (part.is_fire==0).sum()>=20 else "unstable_small_or_single_class"
        for model in ["G1_coordinates","R1_A","R1_B","R1_L"]:
            if part.is_fire.nunique()==2: result=probability_metrics(part.is_fire.to_numpy(np.int8),part[f"prob_{model}"].to_numpy())
            else: result={"pr_auc":np.nan,"roc_auc":np.nan,"log_loss":np.nan,"brier_score":np.nan}
            stratum_rows.append({"stratum":stratum,"model":model,"rows":len(part),"positives":int(part.is_fire.sum()),"prevalence":float(part.is_fire.mean()),"warning":warning,**result})
    write_frame(OUT/"stratum_metrics.csv",pd.DataFrame(stratum_rows))

    test_metrics=metrics[metrics.split=="test"].set_index("model")
    before=0.8953152308529231; after=float(test_metrics.loc["G1_coordinates","roc_auc"]); static=float(test_metrics.loc["G2_static","roc_auc"])
    best_dynamic=max(float(test_metrics.loc[m,"roc_auc"]) for m in ["R1_A","R1_B","R1_L"])
    if after<=.60 and best_dynamic>max(after,static)+.03: verdict="GEOGRAPHIC SHORTCUT REMOVED — DYNAMIC SIGNAL REMAINS"
    elif after<.75 and best_dynamic>after: verdict="GEOGRAPHIC SHORTCUT REDUCED — RESIDUAL BIAS REMAINS"
    elif after>=.75: verdict="GEOGRAPHIC SHORTCUT STILL DOMINATES"
    else: verdict="NO USEFUL DYNAMIC SIGNAL AFTER CONTROL"
    summary={"status":"complete","exploratory_only":True,"new_eo_retrieval":False,"population_rows_touched":0,
             "selected_stratification":final["selected_stratification"],"number_of_strata":int(all_assign.stratum.nunique()),
             "matched_pairs":len(all_pairs),"matched_rows":2*len(all_pairs),"split_pairs":{k:int(v) for k,v in all_pairs.split.value_counts().items()},
             "coordinate_roc_before":before,"coordinate_roc_after":after,"static_roc_after":static,
             "selected_background_weight":final["selected_background_weight"],"risk_model":risk_model,
             "risk_band_rates":{str(r.risk_band):float(r.observed_fire_fraction) for r in risk.itertuples()},
             "risk_band_monotonic":bool(risk.monotonic_non_decreasing.iloc[0]),"test_metrics":test_metrics.to_dict("index"),
             "effective_sample_size":{**final["effective_sample_size"],"test":float(test_matched.density_weight.sum()**2/test_matched.density_weight.pow(2).sum())},
             "verdict":verdict,"current_test_status":"exploratory / non-confirmatory"}
    write_json(OUT/"result_summary.json",summary)
    report=f"""# Step 8 — Geography-controlled wildfire risk experiment

This experiment is exploratory and uses only the existing 20k-derived cohort and frozen embeddings. No EO retrieval or population mining occurred. The existing TEST is non-confirmatory.

The selected label-blind stratification is `{final['selected_stratification']}` with {summary['number_of_strata']} observed strata. Deterministic one-to-one matching produced {summary['matched_pairs']:,} pairs ({summary['matched_rows']:,} rows). Density weighting used same-label 10 km/14-day components; effective sample sizes were {summary['effective_sample_size']['train']:.1f}, {summary['effective_sample_size']['validation']:.1f}, and {summary['effective_sample_size']['test']:.1f} for TRAIN/VALIDATION/TEST.

Coordinate-only exploratory TEST ROC-AUC fell from {before:.6f} before control to {after:.6f} after control; static-only ROC-AUC was {static:.6f}. Dynamic tabular TEST PR/ROC was {test_metrics.loc['R1_A','pr_auc']:.6f}/{test_metrics.loc['R1_A','roc_auc']:.6f}; Prithvi was {test_metrics.loc['R1_B','pr_auc']:.6f}/{test_metrics.loc['R1_B','roc_auc']:.6f}; late fusion was {test_metrics.loc['R1_L','pr_auc']:.6f}/{test_metrics.loc['R1_L','roc_auc']:.6f}. The validation-selected uncertain-background weight was {final['selected_background_weight']}.

Risk bands used validation-only score quintiles from `{risk_model}`. Observed exploratory TEST fire fractions were {', '.join(f'{name}: {rate:.3f}' for name,rate in summary['risk_band_rates'].items())}; monotonic={summary['risk_band_monotonic']}.

Model scores are relative susceptibility within an artificial matched sample, not true population wildfire probabilities. Background labels remain plausible but unverified. Verdict: **{verdict}**.
"""
    (ROOT/"reports").mkdir(exist_ok=True); (ROOT/"reports/step8_geography_controlled_risk.md").write_text(report)
    atomic_json(TEST_MARKER,{"status":"exploratory_test_complete","final_sha256":file_sha256(FINAL),"test_rows_original":len(test_meta),"test_rows_matched":len(test_matched),"confirmatory":False})
    print(json.dumps(summary,sort_keys=True))


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--phase",choices=["develop","evaluate"],required=True); args=parser.parse_args()
    develop() if args.phase=="develop" else evaluate()


if __name__=="__main__":main()
