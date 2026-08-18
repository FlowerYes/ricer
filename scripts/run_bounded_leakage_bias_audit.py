#!/usr/bin/env python3
"""Bounded leakage, bias, shortcut, and overfitting audit using existing artifacts only."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import BallTree
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prithvi.step6_modeling import (  # noqa: E402
    TABULAR_FEATURES, file_sha256, load_embeddings, load_tabular, probability_metrics,
)

EARTH_RADIUS_KM = 6371.0088
SEED = 20260817
OUT = ROOT / "artifacts/bounded_leakage_bias_audit"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False, compression="zstd")
    else:
        frame.to_csv(temporary, index=False)
    temporary.replace(path)


def cross_split_group_stats(frame: pd.DataFrame, keys: list[str]) -> dict[str, int]:
    grouped = frame.groupby(keys, dropna=False, sort=False)
    groups = rows = pairs = 0
    for _, part in grouped:
        counts = part.split.value_counts()
        if len(counts) < 2:
            continue
        groups += 1; rows += len(part)
        values = counts.to_numpy(dtype=np.int64)
        pairs += int((values.sum() ** 2 - np.square(values).sum()) // 2)
    return {"cross_split_groups": groups, "rows_in_cross_split_groups": rows, "cross_split_pairs": pairs}


def nearest_other_split_counts(frame: pd.DataFrame) -> dict[str, Any]:
    radians = np.radians(frame[["latitude", "longitude"]].to_numpy(dtype=float))
    nearest = np.full(len(frame), np.inf)
    splits = frame.split.astype(str).to_numpy()
    for split in sorted(set(splits)):
        other = np.flatnonzero(splits != split)
        current = np.flatnonzero(splits == split)
        tree = BallTree(radians[other], metric="haversine")
        distance, _ = tree.query(radians[current], k=1)
        nearest[current] = distance[:, 0] * EARTH_RADIUS_KM
    return {
        "rows_with_other_split_within_1km": int((nearest <= 1).sum()),
        "rows_with_other_split_within_5km": int((nearest <= 5).sum()),
        "rows_with_other_split_within_10km": int((nearest <= 10).sum()),
        "nearest_other_split_km_min": float(nearest.min()),
        "nearest_other_split_km_median": float(np.median(nearest)),
        "nearest_other_split_km_max": float(nearest.max()),
    }


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = int(self.parent[value])
        return value

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a == b: return
        if self.rank[a] < self.rank[b]: a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]: self.rank[a] += 1


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    a1, o1 = np.radians(lat1), np.radians(lon1)
    a2, o2 = np.radians(lat2), np.radians(lon2)
    da, do = a2 - a1, o2 - o1
    value = np.sin(da / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin(do / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.minimum(value, 1)))


def spatiotemporal_clusters(frame: pd.DataFrame, distance_km: float, days: int) -> dict[str, Any]:
    ordered = frame.sort_values("target_date").reset_index(drop=True)
    dates = pd.to_datetime(ordered.target_date).to_numpy(dtype="datetime64[D]").astype(np.int64)
    lat = ordered.latitude.to_numpy(dtype=float); lon = ordered.longitude.to_numpy(dtype=float)
    label = ordered.is_fire.to_numpy(dtype=np.int8); split = ordered.split.astype(str).to_numpy()
    uf = UnionFind(len(ordered)); cross_pairs = 0; edge_count = 0
    for i in range(len(ordered)):
        stop = int(np.searchsorted(dates, dates[i] + days, side="right"))
        if stop <= i + 1: continue
        candidates = np.arange(i + 1, stop)
        candidates = candidates[label[candidates] == label[i]]
        if not len(candidates): continue
        selected = candidates[haversine_km(lat[i], lon[i], lat[candidates], lon[candidates]) <= distance_km]
        edge_count += len(selected)
        cross_pairs += int(np.sum(split[selected] != split[i]))
        for j in selected: uf.union(i, int(j))
    components: dict[int, list[int]] = {}
    for i in range(len(ordered)): components.setdefault(uf.find(i), []).append(i)
    result: dict[str, Any] = {"distance_km": distance_km, "days": days,
                              "same_label_edges": int(edge_count), "cross_split_same_label_pairs": int(cross_pairs)}
    for value, name in [(0, "background"), (1, "fire")]:
        label_components = [members for members in components.values() if label[members[0]] == value]
        spanning = [members for members in components.values()
                    if label[members[0]] == value and len(set(split[members])) > 1]
        result[f"{name}_total_clusters"] = len(label_components)
        result[f"{name}_multirow_clusters"] = int(sum(len(members) > 1 for members in label_components))
        result[f"{name}_largest_cluster"] = int(max([len(m) for m in label_components] or [0]))
        result[f"{name}_cross_split_clusters"] = len(spanning)
        result[f"{name}_rows_in_cross_split_clusters"] = int(sum(len(m) for m in spanning))
        result[f"{name}_largest_cross_split_cluster"] = int(max([len(m) for m in spanning] or [0]))
    return result


def cramer_v(feature: pd.Series, label: pd.Series) -> float:
    table = pd.crosstab(feature.fillna("<NA>").astype(str), label)
    if min(table.shape) < 2: return 0.0
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    return float(math.sqrt((chi2 / n) / max(1, min(table.shape[0] - 1, table.shape[1] - 1))))


def trial_grid() -> list[dict[str, Any]]:
    values = [(3,.03,1,1.,1.,0.,1.),(3,.06,5,.8,.8,0.,1.),(3,.10,10,.8,.7,.1,5.),
              (5,.03,1,.8,1.,0.,5.),(5,.06,5,1.,.8,.1,1.),(5,.10,10,.8,.7,0.,5.),
              (7,.03,1,.8,.8,.1,5.),(7,.06,5,1.,.7,0.,1.),(7,.10,10,.8,1.,.1,5.),
              (4,.04,3,.9,.9,0.,2.),(6,.05,8,.9,.75,.05,3.),(8,.03,12,.8,.8,.1,8.)]
    return [{"n_estimators":1500,"max_depth":d,"learning_rate":lr,"min_child_weight":m,
             "subsample":s,"colsample_bytree":c,"reg_alpha":a,"reg_lambda":l}
            for d,lr,m,s,c,a,l in values]


def preprocessor_for(kind: str) -> tuple[ColumnTransformer, list[str]]:
    numeric: list[str] = []; categorical: list[str] = []
    if kind == "coordinates": numeric = ["latitude", "longitude"]
    elif kind == "calendar":
        numeric = ["day_of_year", "year", "is_holiday", "is_weekend"]
        categorical = ["day_of_week", "month", "season"]
    elif kind == "coordinates_calendar":
        numeric = ["latitude", "longitude", "day_of_year", "year", "is_holiday", "is_weekend"]
        categorical = ["day_of_week", "month", "season"]
    elif kind == "spatial_group": categorical = ["spatial_group"]
    else: raise ValueError(kind)
    transforms = []
    if numeric:
        transforms.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric))
    if categorical:
        transforms.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32))]), categorical))
    return ColumnTransformer(transforms, remainder="drop", verbose_feature_names_out=True), numeric + categorical


def shortcut_models(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = data[data.split == "train"].reset_index(drop=True)
    valid = data[data.split == "validation"].reset_index(drop=True)
    test = data[data.split == "test"].reset_index(drop=True)
    yt = train.is_fire.to_numpy(dtype=np.int8); yv = valid.is_fire.to_numpy(dtype=np.int8); ys = test.is_fire.to_numpy(dtype=np.int8)
    scale = float((yt == 0).sum() / (yt == 1).sum())
    trial_rows = []; result_rows = []
    models = {"A_coordinates_only":"coordinates", "B_calendar_only":"calendar",
              "C_coordinates_calendar":"coordinates_calendar", "D_spatial_group_only":"spatial_group"}
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    for model_name, kind in models.items():
        prep, columns = preprocessor_for(kind)
        xt = np.asarray(prep.fit_transform(train[columns]), dtype=np.float32)
        xv = np.asarray(prep.transform(valid[columns]), dtype=np.float32)
        xs = np.asarray(prep.transform(test[columns]), dtype=np.float32)
        names = list(prep.get_feature_names_out())
        dtrain=xgb.DMatrix(xt,label=yt,feature_names=names); dvalid=xgb.DMatrix(xv,label=yv,feature_names=names)
        best = None
        for index, trial in enumerate(trial_grid()):
            params={"objective":"binary:logistic","eval_metric":["logloss","aucpr"],"seed":SEED,
                    "scale_pos_weight":scale,"tree_method":"hist","device":"cuda",
                    **{k:v for k,v in trial.items() if k!="n_estimators"}}
            booster=xgb.train(params,dtrain,num_boost_round=trial["n_estimators"],evals=[(dvalid,"validation")],
                              early_stopping_rounds=75,verbose_eval=False)
            pv=booster.predict(dvalid,iteration_range=(0,int(booster.best_iteration)+1))
            row={"model":model_name,"trial":index,"validation_pr_auc":float(average_precision_score(yv,pv)),
                 "validation_roc_auc":float(roc_auc_score(yv,pv)),"best_iteration":int(booster.best_iteration),**trial}
            trial_rows.append(row)
            if best is None or (row["validation_pr_auc"],row["validation_roc_auc"],-index) > (best[0]["validation_pr_auc"],best[0]["validation_roc_auc"],-best[0]["trial"]):
                best=(row,booster,prep,xs,names)
        row,booster,prep,xs,names=best
        ps=booster.predict(xgb.DMatrix(xs,feature_names=names),iteration_range=(0,row["best_iteration"]+1))
        mt=probability_metrics(ys,ps)
        result_rows.append({"model":model_name,"validation_pr_auc":row["validation_pr_auc"],
                            "validation_roc_auc":row["validation_roc_auc"],"test_pr_auc":mt["pr_auc"],
                            "test_roc_auc":mt["roc_auc"],"selected_trial":row["trial"],
                            "best_iteration":row["best_iteration"],"test_prevalence":float(ys.mean())})
        booster.save_model(OUT / "models" / f"shortcut_{kind}.json")
        joblib.dump(prep, OUT / "models" / f"shortcut_{kind}_preprocessor.joblib")
    return pd.DataFrame(result_rows), pd.DataFrame(trial_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    step6cfg=yaml.safe_load((ROOT/"configs/step6_model_benchmark.yaml").read_text())
    final=yaml.safe_load((ROOT/"configs/step6_final_models.yaml").read_text())
    cohort=pd.read_csv(ROOT/step6cfg["outputs"]["matched_cohort"])
    cohort.target_date=pd.to_datetime(cohort.target_date)
    assert len(cohort)==19117 and cohort.source_row_id.nunique()==len(cohort)

    # Existing source data only; no EO access.
    ids=pd.DataFrame({"source_row_id":cohort.source_row_id.astype(np.int64)})
    con=duckdb.connect(); con.register("wanted",ids)
    source=con.execute("""SELECT CAST(p.file_row_number AS BIGINT) source_row_id,p.*
        FROM read_parquet(?,file_row_number=true) p JOIN wanted w ON w.source_row_id=p.file_row_number
        ORDER BY p.file_row_number""",[str(ROOT/step6cfg["source_parquet"])]).df(); con.close()
    source=source.merge(cohort[["source_row_id","split"]],on="source_row_id",validate="one_to_one")
    full_columns=[c for c in source.columns if c not in {"source_row_id","split"}]
    content_columns=[c for c in full_columns if c not in {"row_id","ml_split","source_file"}]
    source["full_hash"]=pd.util.hash_pandas_object(source[full_columns],index=False).astype(str)
    source["content_hash"]=pd.util.hash_pandas_object(source[content_columns],index=False).astype(str)

    bounded=pd.read_csv(ROOT/"artifacts/step6/v2_bounded_cohort.csv")
    sequence=bounded[bounded.source_row_id.isin(cohort.source_row_id)][["source_row_id","selected_product_ids"]]
    duplicate_frame=cohort.merge(sequence,on="source_row_id",validate="one_to_one")
    duplicate_summary={
        "exact_source_row_id_cross_split": 0,
        "exact_full_source_row": cross_split_group_stats(source,["full_hash"]),
        "exact_source_content_excluding_administrative_fields": cross_split_group_stats(source,["content_hash"]),
        "exact_coordinate_date": cross_split_group_stats(cohort,["latitude","longitude","target_date"]),
        "exact_coordinate_any_date": cross_split_group_stats(cohort,["latitude","longitude"]),
        "identical_t4_product_sequence": cross_split_group_stats(duplicate_frame,["selected_product_ids"]),
        "identical_embedding_sha256": cross_split_group_stats(cohort,["embedding_sha256"]),
        "event_id_field": "row_id",
        "repeated_row_id_across_splits": cross_split_group_stats(source,["row_id"]),
        "near_coordinate_rows": nearest_other_split_counts(cohort),
    }

    # Same exact coordinate within 14 days across splits.
    exact_near_pairs=0; exact_near_rows=set()
    for _,part in cohort.groupby(["latitude","longitude"]):
        part=part.sort_values("target_date")
        values=part.to_dict("records")
        for i in range(len(values)):
            for j in range(i+1,len(values)):
                delta=(values[j]["target_date"]-values[i]["target_date"]).days
                if delta>14: break
                if values[i]["split"]!=values[j]["split"]:
                    exact_near_pairs+=1; exact_near_rows.update([values[i]["source_row_id"],values[j]["source_row_id"]])
    duplicate_summary["same_exact_coordinate_within_14_days"]={"cross_split_pairs":exact_near_pairs,"unique_rows":len(exact_near_rows)}
    write_json(OUT/"duplicate_summary.json",duplicate_summary)

    cluster_results=[spatiotemporal_clusters(cohort,distance,days) for distance,days in [(1,3),(5,7),(10,14)]]
    write_frame(OUT/"spatiotemporal_clusters.csv",pd.DataFrame(cluster_results))

    # Temporal contract audit over all existing TEST embeddings.
    test_ids=set(cohort.loc[cohort.split=="test","source_row_id"].astype(int))
    provenance=pd.read_parquet(ROOT/"artifacts/step6/v2_bounded_provenance.parquet")
    prov=provenance[provenance.source_row_id.isin(test_ids)].copy()
    prov=prov.merge(cohort[["source_row_id","target_date","split"]],on="source_row_id",validate="many_to_one")
    prov.acquisition_date=pd.to_datetime(prov.acquisition_date); prov.target_date=pd.to_datetime(prov.target_date)
    bad_after=prov.acquisition_date>=prov.target_date
    bad_window=(prov.acquisition_date<prov.target_date-pd.Timedelta(days=90))|bad_after
    per=prov.sort_values(["source_row_id","acquisition_date"]).groupby("source_row_id")
    bad_count=int((per.size()!=4).sum()); bad_unique=0; bad_spacing=0; bad_order=0
    for _,part in per:
        dates=part.acquisition_date.to_numpy(dtype="datetime64[D]")
        bad_unique+=int(part.product_id.nunique()!=4 or part.acquisition_date.nunique()!=4)
        bad_spacing+=int(len(dates)!=4 or np.any(np.diff(dates).astype("timedelta64[D]").astype(int)<5))
        bad_order+=int(part.sort_values("frame_index").acquisition_date.tolist()!=sorted(part.acquisition_date.tolist()))
    temporal={"test_rows_expected":len(test_ids),"test_rows_with_provenance":int(prov.source_row_id.nunique()),
              "frames":len(prov),"rows_not_exactly_four":bad_count,"rows_with_product_or_date_duplication":bad_unique,
              "rows_with_spacing_violation":bad_spacing,"rows_with_frame_order_violation":bad_order,
              "frames_on_or_after_D":int(bad_after.sum()),"frames_outside_D_minus_90_to_D":int(bad_window.sum()),
              "days_before_target_min":int(prov.days_before_target.min()),
              "days_before_target_median":float(prov.days_before_target.median()),
              "days_before_target_max":int(prov.days_before_target.max()),"contract_pass":False}
    temporal["contract_pass"]=all(temporal[k]==0 for k in ["rows_not_exactly_four","rows_with_product_or_date_duplication",
        "rows_with_spacing_violation","rows_with_frame_order_violation","frames_on_or_after_D","frames_outside_D_minus_90_to_D"]) and temporal["test_rows_with_provenance"]==len(test_ids)
    write_json(OUT/"eo_temporal_audit.json",temporal)
    chip_sequences=(provenance[provenance.source_row_id.isin(set(cohort.source_row_id))]
                    .sort_values(["source_row_id","frame_index"]).groupby("source_row_id")
                    .chip_sha256.agg("|".join).rename("chip_sequence").reset_index())
    duplicate_summary["identical_t4_chip_checksum_sequence"] = cross_split_group_stats(
        cohort[["source_row_id","split"]].merge(chip_sequences,on="source_row_id",validate="one_to_one"), ["chip_sequence"])
    write_json(OUT/"duplicate_summary.json",duplicate_summary)

    # Merge approved metadata and frozen embeddings for bounded diagnostic models.
    tab=load_tabular(ROOT/step6cfg["source_parquet"],cohort.source_row_id)
    emb=load_embeddings(ROOT/step6cfg["bounded_embeddings"],cohort.source_row_id)
    data=cohort.drop(columns=[c for c in TABULAR_FEATURES if c in cohort.columns]).merge(tab,on="source_row_id",validate="one_to_one").merge(emb,on="source_row_id",validate="one_to_one")
    shortcut,shortcut_trials=shortcut_models(data)
    write_frame(OUT/"shortcut_baselines.csv",shortcut); write_frame(OUT/"shortcut_trials.csv",shortcut_trials)

    # Frozen A/B train/validation/test predictions and deterministic label-permutation controls.
    prep=joblib.load(ROOT/final["preprocessor_path"])
    splits={name:data[data.split==name].sort_values("source_row_id").reset_index(drop=True) for name in ["train","validation","test"]}
    frozen_rows=[]; frozen_predictions={}
    for name in ["A","B"]:
        booster=xgb.Booster(); booster.load_model(ROOT/final["models"][name]["model_path"])
        for split,part in splits.items():
            matrix=np.asarray(prep.transform(part[list(TABULAR_FEATURES)]),dtype=np.float32) if name=="A" else np.stack(part.embedding).astype(np.float32)
            probability=booster.predict(xgb.DMatrix(matrix,feature_names=final["models"][name]["feature_names"]),iteration_range=(0,int(final["models"][name]["best_iteration"])+1))
            frozen_predictions[(name,split)]=probability
            metrics=probability_metrics(part.is_fire.to_numpy(dtype=np.int8),probability)
            frozen_rows.append({"model":name,"split":split,"rows":len(part),**metrics})
    gaps=pd.DataFrame(frozen_rows)
    for model in ["A","B"]:
        train_metrics=gaps[(gaps.model==model)&(gaps.split=="train")].iloc[0]
        for idx in gaps.index[gaps.model==model]:
            gaps.loc[idx,"pr_auc_minus_train"]=gaps.loc[idx,"pr_auc"]-train_metrics.pr_auc
            gaps.loc[idx,"roc_auc_minus_train"]=gaps.loc[idx,"roc_auc"]-train_metrics.roc_auc
    write_frame(OUT/"frozen_generalization_gaps.csv",gaps)

    rng=np.random.default_rng(SEED); yperm=rng.permutation(splits["train"].is_fire.to_numpy(dtype=np.int8))
    permutation_rows=[]
    for name in ["A","B"]:
        train=splits["train"]
        matrix=np.asarray(prep.transform(train[list(TABULAR_FEATURES)]),dtype=np.float32) if name=="A" else np.stack(train.embedding).astype(np.float32)
        params=dict(final["models"][name]["hyperparameters"]); params["seed"]=SEED
        model=xgb.train(params,xgb.DMatrix(matrix,label=yperm,feature_names=final["models"][name]["feature_names"]),
                        num_boost_round=int(final["models"][name]["best_iteration"])+1,verbose_eval=False)
        model.save_model(OUT/"models"/f"permuted_{name}.json")
        for split in ["validation","test"]:
            part=splits[split]
            x=np.asarray(prep.transform(part[list(TABULAR_FEATURES)]),dtype=np.float32) if name=="A" else np.stack(part.embedding).astype(np.float32)
            p=model.predict(xgb.DMatrix(x,feature_names=final["models"][name]["feature_names"])); metrics=probability_metrics(part.is_fire.to_numpy(dtype=np.int8),p)
            permutation_rows.append({"model":name,"split":split,"rows":len(part),"label_shuffle_seed":SEED,**metrics})
    write_frame(OUT/"label_permutation_controls.csv",pd.DataFrame(permutation_rows))

    # Negative-control construction/bias and static-location diagnostics.
    bias_rows=[]
    for feature in ["year","month","season","spatial_group","sensor_composition"]:
        bias_rows.append({"feature":feature,"association":"cramers_v","value":cramer_v(data[feature],data.is_fire)})
    for feature in ["latitude","longitude","day_of_year"]:
        positive=data.loc[data.is_fire==1,feature].astype(float); negative=data.loc[data.is_fire==0,feature].astype(float)
        pooled=math.sqrt((positive.var(ddof=1)+negative.var(ddof=1))/2)
        bias_rows.append({"feature":feature,"association":"absolute_standardized_mean_difference",
                          "value":float(abs(positive.mean()-negative.mean())/pooled) if pooled else 0.0})
    positive_date=pd.to_datetime(data.loc[data.is_fire==1,"target_date"]).map(pd.Timestamp.toordinal).to_numpy()
    negative_date=pd.to_datetime(data.loc[data.is_fire==0,"target_date"]).map(pd.Timestamp.toordinal).to_numpy()
    bias_rows.append({"feature":"target_date","association":"two_sample_ks_statistic",
                      "value":float(ks_2samp(positive_date,negative_date).statistic)})
    write_frame(OUT/"negative_control_associations.csv",pd.DataFrame(bias_rows))
    distribution=[]
    for feature in ["year","month","season","spatial_group","sensor_composition"]:
        for value,part in data.groupby(feature,dropna=False):
            distribution.append({"feature":feature,"value":str(value),"rows":len(part),"positives":int(part.is_fire.sum()),"prevalence":float(part.is_fire.mean())})
    write_frame(OUT/"negative_control_distributions.csv",pd.DataFrame(distribution))

    location=data.groupby(["latitude","longitude"],dropna=False).agg(rows=("source_row_id","size"),positives=("is_fire","sum"),splits=("split","nunique")).reset_index()
    location["prevalence"]=location.positives/location.rows
    radians=np.radians(data[["latitude","longitude"]].to_numpy(dtype=float))
    near_distance,near_index=BallTree(radians,metric="haversine").query(radians,k=2)
    nearest_km=near_distance[:,1]*EARTH_RADIUS_KM
    nearest_label=data.is_fire.to_numpy(dtype=np.int8)[near_index[:,1]]
    own_label=data.is_fire.to_numpy(dtype=np.int8)
    location_summary={"unique_exact_locations":len(location),"repeated_location_groups":int((location.rows>1).sum()),
                      "rows_at_repeated_locations":int(location.loc[location.rows>1,"rows"].sum()),
                      "mixed_label_repeated_locations":int(((location.rows>1)&(location.positives>0)&(location.positives<location.rows)).sum()),
                      "pure_label_repeated_locations":int(((location.rows>1)&((location.positives==0)|(location.positives==location.rows))).sum()),
                      "cross_split_exact_locations":int((location.splits>1).sum()),
                      "nearest_neighbor_distance_km_median":float(np.median(nearest_km)),
                      "nearest_neighbor_label_agreement":float(np.mean(nearest_label==own_label)),
                      "nearest_neighbor_label_agreement_within_1km":float(np.mean((nearest_label==own_label)[nearest_km<=1])),
                      "rows_with_nearest_neighbor_within_1km":int((nearest_km<=1).sum()),
                      "t1_embedding_artifact_available":False}
    write_json(OUT/"static_location_summary.json",location_summary)
    by_group=[]
    for split,part in splits.items():
        part=part.copy(); part["prob_B"]=frozen_predictions[("B",split)]
        for group,g in part.groupby("spatial_group"):
            y=g.is_fire.to_numpy(dtype=np.int8); p=g.prob_B.to_numpy(dtype=float)
            metrics={"pr_auc":float("nan"),"roc_auc":float("nan")}
            if len(np.unique(y))==2: metrics={"pr_auc":float(average_precision_score(y,p)),"roc_auc":float(roc_auc_score(y,p))}
            by_group.append({"split":split,"spatial_group":group,"rows":len(g),"prevalence":float(y.mean()),
                             "mean_prob_B":float(p.mean()),"prob_B_latitude_correlation":float(pd.Series(p).corr(g.latitude.reset_index(drop=True))),
                             "prob_B_longitude_correlation":float(pd.Series(p).corr(g.longitude.reset_index(drop=True))),**metrics})
    write_frame(OUT/"model_b_by_spatial_group.csv",pd.DataFrame(by_group))

    # Metadata-only feasibility for a future untouched confirmatory holdout.
    population=pd.read_parquet(ROOT/"artifacts/step6/retrieval_population.parquet")
    all_exploratory_ids=set(bounded.source_row_id.astype(int))
    unmined=population[(population.year>=2020)&~population.source_row_id.isin(all_exploratory_ids)].copy()
    explored_tree=BallTree(np.radians(bounded[["latitude","longitude"]].to_numpy()),metric="haversine")
    nearest,_=explored_tree.query(np.radians(unmined[["latitude","longitude"]].to_numpy()),k=1)
    unmined["nearest_exploratory_km"]=nearest[:,0]*EARTH_RADIUS_KM
    unmined["geo_cell_025"]=(np.floor(unmined.latitude*4).astype(int).astype(str)+"_"+np.floor(unmined.longitude*4).astype(int).astype(str))
    future={"rows":len(unmined),"years":{str(k):int(v) for k,v in unmined.year.value_counts().sort_index().items()},
            "spatial_groups":int(unmined.spatial_group.nunique()),
            "rows_more_than_1km_from_exploratory":int((unmined.nearest_exploratory_km>1).sum()),
            "rows_more_than_5km_from_exploratory":int((unmined.nearest_exploratory_km>5).sum()),
            "rows_more_than_10km_from_exploratory":int((unmined.nearest_exploratory_km>10).sum()),
            "geo_cells_025_with_rows_more_than_10km":int(unmined.loc[unmined.nearest_exploratory_km>10,"geo_cell_025"].nunique()),
            "labels_read":False,
            "proposed_design":[
                "Exclude all 20,000 exploratory source_row_ids and freeze a new row-id hash before EO mining.",
                "Build 10 km / 14 day connected components from metadata and assign each component atomically.",
                "Build geographic supergroups by merging station groups and 0.25-degree cells connected by any 10 km / 14 day component; assign each supergroup atomically.",
                "TRAIN: early-2020 rows from metadata-selected geographic supergroups.",
                "VALIDATION: late-2020 rows from at least five disjoint supergroups, separated from TRAIN target dates by a 90-day embargo.",
                "CONFIRMATORY TEST: all eligible 2021-2022 rows from at least six disjoint held-out supergroups, never used for design or threshold selection.",
                "Balance row counts using metadata only; do not read labels until the split manifest and hashes are frozen.",
                "Mine EO only after the manifest is frozen, and keep confirmatory predictions sealed until every model and analysis rule is locked.",
                f"Because only {int((unmined.nearest_exploratory_km>10).sum())} unmined rows are more than 10 km from the exploratory sample, this is a within-source confirmation; genuine external geographic confirmation requires new stations/regions."
            ]}
    write_json(OUT/"future_confirmatory_holdout.json",future)

    station_dist=pd.DataFrame(distribution); station_dist=station_dist[station_dist.feature=="spatial_group"]
    strongest={"feature":"spatial_group/station","minimum_prevalence":float(station_dist.prevalence.min()),
               "maximum_prevalence":float(station_dist.prevalence.max()),
               "cramers_v":float(pd.DataFrame(bias_rows).query("feature == 'spatial_group'").value.iloc[0])}
    verdict="LIKELY LEAKED" if (duplicate_summary["exact_coordinate_date"]["cross_split_pairs"]>0 or not temporal["contract_pass"]) else "POSSIBLY BIASED"
    summary={"status":"complete","scope":"existing artifacts only","eo_retrieval":False,
             "population_mining":False,"current_test_status":"EXPLORATORY / NO LONGER PRISTINE FOR FINAL CONFIRMATORY CLAIMS",
             "duplicate_summary":duplicate_summary,"spatiotemporal_clusters":cluster_results,"temporal_audit":temporal,
             "shortcut_baselines":shortcut.to_dict("records"),"permutation_controls":pd.DataFrame(permutation_rows).to_dict("records"),
             "generalization_gaps":gaps.to_dict("records"),"strongest_negative_control_bias":strongest,
             "static_location_summary":location_summary,"credibility_verdict":verdict,"future_holdout":future}
    write_json(OUT/"audit_summary.json",summary)
    print(json.dumps({"status":"complete","verdict":verdict,"shortcut":shortcut.to_dict("records"),
                      "permutation":permutation_rows,"temporal_pass":temporal["contract_pass"]},sort_keys=True))


if __name__ == "__main__":
    main()
