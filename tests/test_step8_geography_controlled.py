from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"artifacts/step8"


def test_development_freeze_and_contract_integrity() -> None:
    final_path=ROOT/"configs/step8_final_design.yaml"; final=yaml.safe_load(final_path.read_text())
    freeze=json.loads((OUT/"development_freeze.json").read_text())
    assert freeze=={"status":"frozen_before_exploratory_test","final_sha256":hashlib.sha256(final_path.read_bytes()).hexdigest(),"test_rows_read":False}
    assert final["test_rows_read"] is False and final["exploratory_only"] is True
    assert final["eo_contract_sha256"]==hashlib.sha256((ROOT/"configs/eo_contract_v2.yaml").read_bytes()).hexdigest()


def test_feature_manifest_has_explicit_static_dynamic_boundary() -> None:
    manifest=json.loads((OUT/"static_dynamic_feature_manifest.json").read_text())
    entries=manifest["entries"]
    assert {k for k,v in entries.items() if v["class"]=="STATIC_BASELINE_GEOGRAPHY"}=={"latitude","longitude","sea_distance"}
    assert {k for k,v in entries.items() if v["class"]=="DYNAMIC_TEMPORAL"}=={"is_holiday","day_of_week","day_of_year","is_weekend","year","month","season"}
    assert entries["t4_embedding"]["class"]=="DYNAMIC_TEMPORAL_EO"
    assert manifest["weather_features_used"]==[] and manifest["target_derived_features_used"]==[]


def test_matching_is_one_to_one_local_and_split_preserving() -> None:
    pairs=pd.read_csv(OUT/"matched_case_background.csv")
    assert len(pairs)==2_230
    assert pairs.split.value_counts().to_dict()=={"train":1_522,"validation":546,"test":162}
    assert pairs.fire_source_row_id.nunique()==len(pairs)
    assert pairs.background_source_row_id.nunique()==len(pairs)
    assert not set(pairs.fire_source_row_id)&set(pairs.background_source_row_id)
    assert pairs.matching_tier.isin([1,2,3]).all()
    assignments=pd.read_parquet(OUT/"stratum_assignments.parquet")
    lookup=assignments.set_index("source_row_id")
    for row in pairs.itertuples():
        assert lookup.loc[row.fire_source_row_id,"split"]==row.split==lookup.loc[row.background_source_row_id,"split"]
        assert lookup.loc[row.fire_source_row_id,"stratum"]==row.stratum==lookup.loc[row.background_source_row_id,"stratum"]


def test_density_oof_and_primary_feature_isolation() -> None:
    weights=pd.read_csv(OUT/"density_weights.csv")
    assert len(weights)==weights.source_row_id.nunique()==4_460
    assert (weights.density_weight>0).all() and (weights.component_size>=1).all()
    oof=pd.read_parquet(OUT/"train_oof_predictions.parquet")
    assert len(oof)==oof.source_row_id.nunique()==3_044
    assert np.isfinite(oof[["p_dynamic","p_prithvi"]].to_numpy()).all()
    assert (oof.groupby("component_id").fold.nunique()==1).all()
    final=yaml.safe_load((ROOT/"configs/step8_final_design.yaml").read_text())
    forbidden={"latitude","longitude","sea_distance","stratum","is_fire","source_row_id"}
    assert not forbidden&set(final["base_models"]["R1_A"]["feature_names"])
    assert not forbidden&set(final["base_models"]["R1_B"]["feature_names"])


def test_required_outputs_metrics_and_exploratory_status() -> None:
    required={"static_dynamic_feature_manifest.json","geographic_strata.csv","matched_case_background.csv","density_weights.csv",
              "shortcut_baselines.csv","matched_model_metrics.csv","uncertain_background_weighting.csv","late_fusion_metrics.csv",
              "risk_band_analysis.csv","stratum_metrics.csv"}
    assert required<={p.name for p in OUT.iterdir() if p.is_file()}
    metrics=pd.read_csv(OUT/"matched_model_metrics.csv")
    assert set(metrics.model)=={"G1_coordinates","G2_static","G3_stratum","R1_A","R1_B","R1_L"}
    assert set(metrics.split)=={"train","validation","test"}
    summary=json.loads((OUT/"result_summary.json").read_text())
    assert summary["exploratory_only"] is True and summary["new_eo_retrieval"] is False and summary["population_rows_touched"]==0
    assert summary["coordinate_roc_after"]<0.60
    assert summary["current_test_status"]=="exploratory / non-confirmatory"


def test_risk_bands_are_validation_frozen_and_not_fabricated_classes() -> None:
    final=yaml.safe_load((ROOT/"configs/step8_final_design.yaml").read_text())
    risk=pd.read_csv(OUT/"risk_band_analysis.csv")
    assert final["risk_model"] in {"R1_A","R1_B","R1_L"}
    assert len(final["risk_band_thresholds"])==4
    assert risk.risk_band.tolist()==["Very Low","Low","Moderate","High","Very High"]
    assert risk.rows.sum()==324
    assert risk.monotonic_non_decreasing.nunique()==1
    assert "ground-truth" not in (ROOT/"reports/step8_geography_controlled_risk.md").read_text().lower()
