from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_step6_test_once import grouped_bootstrap  # noqa: E402
from prithvi.step6_modeling import TABULAR_FEATURES, build_preprocessor  # noqa: E402
from tune_step6_models import model_matrix  # noqa: E402


def test_step6_approved_tabular_features_are_exact() -> None:
    tree = ast.parse((ROOT / "src/prithvi/step6_modeling.py").read_text(encoding="utf-8"))
    assignment = next(
        node for node in tree.body
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "TABULAR_FEATURES"
                                                for target in node.targets)
    )
    actual = set(ast.literal_eval(assignment.value))
    policy = yaml.safe_load((ROOT / "configs/feature_policy.yaml").read_text(encoding="utf-8"))
    expected = {
        name for name, metadata in policy["per_feature"].items()
        if metadata["policy"] in {"ALLOWED_DYNAMIC", "ALLOWED_STATIC"}
    }
    assert actual == expected
    assert "is_fire" not in actual


def test_binary_features_use_train_only_most_frequent_imputation() -> None:
    source = (ROOT / "src/prithvi/step6_modeling.py").read_text(encoding="utf-8")
    assert 'BINARY_FEATURES = ("is_holiday", "is_weekend")' in source
    assert '("binary", binary, list(BINARY_FEATURES))' in source
    assert 'binary = Pipeline([' in source
    assert '("imputer", SimpleImputer(strategy="most_frequent"))' in source


def test_model_selection_explicitly_excludes_test() -> None:
    source = (ROOT / "scripts/tune_step6_models.py").read_text(encoding="utf-8")
    assert 'config["outputs"]["development_cohort"]' in source
    assert 'config["outputs"]["matched_cohort"]' not in source
    assert '(development.split == "test").any()' in source
    assert 'created_from_test_performance": False' in source


def test_one_time_test_gate_requires_frozen_hash_and_marker_absence() -> None:
    source = (ROOT / "scripts/evaluate_step6_test_once.py").read_text(encoding="utf-8")
    assert "if marker_path.exists()" in source
    assert 'file_sha256(final_path)' in source
    assert 'test_cohort_hash' in source
    assert 'frozen_before_test_evaluation' in source
    tuning = (ROOT / "scripts/tune_step6_models.py").read_text(encoding="utf-8")
    cohort = (ROOT / "scripts/freeze_step6_matched_cohort.py").read_text(encoding="utf-8")
    assert 'final_models_freeze.json' in tuning
    assert 'final_models_freeze.json' in cohort


def test_same_hyperparameter_budget_is_structurally_shared() -> None:
    source = (ROOT / "scripts/tune_step6_models.py").read_text(encoding="utf-8")
    assert 'for model in ["A", "B", "C"]' in source
    assert 'for trial_index, search in enumerate(trials())' in source
    assert source.count("def trials()") == 1


def test_step6_contract_is_unchanged_v1() -> None:
    config = yaml.safe_load((ROOT / "configs/step6_matched_benchmark.yaml").read_text(encoding="utf-8"))
    assert config["eo_contract"] == "configs/eo_contract_v1.yaml"
    assert config["modeling_gate"]["require_identical_abc_rows"] is True
    assert config["modeling_gate"]["forbid_test_evaluation_before_final_models_hash"] is True


def test_train_fitted_preprocessor_handles_unknown_validation_category() -> None:
    train = pd.DataFrame({
        "latitude": [30.0, 31.0], "longitude": [-7.0, -6.0], "sea_distance": [1.0, np.nan],
        "is_holiday": [0.0, 1.0], "day_of_week": ["Monday", "Tuesday"],
        "day_of_year": [1, 2], "is_weekend": [0.0, np.nan], "year": [2019, 2020],
        "month": [1, 2], "season": ["winter", "spring"],
    })
    validation = train.iloc[[0]].copy()
    validation.loc[:, "season"] = "unseen-season"
    processor = build_preprocessor()
    fitted = np.asarray(processor.fit_transform(train[list(TABULAR_FEATURES)]), dtype=np.float32)
    transformed = np.asarray(processor.transform(validation[list(TABULAR_FEATURES)]), dtype=np.float32)
    assert fitted.shape[0] == 2 and transformed.shape == (1, fitted.shape[1])
    assert np.isfinite(fitted).all() and np.isfinite(transformed).all()


def test_model_matrices_preserve_exact_row_identity_and_expected_dimensions() -> None:
    tabular = np.arange(15, dtype=np.float32).reshape(3, 5)
    embedding = np.arange(3 * 192, dtype=np.float32).reshape(3, 192)
    assert model_matrix("A", tabular, embedding)[0].shape == (3, 5)
    assert model_matrix("B", tabular, embedding)[0].shape == (3, 192)
    assert model_matrix("C", tabular, embedding)[0].shape == (3, 197)


def test_spatial_group_bootstrap_is_paired_and_deterministic() -> None:
    frame = pd.DataFrame({
        "spatial_group": np.repeat(["g1", "g2", "g3"], 4),
        "is_fire": np.tile([0, 0, 1, 1], 3),
        "prob_model_a": np.tile([.1, .4, .6, .8], 3),
        "prob_model_b": np.tile([.05, .2, .75, .9], 3),
        "prob_model_c": np.tile([.02, .1, .85, .95], 3),
    })
    first, distribution = grouped_bootstrap(frame, ["A", "B", "C"], 50, 7)
    second, _ = grouped_bootstrap(frame, ["A", "B", "C"], 50, 7)
    pd.testing.assert_frame_equal(first, second)
    assert set(first[first.estimate_type == "paired_difference"].comparison) == {"B-A", "C-A", "C-B"}
    assert distribution.groupby("replicate").model.nunique().eq(3).all()
