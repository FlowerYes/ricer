import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_step20_uncertainty_weighted_eo.py"
SPEC = importlib.util.spec_from_file_location("step20", SCRIPT)
STEP20 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(STEP20)


def frame() -> pd.DataFrame:
    p_g = np.array([0.1, 0.5, 0.9])
    return pd.DataFrame({
        "p_G": p_g,
        "z_G": logit(p_g),
        "r_E": np.array([0.4, -0.2, 0.6]),
        "p_E": np.array([0.7, 0.3, 0.8]),
        "u_G": STEP20.uncertainty(p_g),
    })


def test_uncertainty_is_symmetric_bounded_and_maximal_at_half():
    value = STEP20.uncertainty([0.1, 0.5, 0.9])
    assert np.allclose(value[[0, 2]], value[[2, 0]])
    assert value[1] == 1.0
    assert np.all((value > 0) & (value <= 1))


def test_grid_is_exactly_the_predeclared_34_candidates():
    grid = STEP20.candidate_grid()
    assert len(grid) == 34
    assert sum(row["family"] == "U1" for row in grid) == 15
    assert sum(row["family"] == "U2" for row in grid) == 4
    assert sum(row["family"] == "U3" for row in grid) == 15


def test_u1_formula_and_effective_multiplier_are_exact():
    data = frame()
    probability, multiplier = STEP20.candidate_probability(data, "U1", 0.75, 2.0)
    expected_multiplier = 0.75 * data.u_G.to_numpy() ** 2.0
    assert np.allclose(multiplier, expected_multiplier)
    assert np.allclose(probability, expit(data.z_G + expected_multiplier * data.r_E))


def test_u2_is_a_valid_convex_probability_mixture():
    data = frame()
    probability, weight = STEP20.candidate_probability(data, "U2", 1.0)
    assert np.all((weight >= 0) & (weight <= 1))
    assert np.all((probability > 0) & (probability < 1))
    assert np.allclose(probability, (1 - weight) * data.p_G + weight * data.p_E)


def test_u3_requires_both_geographic_uncertainty_and_eo_confidence():
    data = frame()
    probability, multiplier = STEP20.candidate_probability(data, "U3", 1.5, 0.5)
    expected = 1.5 * np.sqrt(data.u_G.to_numpy()) * 2 * np.abs(data.p_E.to_numpy() - 0.5)
    assert np.allclose(multiplier, expected)
    assert np.allclose(probability, expit(data.z_G + expected * data.r_E))

