import numpy as np
import pandas as pd
import pytest

from src.seasonal_models import (
    build_harmonic_design_matrix,
    expected_shortfall,
    out_of_sample_r2,
    power_curve,
    shrink_monthly_volatility,
    simulate_floor_option_payout,
    simulate_swap_payout,
)


def test_power_curve_respects_operating_regions():
    speeds = np.array([0.0, 2.9, 3.0, 10.0, 20.0, 30.0, 35.0])
    cf = power_curve(speeds)
    assert np.all((0.0 <= cf) & (cf <= 1.0))
    assert cf[0] == 0.0
    assert cf[1] == 0.0
    assert cf[3] == pytest.approx(1.0)
    assert cf[4] == pytest.approx(1.0)
    assert cf[5] == 0.0
    assert cf[6] == 0.0


def test_harmonic_design_matrix_shape():
    matrix = build_harmonic_design_matrix([0, 1], [1, 2], n_harmonics=3)
    assert matrix.shape == (2, 8)


def test_out_of_sample_r2_perfect_prediction():
    actual = np.array([1.0, 2.0, 3.0])
    assert out_of_sample_r2(actual, actual) == pytest.approx(1.0)


def test_swap_payout_is_linear():
    simulated_cf, payout = simulate_swap_payout(
        strike=0.4,
        resid_pool=[0.0],
        notional=50_000,
        n_sims=10,
    )
    assert np.allclose(simulated_cf, 0.4)
    assert np.allclose(payout, 0.0)


def test_floor_distribution_is_centered_on_expected_cf_not_strike():
    simulated_cf, payout = simulate_floor_option_payout(
        expected_cf=0.40,
        floor_strike=0.30,
        resid_pool=[0.0],
        notional=50_000,
        n_sims=10,
    )
    assert np.allclose(simulated_cf, 0.40)
    assert np.allclose(payout, 0.0)


def test_floor_payout_is_non_negative():
    _, payout = simulate_floor_option_payout(
        expected_cf=0.40,
        floor_strike=0.35,
        resid_pool=[-0.20, 0.00, 0.20],
        notional=50_000,
        n_sims=100,
    )
    assert np.all(payout >= 0.0)


def test_volatility_shrinkage_moves_variance_toward_pool():
    frame = pd.DataFrame(
        {
            "month": [1, 1, 2, 2],
            "resid": [-0.01, 0.01, -0.20, 0.20],
        }
    )
    result = shrink_monthly_volatility(frame, k_shrinkage=10)
    pooled_std = frame["resid"].std(ddof=1)
    assert result.loc[1, "sample_std"] < result.loc[1, "shrunk_std"] < pooled_std
    assert pooled_std < result.loc[2, "sample_std"]
    assert pooled_std < result.loc[2, "shrunk_std"] < result.loc[2, "sample_std"]


def test_expected_shortfall_uses_lower_tail():
    values = np.arange(1, 101)
    assert expected_shortfall(values, alpha=0.05) == pytest.approx(3.0)
