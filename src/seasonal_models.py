"""Reusable models for the ERCOT wind-derivatives research project.

The functions in this module are intentionally small and transparent so that the
notebooks focus on product design, diagnostics, and interpretation rather than
redefining modeling logic.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm


def build_harmonic_design_matrix(
    t: Iterable[float],
    doy: Iterable[float],
    n_harmonics: int,
) -> np.ndarray:
    """Build an intercept, trend, and Fourier seasonal design matrix."""
    if n_harmonics < 1:
        raise ValueError("n_harmonics must be at least 1")

    t_array = np.asarray(t, dtype=float)
    doy_array = np.asarray(doy, dtype=float)
    if t_array.shape != doy_array.shape:
        raise ValueError("t and doy must have the same shape")

    columns = [np.ones(len(t_array)), t_array]
    for harmonic in range(1, n_harmonics + 1):
        angle = 2 * np.pi * harmonic * doy_array / 365.25
        columns.extend([np.sin(angle), np.cos(angle)])
    return np.column_stack(columns)


def fit_harmonic(
    train_df: pd.DataFrame,
    n_harmonics: int,
    y_col: str = "synthetic_cf",
) -> np.ndarray:
    """Fit harmonic regression and return the coefficient vector."""
    design = build_harmonic_design_matrix(
        train_df["t"], train_df["doy"], n_harmonics
    )
    beta, *_ = np.linalg.lstsq(design, train_df[y_col].to_numpy(), rcond=None)
    return beta


def predict_harmonic(
    beta: np.ndarray,
    df: pd.DataFrame,
    n_harmonics: int,
) -> np.ndarray:
    """Generate harmonic-regression predictions for new observations."""
    design = build_harmonic_design_matrix(df["t"], df["doy"], n_harmonics)
    return design @ beta


def fit_spline(
    train_df: pd.DataFrame,
    df_knots: int = 8,
    y_col: str = "synthetic_cf",
):
    """Fit a cyclic cubic spline seasonal regression plus a linear trend."""
    formula = f"{y_col} ~ cc(doy, df={df_knots}) + t"
    y, design = patsy.dmatrices(formula, data=train_df, return_type="dataframe")
    model = sm.OLS(y, design).fit()
    return model, design.design_info


def predict_spline(model, design_info, new_df: pd.DataFrame) -> np.ndarray:
    """Generate predictions using a fitted cyclic spline model."""
    design = patsy.build_design_matrices([design_info], new_df)[0]
    return np.asarray(model.predict(design))


def out_of_sample_r2(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    """Calculate out-of-sample R² against the held-out sample mean."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    total_sum_squares = np.sum((actual - actual.mean()) ** 2)
    if np.isclose(total_sum_squares, 0.0):
        raise ValueError("R² is undefined when y_true has zero variance")

    residual_sum_squares = np.sum((actual - predicted) ** 2)
    return float(1 - residual_sum_squares / total_sum_squares)


def leave_one_year_out_cv(
    model_data: pd.DataFrame,
    y_col: str = "synthetic_cf",
) -> pd.DataFrame:
    """Compare seasonal models using leave-one-year-out cross-validation."""
    required = {"year", "doy", "t", y_col}
    missing = required.difference(model_data.columns)
    if missing:
        raise ValueError(f"model_data is missing required columns: {sorted(missing)}")

    results: list[dict[str, float]] = []
    for held_out_year in sorted(model_data["year"].unique()):
        train = model_data[model_data["year"] != held_out_year]
        test = model_data[model_data["year"] == held_out_year]
        if train.empty or test.empty:
            continue

        y_test = test[y_col].to_numpy()
        beta_3 = fit_harmonic(train, 3, y_col=y_col)
        beta_6 = fit_harmonic(train, 6, y_col=y_col)
        spline_model, design_info = fit_spline(train, df_knots=8, y_col=y_col)

        results.append(
            {
                "held_out_year": int(held_out_year),
                "harmonic_K3": out_of_sample_r2(
                    y_test, predict_harmonic(beta_3, test, 3)
                ),
                "harmonic_K6": out_of_sample_r2(
                    y_test, predict_harmonic(beta_6, test, 6)
                ),
                "cyclic_spline": out_of_sample_r2(
                    y_test, predict_spline(spline_model, design_info, test)
                ),
            }
        )
    return pd.DataFrame(results)


def power_curve(
    wind_speed: Iterable[float],
    v_cutin: float = 3.0,
    v_rated: float = 10.0,
    v_cutout: float = 30.0,
) -> np.ndarray:
    """Convert wind speed in m/s to a simplified normalized turbine output."""
    if not (0 <= v_cutin < v_rated < v_cutout):
        raise ValueError("Require 0 <= v_cutin < v_rated < v_cutout")

    speed = np.asarray(wind_speed, dtype=float)
    below_rated = (speed**3 - v_cutin**3) / (v_rated**3 - v_cutin**3)
    capacity_factor = np.select(
        [speed < v_cutin, speed < v_rated, speed < v_cutout],
        [0.0, below_rated, 1.0],
        default=0.0,
    )
    return np.clip(capacity_factor, 0.0, 1.0)


def shrink_monthly_volatility(
    monthly_df: pd.DataFrame,
    month_col: str = "month",
    residual_col: str = "resid",
    k_shrinkage: float = 10.0,
) -> pd.DataFrame:
    """Shrink noisy month-level residual variances toward the pooled variance.

    Variances, rather than standard deviations, are blended. The credibility
    weight is n / (n + k), where a larger ``k_shrinkage`` applies more pooling.
    """
    if k_shrinkage < 0:
        raise ValueError("k_shrinkage must be non-negative")
    if monthly_df.empty:
        raise ValueError("monthly_df cannot be empty")

    pooled_variance = monthly_df[residual_col].var(ddof=1)
    if not np.isfinite(pooled_variance):
        raise ValueError("At least two residual observations are required")

    rows: list[dict[str, float]] = []
    for month, group in monthly_df.groupby(month_col, sort=True):
        residuals = group[residual_col].dropna()
        n_obs = len(residuals)
        sample_variance = residuals.var(ddof=1) if n_obs > 1 else pooled_variance
        weight = n_obs / (n_obs + k_shrinkage) if (n_obs + k_shrinkage) else 1.0
        shrunk_variance = weight * sample_variance + (1 - weight) * pooled_variance
        rows.append(
            {
                "month": int(month),
                "n_obs": int(n_obs),
                "sample_std": float(np.sqrt(sample_variance)),
                "credibility_weight": float(weight),
                "shrunk_std": float(np.sqrt(shrunk_variance)),
            }
        )
    return pd.DataFrame(rows).set_index("month")


def _validated_residual_pool(resid_pool: Iterable[float]) -> np.ndarray:
    residuals = np.asarray(list(resid_pool), dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    if residuals.size == 0:
        raise ValueError("resid_pool must contain at least one finite value")
    return residuals


def simulate_swap_payout(
    strike: float,
    resid_pool: Iterable[float],
    notional: float,
    n_sims: int = 20_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap a linear index swap around a reference level equal to strike."""
    if n_sims <= 0 or notional < 0:
        raise ValueError("n_sims must be positive and notional non-negative")

    residuals = _validated_residual_pool(resid_pool)
    rng = np.random.default_rng(seed)
    simulated_cf = np.clip(
        strike + rng.choice(residuals, size=n_sims, replace=True), 0.0, 1.0
    )
    payout = notional * (simulated_cf - strike)
    return simulated_cf, payout


def simulate_floor_option_payout(
    expected_cf: float,
    floor_strike: float,
    resid_pool: Iterable[float],
    notional: float,
    n_sims: int = 20_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap a wind floor payoff without centering the index on the strike.

    The simulated index is centered on ``expected_cf``. The contractual floor
    strike is a separate input, avoiding the common error of changing the
    underlying distribution whenever the option strike changes.
    """
    if n_sims <= 0 or notional < 0:
        raise ValueError("n_sims must be positive and notional non-negative")

    residuals = _validated_residual_pool(resid_pool)
    rng = np.random.default_rng(seed)
    simulated_cf = np.clip(
        expected_cf + rng.choice(residuals, size=n_sims, replace=True), 0.0, 1.0
    )
    payout = notional * np.maximum(floor_strike - simulated_cf, 0.0)
    return simulated_cf, payout


def expected_shortfall(values: Iterable[float], alpha: float = 0.05) -> float:
    """Return the mean of observations at or below the alpha quantile."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    array = np.asarray(values, dtype=float)
    cutoff = np.quantile(array, alpha)
    return float(array[array <= cutoff].mean())
