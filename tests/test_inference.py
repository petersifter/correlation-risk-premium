from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dispersion.inference import forecast_regression, newey_west_lags, subsample_means


def ar1(n: int, rho: float, seed: int = 11, scale: float = 1.0, mean: float = 0.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    shocks = rng.normal(scale=scale, size=n)
    values = np.empty(n)
    values[0] = shocks[0]
    for t in range(1, n):
        values[t] = rho * values[t - 1] + shocks[t]
    return pd.Series(values + mean, index=pd.bdate_range("2000-01-01", periods=n, freq="ME"))


def test_automatic_lag():
    assert newey_west_lags(100) == 4
    assert newey_west_lags(346) == 5
    assert newey_west_lags(2) == 1


def test_known_regression():
    implied = pd.Series(np.linspace(0.1, 0.9, 200))
    realized = 0.05 + 0.8 * implied

    fit = forecast_regression(realized, implied, lags=2)
    assert fit.alpha == pytest.approx(0.05)
    assert fit.beta == pytest.approx(0.8)
    assert fit.r_squared == pytest.approx(1.0)


def test_beta_t_stat_against_one():
    rng = np.random.default_rng(3)
    implied = pd.Series(np.linspace(0.1, 0.9, 300))
    realized = 0.5 * implied + pd.Series(rng.normal(scale=0.05, size=300))

    fit = forecast_regression(realized, implied, lags=3)

    assert fit.beta == pytest.approx(0.5, abs=0.05)
    assert fit.t_beta_equals_one == pytest.approx((fit.beta - 1.0) / fit.beta_std_error, rel=1e-12)
    assert fit.t_beta_equals_one < -5


def test_regression_drops_unpaired_rows():
    implied = ar1(100, rho=0.4)
    realized = implied * 0.7
    realized.iloc[:10] = np.nan

    fit = forecast_regression(realized, implied)
    assert fit.n_obs == 90


def test_subsample_means():
    series = pd.concat(
        [
            ar1(120, rho=0.5, mean=0.15, scale=0.02, seed=1),
            ar1(120, rho=0.5, mean=0.03, scale=0.02, seed=2),
        ]
    )
    series.index = pd.RangeIndex(len(series))
    groups = pd.Series(["early"] * 120 + ["late"] * 120, index=series.index)

    table = subsample_means(series, groups)
    assert list(table.index) == ["early", "late"]
    assert (table["ci_low"] < table["mean"]).all()
    assert (table["mean"] < table["ci_high"]).all()
    assert table.loc["early", "mean"] > table.loc["late", "mean"]
