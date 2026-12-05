from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


def newey_west_lags(n_obs: int) -> int:
    # Newey and West (1994) rule of thumb
    return max(1, int(4 * (n_obs / 100) ** (2 / 9)))


def _hac_fit(y, x, lags: int):
    return sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False})


@dataclass(frozen=True)
class MeanEstimate:
    mean: float
    std_error: float
    t_statistic: float
    n_obs: int
    lags: int


def newey_west_mean(series: pd.Series, lags: int | None = None) -> MeanEstimate:
    values = series.dropna().to_numpy(dtype=float)
    lags = newey_west_lags(values.size) if lags is None else lags
    fit = _hac_fit(values, np.ones((values.size, 1)), lags)
    return MeanEstimate(
        mean=float(fit.params[0]),
        std_error=float(fit.bse[0]),
        t_statistic=float(fit.tvalues[0]),
        n_obs=values.size,
        lags=lags,
    )


@dataclass(frozen=True)
class HacRegression:
    coefficients: pd.Series
    std_errors: pd.Series
    r_squared: float
    n_obs: int
    lags: int

    @property
    def t_statistics(self) -> pd.Series:
        return (self.coefficients / self.std_errors).rename("t")

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "estimate": self.coefficients,
                "std_error": self.std_errors,
                "t": self.t_statistics,
            }
        )


def hac_regression(
    y: pd.Series,
    regressors: dict[str, pd.Series],
    lags: int | None = None,
) -> HacRegression:
    frame = pd.concat({"__y__": y, **regressors}, axis=1).dropna()
    lags = newey_west_lags(len(frame)) if lags is None else lags
    design = sm.add_constant(frame[list(regressors)], has_constant="add")
    fit = _hac_fit(frame["__y__"], design, lags)
    return HacRegression(
        coefficients=fit.params.rename("estimate"),
        std_errors=fit.bse.rename("std_error"),
        r_squared=float(fit.rsquared),
        n_obs=len(frame),
        lags=lags,
    )


@dataclass(frozen=True)
class ForecastRegression:
    alpha: float
    beta: float
    alpha_std_error: float
    beta_std_error: float
    r_squared: float
    n_obs: int
    lags: int

    @property
    def t_alpha(self) -> float:
        return self.alpha / self.alpha_std_error

    @property
    def t_beta_equals_one(self) -> float:
        return (self.beta - 1.0) / self.beta_std_error


def forecast_regression(
    realized: pd.Series,
    implied: pd.Series,
    lags: int | None = None,
) -> ForecastRegression:
    fit = hac_regression(realized, {"implied": implied}, lags=lags)
    return ForecastRegression(
        alpha=float(fit.coefficients["const"]),
        beta=float(fit.coefficients["implied"]),
        alpha_std_error=float(fit.std_errors["const"]),
        beta_std_error=float(fit.std_errors["implied"]),
        r_squared=fit.r_squared,
        n_obs=fit.n_obs,
        lags=fit.lags,
    )


def subsample_means(series: pd.Series, by: pd.Series) -> pd.DataFrame:
    frame = pd.concat({"value": series, "group": by}, axis=1).dropna()
    rows = []
    for group, chunk in frame.groupby("group", sort=True):
        estimate = newey_west_mean(chunk["value"])
        rows.append(
            {
                "group": group,
                "n": estimate.n_obs,
                "mean": estimate.mean,
                "std_error": estimate.std_error,
                "t_statistic": estimate.t_statistic,
                "ci_low": estimate.mean - 1.96 * estimate.std_error,
                "ci_high": estimate.mean + 1.96 * estimate.std_error,
            }
        )
    return pd.DataFrame(rows).set_index("group")
