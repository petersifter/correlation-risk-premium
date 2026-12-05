from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MONTHS_PER_YEAR = 12


def gross_pnl(history: pd.DataFrame) -> pd.Series:
    realized_spread = history["avg_single_vol"] - history["index_vol"]
    implied_spread = history["avg_single_implied_vol"] - history["index_implied_vol"]
    return ((realized_spread - implied_spread) * 100.0).rename("gross_pnl_volpts")


def trading_cost(history: pd.DataFrame) -> pd.Series:
    total = history["index_half_spread_volpts"] + history["basket_half_spread_volpts"]
    return total.rename("cost_volpts")


def net_pnl(history: pd.DataFrame) -> pd.Series:
    return (gross_pnl(history) - trading_cost(history)).rename("net_pnl_volpts")


@dataclass(frozen=True)
class Performance:
    n_months: int
    mean: float
    volatility: float
    sharpe: float
    hit_rate: float
    worst_month: float
    max_drawdown: float
    total: float


def performance(pnl: pd.Series) -> Performance:
    values = pnl.dropna()
    cumulative = values.cumsum()
    drawdown = cumulative - cumulative.cummax()
    volatility = float(values.std(ddof=1))

    return Performance(
        n_months=len(values),
        mean=float(values.mean()),
        volatility=volatility,
        sharpe=float(values.mean() / volatility * np.sqrt(MONTHS_PER_YEAR)),
        hit_rate=float((values > 0).mean()),
        worst_month=float(values.min()),
        max_drawdown=float(drawdown.min()),
        total=float(cumulative.iloc[-1]),
    )


def expanding_quantile_signal(
    series: pd.Series,
    quantile: float = 0.75,
    min_periods: int = 36,
) -> pd.Series:
    # shift(1): the threshold only uses earlier observations
    threshold = series.expanding(min_periods=min_periods).quantile(quantile).shift(1)
    return (series >= threshold).fillna(value=False).rename("signal")
