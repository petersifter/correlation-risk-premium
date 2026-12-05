from __future__ import annotations

import numpy as np
import pandas as pd

from dispersion.inference import HacRegression, hac_regression


def index_volatility_premium(history: pd.DataFrame) -> pd.Series:
    return ((history["index_implied_vol"] - history["index_vol"]) * 100.0).rename("index_vrp")


def volatility_exposure(pnl: pd.Series, history: pd.DataFrame) -> HacRegression:
    return hac_regression(pnl, {"index_vrp": index_volatility_premium(history)})


def crash_exposure(pnl: pd.Series, history: pd.DataFrame) -> HacRegression:
    market = history["index_return"]
    return hac_regression(pnl, {"market_return": market, "market_return_sq": market**2})


def event_table(
    pnl: pd.Series,
    history: pd.DataFrame,
    events: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for label, date in events.items():
        key = pd.Timestamp(date)
        window = history.loc[key]
        rows.append(
            {
                "event": label,
                "formed": key.date(),
                "implied_corr": window["implied_correlation"],
                "realized_corr": window["realized_correlation"],
                "corr_surprise": window["realized_correlation"] - window["implied_correlation"],
                "index_iv": window["index_implied_vol"],
                "index_rv": window["index_vol"],
                "market_return": window["index_return"],
                "pnl": float(pnl.get(key, np.nan)),
            }
        )
    return pd.DataFrame(rows).set_index("event")
