"""Synthetic data shared by the tests (no internet or Alpaca keys needed)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def make_daily_bars(symbols=("AAA", "BBB", "SPY", "QQQ", "IWM"), days=400, seed=0):
    """Random-walk daily bars for a few symbols on a shared business-day calendar."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=days)
    frames = []
    for i, symbol in enumerate(symbols):
        returns = rng.normal(0.0005, 0.02, days)
        close = 20 * (i + 1) * np.exp(np.cumsum(returns))
        open_ = close * np.exp(rng.normal(0, 0.005, days))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.01, days)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.01, days)))
        volume = rng.integers(100_000, 1_000_000, days).astype(float)
        frames.append(pd.DataFrame({"symbol": symbol, "date": dates, "open": open_, "high": high, "low": low,
                                    "close": close, "volume": volume, "close_raw": close, "volume_raw": volume}))
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)


def with_current_bar(daily):
    """Prepare bars the way dataset.py does for the 'close' decision mode."""
    frame = daily.copy()
    for column in ("open", "high", "low", "close", "volume"):
        frame[f"cur_{column}"] = frame[column]
    frame["dollar_volume"] = frame["close_raw"] * frame["volume_raw"]
    frame["price_level"] = frame.groupby("symbol")["close_raw"].shift(1).fillna(frame["close_raw"])
    frame["time"] = frame["date"]
    return frame


@pytest.fixture
def daily_bars():
    return make_daily_bars()


def make_model_table(rows_per_time=30, times=160, n_features=8, seed=1):
    """A small model-ready table with a weak signal in f_0."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-01", periods=times)
    symbols = [f"S{i:02d}" for i in range(rows_per_time)]
    table = pd.DataFrame([(s, d) for s in symbols for d in dates], columns=["symbol", "time"])
    for j in range(n_features):
        table[f"f_{j}"] = rng.normal(size=len(table)).astype("float32")
    table["f_ret"] = table["f_0"]
    table["f_mom_mid"] = table["f_1"]
    table["ret"] = 0.01 * table["f_0"] + rng.normal(0, 0.02, len(table))
    table["ret_spy"] = table.groupby("time")["ret"].transform("mean")
    table["excess"] = table["ret"] - table["ret_spy"]
    table["y_up"] = (table["ret"] > 0).astype("float32")
    table["y_beat"] = (table["ret"] > table["ret_spy"]).astype("float32")
    table["price_level"] = 10.0
    table["is_ultra"] = False
    table["is_legacy"] = False
    table["f_log_dollar_volume"] = 15.0
    return table.sort_values(["symbol", "time"]).reset_index(drop=True)


@pytest.fixture
def model_table():
    return make_model_table()
