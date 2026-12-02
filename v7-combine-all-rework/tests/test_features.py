"""The most important property of the features: no look-ahead.

If a feature for day t changed when we edit data from day t+1 or later, the
model would be "seeing the future" and every result would be invalid.
"""

import numpy as np
import pandas as pd

from conftest import with_current_bar
from stockai.features import price_features


def _features(daily):
    frame = with_current_bar(daily)
    return price_features(frame, "1day")


def test_features_do_not_use_future_bars(daily_bars):
    cutoff = daily_bars["date"].unique()[300]
    original = _features(daily_bars)

    # Wreck every bar after the cutoff.
    changed = daily_bars.copy()
    future = changed["date"] > cutoff
    for column in ("open", "high", "low", "close", "close_raw"):
        changed.loc[future, column] *= 3.0
    changed.loc[future, ["volume", "volume_raw"]] *= 10
    modified = _features(changed)

    past = (daily_bars["date"] <= cutoff).to_numpy()
    columns = [c for c in original.columns if c.startswith("f_")]
    pd.testing.assert_frame_equal(original.loc[past, columns], modified.loc[past, columns])


def test_history_features_ignore_the_current_bar(daily_bars):
    """Rolling features (volatility, moving averages, RSI ...) must only use
    completed bars. Only the f_ features that describe the current bar may
    change when the current bar changes."""
    frame = with_current_bar(daily_bars)
    row = 350
    base = price_features(frame, "1day").iloc[row]
    frame2 = frame.copy()
    for column in ("open", "high", "low", "close", "volume"):
        frame2.loc[row, column] *= 2.0                  # change the full bar, not the cur_ snapshot
    changed = price_features(frame2, "1day").iloc[row]
    history_columns = [c for c in base.index if c.startswith(("f_rv", "f_atr", "f_rsi", "f_max", "f_min", "f_skew",
                                                               "f_volume_trend", "f_log_dollar", "f_streak"))]
    for column in history_columns:
        assert np.isclose(base[column], changed[column], equal_nan=True), column


def test_features_start_fresh_for_each_symbol(daily_bars):
    """Rolling windows must not reach back into the previous symbol's rows."""
    features = _features(daily_bars)
    first_rows = daily_bars.groupby("symbol").head(1).index
    assert features.loc[first_rows, "f_mom_5"].isna().all()
    assert features.loc[first_rows, "f_rv_20"].isna().all()


def test_minute_bars_combine_into_any_session_divisor():
    """1-minute bars -> N-minute bars that start at 9:30 and never mix days."""
    from stockai.bars import aggregate_minutes
    from stockai.features import windows_for

    times = pd.date_range("2025-03-03 09:30", "2025-03-03 15:59", freq="1min")
    times = times.append(pd.date_range("2025-03-04 09:30", "2025-03-04 15:59", freq="1min"))
    price = np.arange(1, len(times) + 1, dtype=float)
    minute = pd.DataFrame({"symbol": "AAA", "time": times, "open": price, "high": price + 0.5, "low": price - 0.5,
                           "close": price, "volume": 1.0, "vwap": price, "trades": 1})
    for size in (5, 15, 30, 65, 78, 130, 195):
        bars = aggregate_minutes(minute, size)
        assert len(bars) == 2 * 390 // size                       # same number of bars every day
        first = bars.iloc[0]
        assert first["time"] == pd.Timestamp("2025-03-03 09:30")
        assert (first["open"], first["close"], first["volume"]) == (1.0, float(size), float(size))
        assert bars["time"].dt.normalize().nunique() == 2
        assert bars.groupby(bars["time"].dt.normalize())["time"].max().dt.strftime("%H:%M").eq(
            (pd.Timestamp("2025-03-03 16:00") - pd.Timedelta(minutes=size)).strftime("%H:%M")).all()
        windows = windows_for(f"{size}min")                        # every bar size gets usable windows
        assert set(windows["rs"]) <= set(windows["mom"])
