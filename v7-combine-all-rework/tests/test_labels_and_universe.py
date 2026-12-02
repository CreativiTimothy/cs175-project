"""Labels describe the trade we would really make, and universes only use the past."""

import numpy as np
import pandas as pd

from conftest import make_daily_bars, with_current_bar
from stockai.dataset import _finish_daily
from stockai.universe import compute_membership, mark_stocks


def test_close_and_next_open_labels(daily_bars):
    frame = with_current_bar(daily_bars)
    close_mode, _ = _finish_daily(frame.copy(), "close")
    open_mode, _ = _finish_daily(frame.copy(), "next_open")
    aaa = frame[frame["symbol"] == "AAA"].reset_index(drop=True)
    c = close_mode[close_mode["symbol"] == "AAA"].reset_index(drop=True)
    o = open_mode[open_mode["symbol"] == "AAA"].reset_index(drop=True)
    t = 10
    assert np.isclose(c.loc[t, "entry_price"], aaa.loc[t, "close"])
    assert np.isclose(c.loc[t, "exit_price"], aaa.loc[t + 1, "close"])
    assert np.isclose(o.loc[t, "entry_price"], aaa.loc[t + 1, "open"])
    assert np.isclose(o.loc[t, "exit_price"], aaa.loc[t + 1, "close"])
    assert np.isnan(c["exit_price"].iloc[-1])        # the last day has no next day


def test_missing_day_gives_no_label():
    bars = make_daily_bars(symbols=("AAA", "SPY"))
    gap_day = bars["date"].unique()[50]
    bars = bars[~((bars["symbol"] == "AAA") & (bars["date"] == gap_day))]   # AAA halted that day
    frame, _ = _finish_daily(with_current_bar(bars.reset_index(drop=True)), "close")
    aaa = frame[frame["symbol"] == "AAA"]
    before_gap = aaa[aaa["date"] < gap_day].iloc[-1]
    assert np.isnan(before_gap["exit_price"])        # next AAA bar is two days later: not a 1-day trade


def test_membership_uses_previous_day_only():
    bars = make_daily_bars(symbols=("AAA", "BBB", "SPY"))
    assets = mark_stocks(pd.DataFrame({"symbol": ["AAA", "BBB", "SPY"], "name": ["A Inc", "B Corp", "SPDR S&P 500 ETF"],
                                       "exchange": ["NASDAQ", "NYSE", "ARCA"], "status": "active"}), ["NASDAQ", "NYSE"])
    config = {"universes": {"big": {"type": "dollar_volume", "min_price": 0, "dollar_volume_window": 5, "top_n": 1,
                                    "min_history_days": 5}}}
    day = bars["date"].unique()[100]
    base = compute_membership(bars, assets, config)
    # Make BBB enormous ON that day: membership for that day must not react.
    bumped = bars.copy()
    bumped.loc[(bumped["symbol"] == "BBB") & (bumped["date"] == day), "volume"] *= 1e6
    after = compute_membership(bumped, assets, config)
    pick = lambda m: m[(m["date"] == day) & m["in_big"]]["symbol"].tolist()
    assert pick(base) == pick(after)
    assert "SPY" not in set(base.loc[base["in_big"], "symbol"])       # ETFs are not stock candidates


def _three_stocks():
    bars = make_daily_bars(symbols=("AAA", "BBB", "CCC", "SPY"))
    assets = mark_stocks(pd.DataFrame({"symbol": ["AAA", "BBB", "CCC", "SPY"],
                                       "name": ["A Inc", "B Corp", "C Co", "SPDR S&P 500 ETF"],
                                       "exchange": ["NASDAQ", "NYSE", "NYSE", "ARCA"], "status": "active"}),
                         ["NASDAQ", "NYSE"])
    return bars, assets


def test_rank_band_skips_the_largest():
    bars, assets = _three_stocks()
    # Make the dollar-volume order AAA > BBB > CCC on every day.
    for factor, symbol in ((100.0, "AAA"), (10.0, "BBB")):
        bars.loc[bars["symbol"] == symbol, "volume"] *= factor
    config = {"universes": {"second": {"type": "dollar_volume", "min_price": 0, "dollar_volume_window": 5,
                                       "rank_min": 2, "top_n": 2, "min_history_days": 5}}}
    members = compute_membership(bars, assets, config)
    assert set(members.loc[members["in_second"], "symbol"]) == {"BBB"}


def test_range_filter_uses_that_day_but_never_the_next():
    bars, assets = _three_stocks()
    # Calm stocks: 1% daily range.
    bars["high"] = bars["close"] * 1.005
    bars["low"] = bars["close"] * 0.995
    day, next_day = bars["date"].unique()[100:102]
    wide = (bars["symbol"] == "BBB") & (bars["date"] == day)
    bars.loc[wide, "high"] = bars.loc[wide, "low"] * 1.10                   # a 10% range on that day only
    config = {"universes": {"scan": {"type": "dollar_volume", "min_price": 0, "dollar_volume_window": 5,
                                     "min_range": 0.08, "range_includes_today": True, "min_history_days": 5}}}
    members = compute_membership(bars, assets, config)
    chosen = members.loc[members["in_scan"]]
    assert list(zip(chosen["symbol"], chosen["date"])) == [("BBB", day)]  # known at that day's close only
    # Without range_includes_today the same move only counts from the next day on.
    config["universes"]["scan"]["range_includes_today"] = False
    members = compute_membership(bars, assets, config)
    chosen = members.loc[members["in_scan"]]
    assert list(zip(chosen["symbol"], chosen["date"])) == [("BBB", next_day)]
