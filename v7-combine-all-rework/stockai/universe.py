"""Point-in-time stock universes.

A universe answers "which stocks are candidates on date d?". The answer only
uses data up to the previous trading day (yesterday's closing price and the
average dollar volume before d). This matters for two reasons:

  * No look-ahead: picking "stocks that later became large" would leak the
    future into the backtest.
  * Less survivorship bias: a penny stock that later went bankrupt is still a
    candidate on the days it was trading, just like it was in real life.

Universe types (configured in the settings file):
  dollar_volume  most-traded stocks inside a price band (large, mid, small,
                 penny, and the "scanner" universes penny_scan / scan_all)
  symbols_file   a fixed list of symbols (legacy100 from the progress report)
  subset         the top N of another universe (large30, penny30)

Market capitalization is not available from Alpaca, so size is approximated
by the rank of average dollar volume: rank 1-500 is "large", 501-1500 "mid"
and 1501-3000 "small". Trading activity and company size are closely related,
so this is a reasonable stand-in.

The scanner universes add a volatility filter: the day's trading range,
(high - low) / low, must be at least e.g. 8%. With range_includes_today the
range of the decision day itself is used. That day's high and low are
final at its close, and every timeframe that uses these universes decides at
or after the close, so this is not look-ahead. dataset.py refuses to combine
such a universe with a timeframe that decides earlier (preclose, intraday).
"""

import re

import numpy as np
import pandas as pd

from stockai.config import read_symbol_file

# Asset names that are not ordinary common stock (funds, warrants, preferred
# shares, blank-check companies, leveraged products ...).
NON_STOCK_NAME = re.compile(
    r"\b(?:ETF|ETN|ETP|Fund|Funds|ProShares|Direxion|iShares|SPDR|Invesco|Vanguard|Leveraged|"
    r"Inverse|2X|3X|Warrants?|Rights?|Units?|Preferred|Pfd|Notes?|Debentures?|Bonds?|"
    r"Acquisition Corp|Acquisition Corporation|Acquisition Company|Merger Corp)\b",
    re.IGNORECASE,
)
SYMBOL_PATTERN = re.compile(r"^[A-Z]{1,5}(\.[A-Z])?$")


def mark_stocks(assets, exchanges):
    """Add an is_stock column: listed common stock that we are allowed to rank."""
    assets = assets.copy()
    names = assets["name"].fillna("")
    assets["is_stock"] = (
        assets["exchange"].isin(exchanges)
        & assets["symbol"].str.match(SYMBOL_PATTERN)
        & ~names.str.contains(NON_STOCK_NAME)
    )
    return assets


def _rolling_mean_by_symbol(values, position, window):
    """Rolling mean over the previous `window` rows of the same symbol (rows are
    sorted by symbol then date). The result for day d excludes day d itself."""
    rolled = values.rolling(window, min_periods=window).mean().shift(1)
    return rolled.where(position >= window)


def uses_same_day_range(config, name):
    """True when a universe's volatility filter looks at the decision day's own
    bar (directly, or through the parent of a subset universe)."""
    settings = config["universes"][name]
    if settings["type"] == "subset":
        return uses_same_day_range(config, settings["parent"])
    return bool(settings.get("min_range")) and settings.get("range_includes_today", False)


def _daily_range(frame, position, window, includes_today):
    """Average of (high - low) / low over `window` days. With includes_today the
    window ends on day d itself (known at d's close), otherwise on day d-1."""
    day_range = (frame["high"] - frame["low"]) / frame["low"].where(frame["low"] > 0)
    rolled = day_range.rolling(window, min_periods=window).mean()
    if includes_today:
        return rolled.where(position >= window - 1)
    return rolled.shift(1).where(position >= window)


def compute_membership(daily_raw, assets, config):
    """Return one row per (symbol, date) with an in_<universe> column for each
    configured universe, plus the inputs used to decide membership."""
    frame = daily_raw[["symbol", "date", "high", "low", "close", "volume"]]
    # Add an empty row for the next trading session of every symbol that traded
    # on the latest date. Membership only needs yesterday's data, so this lets
    # us know today's candidates before today's daily bar exists (live use).
    last_date = frame["date"].max()
    latest = frame.loc[frame["date"] == last_date, ["symbol"]].drop_duplicates()
    latest["date"] = last_date + pd.offsets.BDay(1)
    frame = pd.concat([frame, latest], ignore_index=True)
    frame = frame.sort_values(["symbol", "date"]).reset_index(drop=True)
    position = frame.groupby("symbol").cumcount()          # how many earlier bars this symbol has
    stock_symbols = set(assets.loc[assets["is_stock"], "symbol"])

    out = frame[["symbol", "date"]].copy()
    out["price_prev"] = frame["close"].shift(1).where(position >= 1)   # yesterday's actual price
    out["history_days"] = position
    out["is_stock"] = frame["symbol"].isin(stock_symbols)
    dollar_volume = frame["close"] * frame["volume"]

    universes = config["universes"]
    dv_columns = {}

    # Plain universes first, subsets afterwards because they depend on a parent.
    ordered = [n for n, u in universes.items() if u["type"] != "subset"] + \
              [n for n, u in universes.items() if u["type"] == "subset"]

    for name in ordered:
        settings = universes[name]
        kind = settings["type"]
        min_history = settings.get("min_history_days", 20)

        if kind == "dollar_volume":
            window = settings.get("dollar_volume_window", 20)
            column = f"dv{window}"
            if column not in dv_columns:
                dv_columns[column] = _rolling_mean_by_symbol(dollar_volume, position, window)
                out[column] = dv_columns[column]
            eligible = out["is_stock"] & (out["history_days"] >= min_history) & (out["price_prev"] >= settings.get("min_price", 0))
            if settings.get("max_price") is not None:
                eligible &= out["price_prev"] < settings["max_price"]
            if settings.get("min_dollar_volume"):
                eligible &= out[column] >= settings["min_dollar_volume"]
            eligible &= out[column].notna()
            # Volatility filter of the scanner universes (see the module docstring).
            if settings.get("min_range"):
                range_window = settings.get("range_window", 1)
                includes_today = settings.get("range_includes_today", False)
                range_column = f"range{range_window}{'_today' if includes_today else ''}"
                if range_column not in out:
                    out[range_column] = _daily_range(frame, position, range_window, includes_today)
                eligible &= out[range_column] >= settings["min_range"]
            # Rank by dollar volume within each date and keep ranks rank_min..top_n
            # (mid caps are ranks 501-1500, so the 500 largest are skipped).
            rank = out[column].where(eligible).groupby(out["date"]).rank(ascending=False, method="first")
            in_band = (rank >= settings.get("rank_min", 1)) & (rank <= settings.get("top_n", 10**9))
            out[f"in_{name}"] = eligible & in_band
            out[f"rankdv_{name}"] = out[column].where(out[f"in_{name}"])

        elif kind == "symbols_file":
            symbols = set(read_symbol_file(settings["symbols_file"]))
            out[f"in_{name}"] = frame["symbol"].isin(symbols) & (out["history_days"] >= min_history)
            out[f"rankdv_{name}"] = np.nan

        elif kind == "subset":
            parent = settings["parent"]
            parent_dv = out[f"rankdv_{parent}"]
            rank = parent_dv.groupby(out["date"]).rank(ascending=False, method="first")
            out[f"in_{name}"] = out[f"in_{parent}"] & (rank <= settings["top_n"])
            out[f"rankdv_{name}"] = parent_dv.where(out[f"in_{name}"])
        else:
            raise ValueError(f"Unknown universe type: {kind}")

    keep = [c for c in out.columns if not c.startswith("rankdv_")]
    member_any = out[[c for c in out.columns if c.startswith("in_")]].any(axis=1)
    return out.loc[member_any, keep].reset_index(drop=True)


def universe_symbols(membership, universe):
    """Every symbol that was ever a member of a universe."""
    return sorted(membership.loc[membership[f"in_{universe}"], "symbol"].unique())
