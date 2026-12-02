"""Step 2: build model-ready tables (one row = one stock at one decision time).

Each table has
  * identifiers: symbol, time (decision time), date
  * features: every column starting with f_ (see features.py)
  * labels, describing the trade we would actually make:
        ret      log return from entry price to exit price
        ret_spy  SPY's log return over exactly the same entry and exit times
        excess   ret - ret_spy
        y_up     1 if ret > 0          (absolute direction)
        y_beat   1 if ret > ret_spy    (relative strength versus SPY)
  * slice flags: is_ultra (ultra-risky penny stock), is_legacy (progress-report symbols)

Entry and exit by bar type and decision mode:
  daily, close      buy at today's close, sell at the next close
  daily, next_open  buy at the next day's open, sell at that day's close
  daily, preclose   buy at 15:30 (open of the 15:30 bar), sell at the next close
  weekly            buy Monday's open, sell Friday's close of the following week
  monthly           buy the next month's first open, sell its last close
  30-minute         buy the next bar's open, sell that bar's close
"""

import json

import numpy as np
import pandas as pd

from stockai.bars import build_snapshot_table, load_30min, load_daily, load_intraday, make_weekly
from stockai.config import Paths, bar_type, decision_mode, intraday_minutes, preclose_timeframes, read_symbol_file
from stockai.universe import uses_same_day_range
from stockai.features import (calendar_features, cross_sectional_features, feature_columns, intraday_extras,
                              market_features, price_features, relative_features)

LABELS = ["ret", "ret_spy", "excess", "y_up", "y_beat"]
DAILY_CONTEXT = ["f_mom_5", "f_mom_20", "f_mom_60", "f_rv_20", "f_dist_ma_20", "f_dist_ma_200", "f_rsi",
                 "f_max_ret", "f_dist_high_250", "f_max_abs_ret_5", "f_log_dollar_volume"]


def _next_in_calendar(values, calendar):
    """Map each date/time to the next one in `calendar` (NaT for the last)."""
    calendar = pd.Series(sorted(set(calendar)))
    nxt = pd.Series(calendar.shift(-1).to_numpy(), index=calendar.to_numpy())
    return values.map(nxt)


def _attach_trade(frame, entry, exit_next, is_consecutive):
    """Add entry/exit prices. exit_next is the exit price taken from the next
    row of the same symbol; it is only valid when the next row really is the
    next period (no missing days or halts in between)."""
    frame["entry_price"] = entry
    frame["exit_price"] = exit_next.where(is_consecutive)
    return frame


def _labels(frame, benchmark):
    """Compute ret / ret_spy / excess / y_up / y_beat."""
    with np.errstate(divide="ignore", invalid="ignore"):
        frame["ret"] = np.log(frame["exit_price"] / frame["entry_price"])
    frame.loc[~np.isfinite(frame["ret"]), "ret"] = np.nan
    bench = frame.loc[frame["symbol"] == benchmark, ["time", "ret"]].drop_duplicates("time").set_index("time")["ret"]
    frame["ret_spy"] = frame["time"].map(bench)
    frame["excess"] = frame["ret"] - frame["ret_spy"]
    has_label = frame["ret"].notna() & frame["ret_spy"].notna()
    frame["y_up"] = (frame["ret"] > 0).astype("float32").where(has_label)
    frame["y_beat"] = (frame["ret"] > frame["ret_spy"]).astype("float32").where(has_label)
    return frame


def _daily_bars_with_current(config, paths, symbols, start, decision):
    """Daily bars with cur_* columns describing the bar at decision time."""
    daily = load_daily(paths, symbols, start=start - pd.Timedelta(days=420))
    if decision == "preclose":
        snaps = pd.read_parquet(paths.snapshots, filters=[("symbol", "in", sorted(symbols))])
        snaps = snaps[snaps["date"] >= daily["date"].min()]
        # Outer join: when predicting at 15:15 today's daily bar may not exist yet,
        # but today's snapshot does. Missing full-bar values are filled from the
        # snapshot; they are only used as "history" for later days.
        daily = daily.merge(snaps, on=["symbol", "date"], how="outer")
        for column in ("open", "high", "low", "close", "volume"):
            daily[column] = daily[column].fillna(daily[f"snap_{column}"])
            daily[f"cur_{column}"] = daily[f"snap_{column}"]
        daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
    else:
        for column in ("open", "high", "low", "close", "volume"):
            daily[f"cur_{column}"] = daily[column]
    daily["dollar_volume"] = daily["close_raw"] * daily["volume_raw"]
    previous_raw = daily.groupby("symbol")["close_raw"].shift(1)
    daily["price_level"] = previous_raw.fillna(daily["close_raw"])   # yesterday's actual price
    daily["time"] = daily["date"]
    return daily


def _finish_daily(daily, decision):
    market_dates = daily.loc[daily["symbol"] == "SPY", "date"]
    next_date = _next_in_calendar(daily["date"], market_dates)
    by_symbol = daily.groupby("symbol", sort=False)
    consecutive = by_symbol["date"].shift(-1) == next_date
    if decision == "preclose":
        entry = daily["entry_price"]                 # 15:30 price today
    elif decision == "next_open":
        entry = by_symbol["open"].shift(-1).where(consecutive)   # tomorrow's open
    else:
        entry = daily["close"]                       # today's close
    return _attach_trade(daily, entry, by_symbol["close"].shift(-1), consecutive), market_dates


def _weekly_bars(config, paths, symbols, start, freq="W-FRI"):
    """Weekly bars (freq W-FRI) or monthly bars (freq M). The trade is the
    whole next period: buy its first open, sell its last close."""
    history_days = 420 if freq == "W-FRI" else 800     # monthly features look back 12 months
    daily = load_daily(paths, symbols, start=start - pd.Timedelta(days=history_days))
    weekly = make_weekly(daily, freq)
    market_days = daily.loc[daily["symbol"] == "SPY", "date"]
    # Drop a period that is still in progress: one that still has a weekday
    # left after the last market day we have.
    period_end = weekly["week"].dt.end_time.dt.normalize()
    weekly = weekly[period_end < market_days.max() + pd.offsets.BDay(1)].copy()
    for column in ("open", "high", "low", "close", "volume"):
        weekly[f"cur_{column}"] = weekly[column]
    weekly["dollar_volume"] = weekly["close_raw"] * weekly["volume_raw"] / weekly["days"].clip(lower=1)
    weekly["price_level"] = weekly["close_raw"]
    weekly["time"] = weekly["date"]
    by_symbol = weekly.groupby("symbol", sort=False)
    # The next row must be the very next week/month (no gap from a halt or delisting).
    consecutive = (by_symbol["week"].shift(-1) == weekly["week"] + 1)
    weekly = _attach_trade(weekly, by_symbol["open"].shift(-1), by_symbol["close"].shift(-1), consecutive)
    return weekly, market_days


def _intraday_bars(config, paths, symbols, start, membership, minutes=30):
    """Intraday bars: the downloaded 30-minute bars, or any other size built
    from the 1-minute archive. Trades never cross the close: the last bar of
    the day has no next bar, so it gets no label."""
    if minutes == 30:
        bars = load_30min(paths, symbols, start=start - pd.Timedelta(days=30))
    else:
        bars = load_intraday(paths, minutes, symbols, start=start - pd.Timedelta(days=30))
    for column in ("open", "high", "low", "close", "volume"):
        bars[f"cur_{column}"] = bars[column]
    bars["dollar_volume"] = bars["close"] * bars["volume"]
    # Yesterday's actual price from the membership table (known before the session).
    price = membership.drop_duplicates(["symbol", "date"]).set_index(["symbol", "date"])["price_prev"]
    keys = pd.MultiIndex.from_arrays([bars["symbol"], bars["date"]])
    bars["price_level"] = price.reindex(keys).to_numpy()
    bars["price_level"] = bars["price_level"].fillna(bars["close"])
    bars = bars.reset_index(drop=True)
    by_symbol = bars.groupby("symbol", sort=False)
    consecutive = by_symbol["time"].shift(-1) == bars["time"] + pd.Timedelta(minutes=minutes)
    bars = _attach_trade(bars, by_symbol["open"].shift(-1), by_symbol["close"].shift(-1), consecutive)
    return bars


def _daily_context(config, paths, symbols, start):
    """Daily features as of the previous close, for the 30-minute model."""
    daily = _daily_bars_with_current(config, paths, symbols, start, decision="close")
    features = price_features(daily, "1day")
    context = pd.concat([daily[["symbol", "date"]], features[DAILY_CONTEXT]], axis=1)
    market_dates = daily.loc[daily["symbol"] == "SPY", "date"]
    context["date"] = _next_in_calendar(context["date"], market_dates)   # use on the following session
    context = context.dropna(subset=["date"])
    return context.rename(columns={c: "f_d_" + c[2:] for c in DAILY_CONTEXT})


def build_table(config, paths, timeframe, universe, start=None, keep_unlabeled=False):
    """Build the feature/label table for one timeframe and one universe."""
    settings = config["timeframes"][timeframe]
    benchmark = config["data"]["benchmark_symbol"]
    start = pd.Timestamp(start or settings["start"])
    membership = pd.read_parquet(paths.membership)
    column = f"in_{universe}"
    members = membership.loc[membership[column], ["symbol", "date", "price_prev"]]
    members = members[members["date"] >= start - pd.Timedelta(days=7)]
    symbols = set(members["symbol"]) | set(config["data"]["market_symbols"])
    print(f"[{timeframe}/{universe}] {members['symbol'].nunique():,} symbols, building features ...")

    kind = bar_type(config, timeframe)
    # A scanner universe that uses the decision day's own range is only known
    # at that day's close, so it cannot feed a model that decides earlier.
    if uses_same_day_range(config, universe) and (
            kind not in ("1day", "1week", "1month") or decision_mode(config, timeframe) == "preclose"):
        raise ValueError(f"Universe {universe} uses the full day's range, which is not known yet at the "
                         f"decision time of {timeframe}. Set range_includes_today: false for it.")
    if kind == "1day":
        decision = decision_mode(config, timeframe)
        bars = _daily_bars_with_current(config, paths, symbols, start, decision)
        bars, market_dates = _finish_daily(bars, decision)
    elif kind == "1week":
        bars, market_dates = _weekly_bars(config, paths, symbols, start)
    elif kind == "1month":
        bars, market_dates = _weekly_bars(config, paths, symbols, start, freq="M")
    elif intraday_minutes(kind):
        bars = _intraday_bars(config, paths, symbols, start, membership, intraday_minutes(kind))
        market_dates = bars.loc[bars["symbol"] == "SPY", "date"]
    else:
        raise ValueError(f"Unknown bar type {kind}")

    features = price_features(bars, kind)
    frame = pd.concat([bars, features], axis=1)
    frame = _labels(frame, benchmark)

    # Market context comes from the ETF rows, then gets attached to every stock by time.
    market_rows = frame[frame["symbol"].isin(config["data"]["market_symbols"])]
    market = market_features(market_rows, kind, benchmark)
    frame = frame.merge(market, on="time", how="left")
    frame = frame.sort_values(["symbol", "time"]).reset_index(drop=True)
    frame = pd.concat([frame, relative_features(frame, kind, benchmark)], axis=1)

    if intraday_minutes(kind):
        frame = pd.concat([frame, intraday_extras(frame)], axis=1)
        context = _daily_context(config, paths, symbols, start)
        frame = frame.merge(context, on=["symbol", "date"], how="left")

    # Keep only universe members (membership is decided per date).
    frame = frame.merge(members[["symbol", "date"]].assign(_member=True), on=["symbol", "date"], how="left")
    frame = frame[frame["_member"].eq(True) & (frame["symbol"] != benchmark) & (frame["time"] >= start)]
    frame = frame.drop(columns=["_member"])
    if not keep_unlabeled:
        frame = frame[frame["y_up"].notna()]
    frame = frame[frame["f_ret"].notna()].reset_index(drop=True)

    frame = pd.concat([frame, cross_sectional_features(frame)], axis=1)
    frame = pd.concat([frame, calendar_features(frame["time"], kind, market_dates)], axis=1)

    # Slice flags
    legacy = set(read_symbol_file(config["data"]["legacy_symbols_file"]))
    frame["is_legacy"] = frame["symbol"].isin(legacy)
    frame["is_ultra"] = False
    for slice_settings in config.get("slices", {}).values():
        if slice_settings.get("universe") == universe:
            big_move = "f_d_max_abs_ret_5" if intraday_minutes(kind) else "f_max_abs_ret_5"
            moved = frame[big_move] >= np.log1p(slice_settings["min_abs_return_5d"])
            frame["is_ultra"] = (frame["price_level"] < slice_settings["max_price"]) | moved

    keep = (["symbol", "time", "date", "entry_price", "exit_price", "price_level"] + feature_columns(frame)
            + LABELS + ["is_ultra", "is_legacy"])
    frame = frame[keep]
    feature_list = feature_columns(frame)
    frame[feature_list] = frame[feature_list].astype("float32")
    frame = frame.sort_values(["symbol", "time"]).reset_index(drop=True)
    return frame


def table_universes(config, timeframe):
    return list(config["timeframes"][timeframe]["universes"])


def run_build(config, timeframe=None, universe=None):
    paths = Paths(config)
    paths.make_dirs()
    timeframes = [timeframe] if timeframe else list(config["timeframes"])

    if any(tf in preclose_timeframes(config) for tf in timeframes):
        newest_bars = max((p.stat().st_mtime for p in paths.bars30_dir.glob("*.parquet")), default=0)
        if not paths.snapshots.exists() or paths.snapshots.stat().st_mtime < newest_bars:
            print("Building 15:00 snapshots from 30-minute bars ...")
            build_snapshot_table(paths, config)

    for tf in timeframes:
        for uni in ([universe] if universe else table_universes(config, tf)):
            table = build_table(config, paths, tf, uni)
            path = paths.dataset(tf, uni)
            table.to_parquet(path, index=False)
            summary = {
                "rows": int(len(table)),
                "symbols": int(table["symbol"].nunique()),
                "first": str(table["time"].min()),
                "last": str(table["time"].max()),
                "features": feature_columns(table),
                "up_rate": float(table["y_up"].mean()),
                "beat_rate": float(table["y_beat"].mean()),
            }
            path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
            print(f"  saved {path.name}: {summary['rows']:,} rows, {len(summary['features'])} features, "
                  f"up rate {summary['up_rate']:.3f}, beat-SPY rate {summary['beat_rate']:.3f}")
