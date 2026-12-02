"""Loading stored bars and deriving new bar types from them.

  daily       adjusted daily bars plus the raw (unadjusted) close and volume
  30-minute   regular-hours bars, Eastern time
  N-minute    any bar size dividing the session, built from the 1-minute archive
  snapshots   "the day so far as of 15:00", built from 30-minute bars
  weekly      Monday-to-Friday bars built from daily bars
  monthly     calendar-month bars built from daily bars
"""

import pandas as pd


def _symbol_filter(symbols):
    return [("symbol", "in", sorted(set(symbols)))] if symbols is not None else None


def load_daily(paths, symbols=None, start=None):
    """Adjusted daily bars with close_raw / volume_raw columns added.

    Adjusted prices are used for every return and feature (a 1-for-10 reverse
    split is not a 900% gain). Raw prices are used where the actual price level
    matters, such as "is this a penny stock?"."""
    filters = _symbol_filter(symbols)
    adjusted = pd.read_parquet(paths.daily_adj, filters=filters)
    raw = pd.read_parquet(paths.daily_raw, columns=["symbol", "date", "close", "volume"], filters=filters)
    raw = raw.rename(columns={"close": "close_raw", "volume": "volume_raw"})
    daily = adjusted.merge(raw, on=["symbol", "date"], how="left")
    if start is not None:
        daily = daily[daily["date"] >= pd.Timestamp(start)]
    daily = daily.dropna(subset=["open", "high", "low", "close"])
    daily = daily[(daily["close"] > 0) & (daily["low"] > 0)]
    return daily.sort_values(["symbol", "date"]).reset_index(drop=True)


def load_30min(paths, symbols=None, start=None, end=None):
    """Regular-hours 30-minute bars for the given symbols and date range."""
    frames = []
    for path in sorted(paths.bars30_dir.glob("*.parquet")):
        period = pd.Period(path.stem, freq="Q")
        if start is not None and period.end_time < pd.Timestamp(start):
            continue
        if end is not None and period.start_time > pd.Timestamp(end):
            continue
        frame = pd.read_parquet(path, filters=_symbol_filter(symbols))
        if len(frame):
            frames.append(frame)
    if not frames:
        raise FileNotFoundError("No 30-minute bars found. Run the download step first.")
    bars = pd.concat(frames, ignore_index=True)
    if start is not None:
        bars = bars[bars["time"] >= pd.Timestamp(start)]
    if end is not None:
        bars = bars[bars["time"] < pd.Timestamp(end)]
    bars = bars.drop_duplicates(["symbol", "time"], keep="last")
    bars = bars[(bars["close"] > 0) & (bars["low"] > 0)]
    bars["date"] = bars["time"].dt.normalize()
    return bars.sort_values(["symbol", "time"]).reset_index(drop=True)


SESSION_OPEN = 9 * 60 + 30          # 9:30 Eastern, in minutes after midnight
SESSION_MINUTES = 390               # 9:30-16:00


def aggregate_minutes(bars, minutes):
    """Combine 1-minute bars into N-minute bars that start at 9:30.

    N must divide the 390-minute session, so every day has the same number of
    complete bars (5 -> 78 bars a day, 78 -> 5 bars, 195 -> 2 bars). A bar's
    time is its start time, like Alpaca's bars. Minutes without trades have
    no 1-minute bar, which is fine: open/close come from the first/last
    minute that traded."""
    if SESSION_MINUTES % minutes:
        raise ValueError(f"{minutes} does not divide the 390-minute trading session")
    bars = bars.sort_values(["symbol", "time"])
    minute = bars["time"].dt.hour * 60 + bars["time"].dt.minute - SESSION_OPEN
    inside = (minute >= 0) & (minute < SESSION_MINUTES)
    bars, minute = bars[inside], minute[inside]
    start = bars["time"].dt.normalize() + pd.to_timedelta(SESSION_OPEN + minute // minutes * minutes, unit="min")
    value = bars["vwap"].fillna(bars["close"]) * bars["volume"]
    grouped = bars.assign(start=start.to_numpy(), value=value.to_numpy()).groupby(["symbol", "start"], sort=False)
    out = grouped.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                      volume=("volume", "sum"), value=("value", "sum"), trades=("trades", "sum")).reset_index()
    out["vwap"] = out["value"] / out["volume"].where(out["volume"] > 0)
    return out.drop(columns=["value"]).rename(columns={"start": "time"})


def load_intraday(paths, minutes, symbols=None, start=None, end=None):
    """N-minute bars built from the 1-minute archive (one quarter file at a
    time, so memory stays small)."""
    frames = []
    for path in sorted(paths.bars1_dir.glob("*.parquet")):
        period = pd.Period(path.stem, freq="Q")
        if start is not None and period.end_time < pd.Timestamp(start):
            continue
        if end is not None and period.start_time > pd.Timestamp(end):
            continue
        frame = pd.read_parquet(path, filters=_symbol_filter(symbols))
        if len(frame):
            frames.append(aggregate_minutes(frame, minutes))
    if not frames:
        raise FileNotFoundError("No 1-minute bars found. Run: python -m stockai download --only-minutes")
    bars = pd.concat(frames, ignore_index=True)
    if start is not None:
        bars = bars[bars["time"] >= pd.Timestamp(start)]
    if end is not None:
        bars = bars[bars["time"] < pd.Timestamp(end)]
    bars = bars.drop_duplicates(["symbol", "time"], keep="last")
    bars = bars[(bars["close"] > 0) & (bars["low"] > 0)]
    bars["date"] = bars["time"].dt.normalize()
    return bars.sort_values(["symbol", "time"]).reset_index(drop=True)


def _minutes(clock):
    hours, minutes = clock.split(":")
    return int(hours) * 60 + int(minutes)


def snapshots_from_30min(bars, cutoff="15:00", entry_time="15:30"):
    """Summarize each day as it looked at the cutoff time.

    snap_open/high/low/close/volume describe the day from 9:30 up to the cutoff
    (using bars that *finished* by then). entry_price is the open of the bar
    starting at entry_time: the price we assume we buy at."""
    minute = bars["time"].dt.hour * 60 + bars["time"].dt.minute
    before = bars[minute < _minutes(cutoff)]
    grouped = before.groupby(["symbol", "date"], sort=False)
    snap = grouped.agg(
        snap_open=("open", "first"),
        snap_high=("high", "max"),
        snap_low=("low", "min"),
        snap_close=("close", "last"),
        snap_volume=("volume", "sum"),
        snap_bars=("close", "size"),
    ).reset_index()
    entry = bars.loc[minute == _minutes(entry_time), ["symbol", "date", "open"]].rename(columns={"open": "entry_price"})
    return snap.merge(entry, on=["symbol", "date"], how="left")


def build_snapshot_table(paths, config):
    """Create data/<run>/interim/daily_snapshots.parquet from every quarter file."""
    settings = config["preclose"]
    frames = []
    for path in sorted(paths.bars30_dir.glob("*.parquet")):
        bars = pd.read_parquet(path)
        if not len(bars):
            continue
        bars["date"] = bars["time"].dt.normalize()
        bars = bars.sort_values(["symbol", "time"])
        frames.append(snapshots_from_30min(bars, settings["snapshot_cutoff"], settings["entry_time"]))
    table = pd.concat(frames, ignore_index=True).drop_duplicates(["symbol", "date"], keep="last")
    table.to_parquet(paths.snapshots, index=False)
    return table


def make_weekly(daily, freq="W-FRI"):
    """Weekly bars (weeks end on Friday). 'date' is the last trading day of the
    week, which is when the weekly decision is made. freq="M" gives monthly
    bars the same way (the 'week' column then holds the month)."""
    daily = daily.sort_values(["symbol", "date"])
    week = daily["date"].dt.to_period(freq).rename("week")
    weekly = daily.groupby(["symbol", week], sort=False).agg(
        date=("date", "last"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        close_raw=("close_raw", "last"),
        volume_raw=("volume_raw", "sum"),
        days=("close", "size"),
    ).reset_index()
    return weekly.sort_values(["symbol", "date"]).reset_index(drop=True)
