"""Feature engineering: turning bars into numbers a model can learn from.

The central idea: every feature must be computable at the decision time.

Each row has two kinds of bars:
  * history bars: completed bars before the decision bar (yesterday and earlier
    for the daily model). Everything rolling (volatility, moving averages, RSI
    ...) uses only these.
  * the current bar (columns cur_open, cur_high, cur_low, cur_close,
    cur_volume): the bar we are deciding on. For the daily "preclose" model it
    is today's 9:30-15:00 snapshot, not the full day, because the last hour has
    not happened yet when we decide. For the other models it is the bar that
    just finished.

All price features are log ratios (for example log(today / yesterday)), so a
$3 penny stock and a $300 large cap are on the same scale, and +10% / -10%
moves are symmetric. This continues the log-return idea from Prototype 2.

Feature name prefixes:
  f_       the stock itself
  f_m_     the overall market (SPY, QQQ, IWM), identical for every stock that day
  f_x_     the stock's rank against the other stocks in the universe that day
  f_d_     daily context for the 30-minute model (multi-timeframe input)
  f_c_     calendar (day of week, turn of month, time of day)
"""

import numpy as np
import pandas as pd

from stockai.config import intraday_minutes

# Window lengths are counted in bars of the timeframe being modeled. For
# example mom=[2, 5, ...] on daily bars means 2-day and 5-day momentum.
WINDOWS = {
    "1day": dict(mom=[2, 5, 10, 20, 60, 120, 250], rv=[5, 20, 60], ma=[10, 20, 50, 200], hilo=[20, 60, 250],
                 vol_avg=20, vol_trend=(5, 60), atr=14, rsi=14, extreme=20, skew=60, beta=60, rs=[5, 20, 60],
                 liquidity=20),
    "1week": dict(mom=[2, 4, 8, 13, 26, 52], rv=[4, 13, 26], ma=[4, 13, 26, 52], hilo=[13, 52],
                  vol_avg=13, vol_trend=(4, 26), atr=8, rsi=8, extreme=8, skew=26, beta=26, rs=[4, 13, 26],
                  liquidity=4),
    # Monthly windows stop at 12 months: the data starts in 2016, so longer
    # windows would leave too few training months.
    "1month": dict(mom=[2, 3, 6, 12], rv=[3, 6, 12], ma=[3, 6, 12], hilo=[6, 12],
                   vol_avg=6, vol_trend=(2, 12), atr=6, rsi=6, extreme=6, skew=12, beta=12, rs=[3, 6, 12],
                   liquidity=3),
    "30min": dict(mom=[2, 4, 8, 13, 26, 65], rv=[13, 26, 65], ma=[13, 26, 65], hilo=[13, 65],
                  vol_avg=26, vol_trend=(4, 26), atr=13, rsi=13, extreme=26, skew=65, beta=65, rs=[4, 13, 26],
                  liquidity=26),
}



def windows_for(timeframe):
    """Window lengths for a bar type. Intraday bar sizes other than 30 minutes
    get windows scaled to the number of bars per day (n): about one day, two
    days and five days of bars, so a 5-minute and a 130-minute model look at
    the same stretch of time."""
    if timeframe in WINDOWS:
        return WINDOWS[timeframe]
    minutes = intraday_minutes(timeframe)
    if minutes is None:
        raise ValueError(f"Unknown bar type {timeframe}")
    n = max(390 // minutes, 2)                          # bars per day (at least 2)
    day, two, five = n, 2 * n, 5 * n
    return dict(mom=sorted({2, 4, 8, day, two, five}), rv=[day, two, five], ma=[day, two, five], hilo=[day, five],
                vol_avg=two, vol_trend=(max(2, day // 3), two), atr=day, rsi=max(day, 6), extreme=two, skew=five,
                beta=five, rs=[day, two, five], liquidity=two)


# Features that get a cross-sectional rank version (f_x_...). A rank says
# "this stock had the 90th-percentile return of all stocks today", which stays
# meaningful in calm and wild markets alike.
RANKED = ["f_ret", "f_gap", "f_body", "f_volume_ratio", "f_close_loc", "f_rv_mid", "f_mom_short", "f_mom_mid",
          "f_mom_long", "f_dist_ma_mid", "f_max_ret", "f_log_dollar_volume", "f_rs_mid"]

# Per-bar inputs for the recurrent models (GRU/LSTM/RNN). They describe the
# shape of each bar; the network learns the history from the sequence itself.
SEQUENCE_FEATURES = ["f_ret", "f_gap", "f_body", "f_range", "f_close_loc", "f_upper_wick", "f_lower_wick",
                     "f_volume_ratio", "f_m_spy_ret", "f_x_ret"]


def _log_ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(a / b)


class _Grouped:
    """Fast per-symbol shift and rolling for a table sorted by (symbol, time).

    Instead of a slow groupby().rolling(), we roll down the whole column and
    then blank out rows whose window would reach into the previous symbol.
    `position` is the row number inside the symbol (0, 1, 2, ...)."""

    def __init__(self, frame):
        self.position = frame.groupby("symbol", sort=False).cumcount().to_numpy()

    def shift(self, series, k=1):
        return series.shift(k).where(self.position >= k)

    def roll(self, series, window, how, lag=1):
        """Rolling statistic over `window` bars ending `lag` bars ago (lag=1
        means "up to the previous bar", which keeps the current bar out)."""
        rolled = getattr(series.rolling(window, min_periods=window), how)()
        if lag:
            rolled = rolled.shift(lag)
        return rolled.where(self.position >= window - 1 + lag)


def price_features(frame, timeframe):
    """Stock-level features for every row of `frame`.

    frame must be sorted by symbol then time and contain:
      open, high, low, close, volume   completed bars (history)
      cur_open ... cur_volume          the bar being decided on
      price_level                      actual (unadjusted) price, for f_log_price
      dollar_volume                    raw close x raw volume of completed bars
    """
    w = windows_for(timeframe)
    g = _Grouped(frame)
    close, high, low, volume = frame["close"], frame["high"], frame["low"], frame["volume"]
    c_open, c_high, c_low, c_close, c_vol = (frame[f"cur_{x}"] for x in ("open", "high", "low", "close", "volume"))
    prev_close = g.shift(close)
    out = {}

    # Shape of the current bar
    out["f_gap"] = _log_ratio(c_open, prev_close)                 # opening jump versus the last close
    out["f_ret"] = _log_ratio(c_close, prev_close)                # return of the current bar
    out["f_body"] = _log_ratio(c_close, c_open)                   # move from open to now
    out["f_range"] = _log_ratio(c_high, c_low)                    # how wide the bar is
    spread = c_high - c_low
    has_range = spread > 0
    out["f_close_loc"] = ((c_close - c_low) / spread).where(has_range, 0.5)  # 1 = closing at the high
    out["f_upper_wick"] = ((c_high - np.maximum(c_open, c_close)) / spread).where(has_range, 0.0)
    out["f_lower_wick"] = ((np.minimum(c_open, c_close) - c_low) / spread).where(has_range, 0.0)
    average_volume = g.roll(volume, w["vol_avg"], "mean")
    out["f_volume_ratio"] = np.log((c_vol + 1) / (average_volume + 1))   # unusual volume today?

    # Momentum: return from k bars ago up to the current price
    for k in w["mom"]:
        out[f"f_mom_{k}"] = _log_ratio(c_close, g.shift(close, k))

    # Volatility and trading range of completed bars
    bar_return = _log_ratio(close, prev_close)
    for k in w["rv"]:
        out[f"f_rv_{k}"] = g.roll(bar_return, k, "std")
    out["f_atr"] = g.roll(_log_ratio(high, low), w["atr"], "mean")

    # RSI expressed between 0 and 1 (0.7 = 70)
    gains = g.roll(bar_return.clip(lower=0), w["rsi"], "mean")
    losses = g.roll((-bar_return).clip(lower=0), w["rsi"], "mean")
    out["f_rsi"] = (gains / (gains + losses)).where((gains + losses) > 0, 0.5)

    # Distance from moving averages and from recent highs/lows
    for k in w["ma"]:
        out[f"f_dist_ma_{k}"] = _log_ratio(c_close, g.roll(close, k, "mean"))
    for k in w["hilo"]:
        out[f"f_dist_high_{k}"] = _log_ratio(c_close, g.roll(high, k, "max"))
        out[f"f_dist_low_{k}"] = _log_ratio(c_close, g.roll(low, k, "min"))

    # Extreme moves ("lottery" behavior that matters a lot for penny stocks)
    out["f_max_ret"] = g.roll(bar_return, w["extreme"], "max")
    out["f_min_ret"] = g.roll(bar_return, w["extreme"], "min")
    out["f_max_abs_ret_5"] = g.roll(bar_return.abs(), 5, "max")
    out["f_skew"] = g.roll(bar_return, w["skew"], "skew")

    # Volume trend, liquidity and price level
    short, long = w["vol_trend"]
    out["f_volume_trend"] = np.log(g.roll(volume, short, "mean") + 1) - np.log(g.roll(volume, long, "mean") + 1)
    out["f_log_dollar_volume"] = np.log1p(g.roll(frame["dollar_volume"], w["liquidity"], "mean"))
    out["f_log_price"] = np.log(frame["price_level"].clip(lower=1e-4))

    # Up/down streak of completed bars: +3 = three up bars in a row
    sign = np.sign(bar_return).fillna(0)
    new_run = (sign != sign.shift(1)) | (g.position == 0)
    run_length = sign.groupby(new_run.cumsum()).cumcount() + 1
    out["f_streak"] = g.shift(run_length * sign)

    features = pd.DataFrame(out, index=frame.index)

    # Generic aliases used by RANKED, so the same rank list works for every timeframe
    features["f_rv_mid"] = features[f"f_rv_{w['rv'][1]}"]
    features["f_mom_short"] = features[f"f_mom_{w['rs'][0]}"]
    features["f_mom_mid"] = features[f"f_mom_{w['rs'][1]}"]
    features["f_mom_long"] = features[f"f_mom_{w['rs'][2]}"]
    features["f_dist_ma_mid"] = features[f"f_dist_ma_{w['ma'][1]}"]
    features["_bar_return"] = bar_return   # helper for beta; not a model input (no f_ prefix)
    return features.replace([np.inf, -np.inf], np.nan)


def market_features(market_rows, timeframe, benchmark="SPY"):
    """Market-wide features from the market ETFs. market_rows holds the
    price_features of SPY/QQQ/IWM plus 'symbol' and 'time'."""
    w = windows_for(timeframe)
    short, mid, long = w["rs"]
    pieces = []
    for symbol, rows in market_rows.groupby("symbol"):
        name = symbol.lower()
        if symbol == benchmark:
            chosen = {"f_ret": "ret", "f_gap": "gap", f"f_mom_{short}": f"mom_{short}", f"f_mom_{mid}": f"mom_{mid}",
                      f"f_mom_{long}": f"mom_{long}", "f_rv_mid": "rv_mid",
                      f"f_dist_ma_{w['ma'][-1]}": f"dist_ma_{w['ma'][-1]}"}
        else:
            chosen = {"f_ret": "ret", f"f_mom_{mid}": f"mom_{mid}"}
        part = rows.set_index("time")[list(chosen)].rename(columns={k: f"f_m_{name}_{v}" for k, v in chosen.items()})
        pieces.append(part)
    market = pd.concat(pieces, axis=1)
    # The benchmark's completed-bar return is only a helper for beta. It does
    # not start with f_, so it never becomes a model input (for the preclose
    # model it contains the final hour of the day, which is not known yet).
    bench_rows = market_rows[market_rows["symbol"] == benchmark].set_index("time")
    market["_bench_bar_return"] = bench_rows["_bar_return"]
    bench = benchmark.lower()
    for other in ("iwm", "qqq"):
        if f"f_m_{other}_mom_{mid}" in market:
            market[f"f_m_{other}_minus_{bench}_{mid}"] = market[f"f_m_{other}_mom_{mid}"] - market[f"f_m_{bench}_mom_{mid}"]
    return market.reset_index()


def relative_features(frame, timeframe, benchmark="SPY"):
    """Relative strength and beta versus the benchmark (SPY). Needs the market
    columns already merged into frame."""
    w = windows_for(timeframe)
    g = _Grouped(frame)
    bench = benchmark.lower()
    out = {}
    for k in w["rs"]:
        out[f"f_rs_{k}"] = frame[f"f_mom_{k}"] - frame[f"f_m_{bench}_mom_{k}"]
    stock, market = frame["_bar_return"], frame["_bench_bar_return"]
    n = w["beta"]
    mean_s, mean_m = g.roll(stock, n, "mean"), g.roll(market, n, "mean")
    covariance = g.roll(stock * market, n, "mean") - mean_s * mean_m
    var_m = g.roll(market * market, n, "mean") - mean_m ** 2
    var_s = g.roll(stock * stock, n, "mean") - mean_s ** 2
    out["f_beta"] = covariance / var_m.where(var_m > 0)
    out["f_corr"] = covariance / np.sqrt((var_m * var_s).where((var_m * var_s) > 0))
    result = pd.DataFrame(out, index=frame.index)
    result["f_rs_mid"] = result[f"f_rs_{w['rs'][1]}"]
    return result.replace([np.inf, -np.inf], np.nan)


def cross_sectional_features(frame):
    """Features comparing each stock with the rest of its universe on the same
    date: percentile ranks plus market breadth (share of stocks that are up)."""
    by_time = frame.groupby("time", sort=False)
    out = {}
    for column in RANKED:
        out["f_x_" + column[2:]] = by_time[column].rank(pct=True)
    out["f_m_breadth"] = by_time["f_ret"].transform(lambda s: (s > 0).mean())
    out["f_m_universe_ret"] = by_time["f_ret"].transform("mean")
    out["f_m_dispersion"] = by_time["f_ret"].transform("std")
    return pd.DataFrame(out, index=frame.index)


def calendar_features(times, timeframe, market_dates):
    """Day of week, turn of month (first/last two trading days), time of day."""
    out = pd.DataFrame(index=times.index)
    minutes = intraday_minutes(timeframe)
    if timeframe == "1day" or minutes:
        out["f_c_dow"] = times.dt.dayofweek.astype("float32")
        dates = pd.Series(sorted(set(pd.to_datetime(market_dates))))    # unique trading days
        month = dates.dt.to_period("M")
        from_start = dates.groupby(month).cumcount()
        from_end = dates.groupby(month).cumcount(ascending=False)
        turn = pd.Series(((from_start < 2) | (from_end < 2)).astype("float32").to_numpy(), index=dates)
        out["f_c_turn_of_month"] = times.dt.normalize().map(turn).astype("float32")
    if timeframe in ("1week", "1month"):
        out["f_c_month"] = times.dt.month.astype("float32")   # e.g. the January effect
    if minutes:
        clock = times.dt.hour * 60 + times.dt.minute
        out["f_c_slot"] = ((clock - 570) / minutes).astype("float32")   # 0 = the 9:30 bar
    return out


def intraday_extras(bars):
    """Extra features for 30-minute bars: where we are inside today's session."""
    g = bars.groupby(["symbol", "date"], sort=False)
    day_open = g["open"].transform("first")
    typical = bars["vwap"].fillna(bars["close"])
    cum_value = (typical * bars["volume"]).groupby([bars["symbol"], bars["date"]], sort=False).cumsum()
    cum_volume = bars["volume"].groupby([bars["symbol"], bars["date"]], sort=False).cumsum()
    vwap_day = (cum_value / cum_volume.where(cum_volume > 0)).fillna(bars["close"])
    out = pd.DataFrame(index=bars.index)
    out["f_ret_since_open"] = _log_ratio(bars["close"], day_open)
    out["f_dist_vwap_day"] = _log_ratio(bars["close"], vwap_day)
    out["f_dist_day_high"] = _log_ratio(bars["close"], g["high"].cummax())
    out["f_dist_day_low"] = _log_ratio(bars["close"], g["low"].cummin())
    return out.replace([np.inf, -np.inf], np.nan)


def feature_columns(frame):
    return [c for c in frame.columns if c.startswith("f_")]
