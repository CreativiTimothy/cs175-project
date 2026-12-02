"""Step 1: download everything the project needs from Alpaca.

Order matters, because later downloads depend on earlier ones:

  1. Asset list            every listed US stock, including delisted ones
  2. Raw daily bars        unadjusted prices for every stock (universe filters
                           must use the price people actually paid that day)
  3. Universe membership   which stocks were large / penny / ... on each date
  4. Adjusted daily bars   only for stocks that were ever in a universe
  5. 30-minute bars        only for those stocks, only for the quarters they
                           were members (keeps the download to minutes, not hours)
  6. News headlines        for the sentiment study

Every step saves its work in small "part" files, so if the download stops you
can run the same command again and it continues where it left off.

`--update` refreshes only the most recent data; the GUI uses it before making
today's predictions.
"""

import bisect
import hashlib
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd

from stockai.alpaca_client import AlpacaClient, default_end_time
from stockai.config import (Paths, bar_type, intraday_minutes, preclose_timeframes, read_symbol_file,
                            uses_minute_archive)
from stockai.universe import compute_membership, mark_stocks

EASTERN = "America/New_York"


def _batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _parallel(client, function, items):
    """Run function(item) for every item on a few threads (the client's
    rate limiter keeps the total request rate legal). Results keep the order
    of `items`; an error in any thread stops the download."""
    items = list(items)
    if client.parallel <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    with ThreadPoolExecutor(max_workers=client.parallel) as pool:
        return list(pool.map(function, items))


def _part_name(index, symbols, extra=""):
    digest = hashlib.md5((",".join(symbols) + extra).encode()).hexdigest()[:10]
    return f"part_{index:05d}_{digest}.parquet"


def _to_eastern_naive(timestamps):
    """UTC timestamps -> exchange-clock (US Eastern) times without a timezone."""
    return timestamps.dt.tz_convert(EASTERN).dt.tz_localize(None)


def _daily_frame(bars):
    """Turn raw API daily bars into our table format with an Eastern 'date'."""
    bars = bars.copy()
    bars["date"] = _to_eastern_naive(bars["timestamp"]).dt.normalize()
    columns = ["symbol", "date", "open", "high", "low", "close", "volume", "vwap", "trades"]
    return bars[columns]


def _intraday_frame(bars, bar_minutes=30):
    """Keep regular-hours bars (for 30-minute bars: start times 9:30 ... 15:30
    Eastern; for 1-minute bars: 9:30 ... 15:59)."""
    columns = ["symbol", "time", "open", "high", "low", "close", "volume", "vwap", "trades"]
    if bars.empty:
        return pd.DataFrame(columns=columns)
    bars = bars.copy()
    bars["time"] = _to_eastern_naive(bars["timestamp"])
    minutes = bars["time"].dt.hour * 60 + bars["time"].dt.minute
    bars = bars[(minutes >= 9 * 60 + 30) & (minutes <= 16 * 60 - bar_minutes)]
    return bars[columns]


def download_assets(client, config, paths):
    print("Downloading asset list ...")
    assets = client.list_assets()
    data = config["data"]
    allowed_status = {"active", "inactive"} if data.get("include_delisted", True) else {"active"}
    assets = assets[assets["status"].isin(allowed_status)]
    assets = mark_stocks(assets[["symbol", "name", "exchange", "status"]], data["exchanges"])
    assets.to_parquet(paths.assets, index=False)
    print(f"  {len(assets):,} assets, {int(assets['is_stock'].sum()):,} look like ordinary stocks")
    return assets


def _symbols_to_download(assets, config):
    data = config["data"]
    extra = set(data["market_symbols"]) | set(read_symbol_file(data["legacy_symbols_file"]))
    stocks = set(assets.loc[assets["is_stock"], "symbol"])
    return sorted(stocks | extra)


def _download_daily(client, symbols, start, end, adjustment, part_dir, batch_size):
    """Download daily bars in batches; each batch is saved as one part file."""
    part_dir.mkdir(parents=True, exist_ok=True)
    batches = list(_batches(symbols, batch_size))
    wanted = [part_dir / _part_name(index, batch, f"{start}{adjustment}") for index, batch in enumerate(batches)]
    todo = [(index, batch) for index, batch in enumerate(batches) if not wanted[index].exists()]
    if len(todo) < len(batches):
        print(f"  {len(batches) - len(todo)} of {len(batches)} batches already downloaded")

    def download(task):
        index, batch = task
        bars = client.get_bars(batch, "1Day", start, end, adjustment=adjustment)
        _daily_frame(bars).to_parquet(wanted[index], index=False)
        print(f"  daily {adjustment}: batch {index + 1}/{len(batches)} done ({len(batch)} symbols)")

    _parallel(client, download, todo)
    frames = [pd.read_parquet(path) for path in wanted]
    return pd.concat(frames, ignore_index=True)


def _merge_and_save(old, new, keys, path):
    combined = pd.concat([old, new], ignore_index=True) if old is not None else new
    combined = combined.drop_duplicates(keys, keep="last").sort_values(keys).reset_index(drop=True)
    combined.to_parquet(path, index=False)
    return combined


def download_daily_raw(client, config, paths, symbols, update=False):
    batch = config["alpaca"]["bar_batch_symbols"]
    end = config["data"].get("end")
    if update and paths.daily_raw.exists():
        old = pd.read_parquet(paths.daily_raw)
        start = old["date"].max() - pd.Timedelta(days=10)
        print(f"Updating raw daily bars from {start.date()} ...")
        new_parts = _parallel(client, lambda chunk: _daily_frame(client.get_bars(chunk, "1Day", start, end, adjustment="raw")),
                              _batches(symbols, batch))
        return _merge_and_save(old, pd.concat(new_parts, ignore_index=True), ["symbol", "date"], paths.daily_raw)

    print(f"Downloading raw daily bars for {len(symbols):,} symbols ...")
    frame = _download_daily(client, symbols, config["data"]["daily_start"], end, "raw", paths.raw / "daily_raw_parts", batch)
    return _merge_and_save(None, frame, ["symbol", "date"], paths.daily_raw)


def download_daily_adjusted(client, config, paths, symbols, update=False):
    """Adjusted daily bars. In update mode we re-download the full history of
    recent universe members, because a new split changes all older adjusted
    prices. Returns (table, symbols whose adjusted history changed)."""
    batch = config["alpaca"]["bar_batch_symbols"]
    start = config["data"]["daily_start"]
    end = config["data"].get("end")
    if update and paths.daily_adj.exists():
        old = pd.read_parquet(paths.daily_adj)
        print(f"Refreshing adjusted daily bars for {len(symbols):,} current members ...")
        parts = _parallel(client, lambda chunk: _daily_frame(client.get_bars(chunk, "1Day", start, end, adjustment="all")),
                          _batches(symbols, batch))
        new = pd.concat(parts, ignore_index=True)
        changed = _symbols_with_new_adjustment(old, new)
        old = old[~old["symbol"].isin(set(new["symbol"]))]
        return _merge_and_save(old, new, ["symbol", "date"], paths.daily_adj), changed

    print(f"Downloading adjusted daily bars for {len(symbols):,} symbols ...")
    frame = _download_daily(client, symbols, start, end, "all", paths.raw / "daily_adj_parts", batch)
    return _merge_and_save(None, frame, ["symbol", "date"], paths.daily_adj), []


def _symbols_with_new_adjustment(old, new):
    """Symbols whose older adjusted closes changed (a split or dividend happened)."""
    merged = old[["symbol", "date", "close"]].merge(new[["symbol", "date", "close"]], on=["symbol", "date"], suffixes=("_old", "_new"))
    ratio = (merged["close_new"] / merged["close_old"]).groupby(merged["symbol"]).median()
    return sorted(ratio[(ratio - 1).abs() > 0.002].index)


def _intraday_universes(config):
    """Universes whose stocks need 30-minute bars: the 30-minute model's
    universes and those of any 'preclose' daily timeframe."""
    names = set()
    for timeframe, settings in config["timeframes"].items():
        if bar_type(config, timeframe) == "30min" or timeframe in preclose_timeframes(config):
            names |= set(settings["universes"])
    return sorted(names)


def _session_window(day):
    """Regular trading hours of one day (9:30-15:59 Eastern) in UTC."""
    local = pd.Timestamp(day).tz_localize(EASTERN)
    return (local + pd.Timedelta(hours=9, minutes=30)).tz_convert("UTC"), \
           (local + pd.Timedelta(hours=15, minutes=59)).tz_convert("UTC")


def _download_days(client, days, symbols_for_day, batch_size, latest_allowed, bar_minutes=30):
    """Intraday bars (30-minute or 1-minute) for a list of days, one
    regular-hours window per request.

    Alpaca builds 30-minute bars from 1-minute bars and its 10,000-bar page
    limit counts the 1-minute bars, so a page only holds ~25 stock-days.
    Asking for the 9:30-16:00 window of one day at a time skips the
    pre-market and after-hours minutes we do not use (about 2.5x fewer
    requests than asking for whole quarters). Because the page limit counts
    1-minute bars either way, 1-minute bars cost the same number of requests
    as 30-minute bars."""
    tasks = []
    for day in days:
        symbols = symbols_for_day(day)
        start, end = _session_window(day)
        if not symbols or start >= latest_allowed:
            continue
        tasks += [(start, min(end, latest_allowed), chunk) for chunk in _batches(symbols, batch_size)]
    timeframe = f"{bar_minutes}Min"
    parts = _parallel(client, lambda t: _intraday_frame(client.get_bars(t[2], timeframe, t[0], t[1], adjustment="all"),
                                                        bar_minutes), tasks)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def download_intraday(client, config, paths, membership, update=False, refresh_symbols=(),
                      universes=None, bar_minutes=30, folder=None, start=None):
    """30-minute bars, saved as one file per quarter (bars_30min/2024Q3.parquet).

    For each day we only request stocks that were universe members around
    that day. Finished quarters are skipped when the command is re-run; the
    newest quarter gets its last week refreshed.

    The same routine fills the 1-minute archive (bar_minutes=1, folder
    bars_1min) for the universes listed under minute_archive in the config."""
    universes = _intraday_universes(config) if universes is None else universes
    folder = folder or paths.bars30_dir
    if not universes:
        return
    # Which stocks are members on which days. A stock is downloaded on day d if
    # it is a member on d or within the following week, so the rolling
    # features (up to 5 days of 30-minute bars) have history when it joins.
    columns = [f"in_{u}" for u in universes if f"in_{u}" in membership.columns]
    rows = membership.loc[membership[columns].any(axis=1), ["symbol", "date"]]
    members_on = rows.groupby("date")["symbol"].agg(set).to_dict()
    member_dates = sorted(members_on)
    market = set(config["data"]["market_symbols"])                  # SPY, QQQ, IWM: always
    all_members = set(rows["symbol"]) | market

    daily = pd.read_parquet(paths.daily_raw, columns=["symbol", "date"], filters=[("symbol", "==", "SPY")])
    first_day = pd.Timestamp(start or config["data"]["intraday_start"])
    trading_days = sorted(daily.loc[daily["date"] >= first_day, "date"])
    today = pd.Timestamp.now(tz=EASTERN).tz_localize(None).normalize()
    if today.dayofweek < 5 and (not trading_days or trading_days[-1] < today):
        trading_days.append(today)                 # today's bars exist before today's daily bar does
    latest_allowed = pd.Timestamp(default_end_time())
    batch_size = config["alpaca"]["bar_batch_symbols"]
    folder.mkdir(parents=True, exist_ok=True)

    def symbols_for_day(day):
        day = pd.Timestamp(day)
        lo = bisect.bisect_left(member_dates, day)
        hi = bisect.bisect_right(member_dates, day + pd.Timedelta(days=7))
        active = set(market)
        for date in member_dates[lo:hi]:
            active |= members_on[date]
        return sorted(active)

    quarters = pd.Series(trading_days).groupby(pd.Series(trading_days).dt.to_period("Q"))
    quarter_list = list(quarters)
    for number, (period, days) in enumerate(quarter_list):
        target = folder / f"{period}.parquet"
        is_recent = number == len(quarter_list) - 1
        if target.exists():
            redo = sorted(set(refresh_symbols) & all_members)
            if redo:
                _replace_symbols_in_quarter(client, target, redo, list(days), batch_size, latest_allowed, bar_minutes)
            if not is_recent:
                continue                                # finished quarter, already on disk
            # Newest quarter: only re-download its last week (new bars since last time).
            old = pd.read_parquet(target)
            keep_before = pd.Timestamp(days.iloc[-1]) - pd.Timedelta(days=7)
            days = [d for d in days if d >= keep_before]
            old = old[old["time"] < keep_before]
        else:
            old = None
        print(f"  {bar_minutes}-minute bars {period}: {len(days)} days, "
              f"~{len(symbols_for_day(pd.Timestamp(list(days)[-1])))} symbols per day")
        frame = _download_days(client, list(days), symbols_for_day, batch_size, latest_allowed, bar_minutes)
        if old is not None:
            frame = pd.concat([old, frame], ignore_index=True)
        tmp = target.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False)
        shutil.move(tmp, target)


def download_minute_archive(client, config, paths, membership, update=False, refresh_symbols=()):
    """1-minute regular-hours bars for the universes under minute_archive.

    Every intraday bar size that divides the 390-minute session (5, 15, 30,
    65, 78, 130, 195 minutes ...) can be built from these bars later (see
    bars.load_intraday), so one download serves all of them. Alpaca's page
    limit counts 1-minute bars anyway, so this costs no more requests than
    downloading 30-minute bars."""
    settings = config.get("minute_archive") or {}
    wanted = set(settings.get("universes", []))
    for timeframe, tf_settings in config["timeframes"].items():      # e.g. a "bars: 5min" timeframe
        if intraday_minutes(bar_type(config, timeframe)) not in (None, 30):
            wanted |= set(tf_settings["universes"])
    universes = sorted(u for u in wanted if f"in_{u}" in membership.columns)
    if not universes:
        print("No minute_archive universes configured; skipping 1-minute bars.")
        return
    print(f"Downloading 1-minute bars for {', '.join(universes)} ...")
    download_intraday(client, config, paths, membership, update=update, refresh_symbols=refresh_symbols,
                      universes=universes, bar_minutes=1, folder=paths.bars1_dir,
                      start=settings.get("start", config["data"]["intraday_start"]))


def _replace_symbols_in_quarter(client, target, symbols, days, batch_size, latest_allowed, bar_minutes=30):
    """Re-download some symbols inside an existing quarter file (after a split)."""
    old = pd.read_parquet(target)
    present = sorted(set(symbols) & set(old["symbol"]))
    if not present:
        return
    print(f"  re-downloading {len(present)} newly split-adjusted symbols in {target.stem}")
    fresh = _download_days(client, days, lambda day: present, batch_size, latest_allowed, bar_minutes)
    pd.concat([old[~old["symbol"].isin(present)], fresh], ignore_index=True).to_parquet(target, index=False)


NEWS_COLUMNS = ["id", "created_at", "headline", "summary", "source", "url", "symbols"]


def _news_window(client, start, end):
    """Every article published in [start, end)."""
    rows = []
    for page in client.iter_news(start, end):
        for article in page:
            rows.append({
                "id": article.get("id"),
                "created_at": article.get("created_at"),
                "headline": article.get("headline") or "",
                "summary": article.get("summary") or "",
                "source": article.get("source") or "",
                "url": article.get("url") or "",
                "symbols": ",".join(article.get("symbols") or []),
            })
    frame = pd.DataFrame(rows, columns=NEWS_COLUMNS)
    frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True)
    return frame


def download_news(client, config, paths):
    """All news since news_start, downloaded as independent one-week windows
    (in parallel). Finished weeks are kept, so re-running only fetches the
    current week."""
    part_dir = paths.raw / "news_weeks"
    part_dir.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC").floor("min")
    start = pd.Timestamp(config["data"]["news_start"], tz="UTC")
    edges = list(pd.date_range(start, now, freq="7D")) + [now]
    windows = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]

    def target(window):
        a, b = window
        suffix = "" if b - a >= pd.Timedelta(days=7) else "_partial"     # the current week is partial
        return part_dir / f"news_{a:%Y%m%d}{suffix}.parquet"

    todo = [w for w in windows if not target(w).exists() or "_partial" in target(w).name]
    print(f"Downloading news since {start.date()}: {len(todo)} of {len(windows)} weeks to fetch ...")

    def download(window):
        frame = _news_window(client, *window)
        frame.to_parquet(target(window), index=False)
        partial = part_dir / f"news_{window[0]:%Y%m%d}_partial.parquet"
        if partial.exists() and partial != target(window):
            partial.unlink()                      # that week is complete now
        print(f"  news week of {window[0].date()}: {len(frame):,} articles")

    _parallel(client, download, todo)
    frames = [pd.read_parquet(target(w)) for w in windows if target(w).exists()]
    if not frames:
        return
    news = pd.concat(frames, ignore_index=True).drop_duplicates("id", keep="last").sort_values("created_at")
    news.to_parquet(paths.news, index=False)
    print(f"  {len(news):,} articles saved")


def run_download(config, update=False, skip_news=False, skip_intraday=False, minutes=False, only_minutes=False):
    """minutes: also download the 1-minute archive (automatic when a
    timeframe uses bars other than 30-minute ones). only_minutes: skip
    everything except the 1-minute archive (uses the saved membership)."""
    if only_minutes:
        paths = Paths(config)
        client = AlpacaClient(feed=config["alpaca"]["feed"], requests_per_minute=config["alpaca"]["requests_per_minute"],
                              parallel=config["alpaca"].get("parallel_requests", 4))
        started = datetime.now()
        membership = pd.read_parquet(paths.membership)
        wanted = (config.get("minute_archive") or {}).get("universes", [])
        if any(f"in_{u}" not in membership.columns for u in wanted):
            # A universe was added to the config after the last download:
            # recompute membership in memory (the saved file is left alone, so
            # a build running at the same time is not disturbed; the next
            # regular download saves the new columns).
            print("Recomputing universe membership for the new universes ...")
            membership = compute_membership(pd.read_parquet(paths.daily_raw), pd.read_parquet(paths.assets), config)
        download_minute_archive(client, config, paths, membership)
        minutes_taken = (datetime.now() - started).total_seconds() / 60
        print(f"1-minute download finished in {minutes_taken:.1f} minutes ({client.request_count:,} API requests).")
        return
    _run_download(config, update, skip_news, skip_intraday, minutes)


def _run_download(config, update, skip_news, skip_intraday, minutes):
    paths = Paths(config)
    paths.make_dirs()
    client = AlpacaClient(feed=config["alpaca"]["feed"], requests_per_minute=config["alpaca"]["requests_per_minute"],
                          parallel=config["alpaca"].get("parallel_requests", 4))
    started = datetime.now()

    assets = download_assets(client, config, paths)
    symbols = _symbols_to_download(assets, config)
    daily_raw = download_daily_raw(client, config, paths, symbols, update=update)

    print("Computing universe membership ...")
    membership = compute_membership(daily_raw, assets, config)
    membership.to_parquet(paths.membership, index=False)
    for column in [c for c in membership.columns if c.startswith("in_")]:
        per_day = membership[membership[column]].groupby("date").size()
        print(f"  {column[3:]:10s} {membership.loc[membership[column], 'symbol'].nunique():6,} distinct symbols, "
              f"{per_day.mean():6.0f} per day on average")

    member_symbols = set(membership["symbol"]) | set(config["data"]["market_symbols"])
    if update:
        recent = membership["date"] >= membership["date"].max() - pd.Timedelta(days=30)
        member_symbols = set(membership.loc[recent, "symbol"]) | set(config["data"]["market_symbols"])
    _, changed = download_daily_adjusted(client, config, paths, sorted(member_symbols), update=update)
    if update:
        # Stocks that are new members since the last full download also need their full history.
        adjusted = pd.read_parquet(paths.daily_adj, columns=["symbol"])
        missing = sorted(set(membership["symbol"]) - set(adjusted["symbol"]))
        if missing:
            download_daily_adjusted(client, config, paths, missing, update=True)

    if not skip_intraday:
        print("Downloading 30-minute bars ...")
        download_intraday(client, config, paths, membership, update=update, refresh_symbols=changed)
        if minutes or uses_minute_archive(config):
            download_minute_archive(client, config, paths, membership, update=update, refresh_symbols=changed)
    if not skip_news:
        download_news(client, config, paths)

    minutes = (datetime.now() - started).total_seconds() / 60
    print(f"Download finished in {minutes:.1f} minutes ({client.request_count:,} API requests).")
