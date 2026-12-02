"""Steps 5 and 6: train the live models, then rank today's stocks.

train-final
    For each timeframe and universe, train the models listed in
    models.final on ALL labeled history (including 2026) and save them under
    models/<run>/<timeframe>/<universe>/<model>/. The walk-forward evaluation
    already measured how well this recipe works out of sample; these are the
    same recipe trained on the most data.

predict
    1. refresh the latest bars and news from Alpaca (download --update)
    2. rebuild the newest rows of the feature table (labels are unknown yet)
    3. score them with every final model and average them into "ensemble"
    4. save outputs/<run>/predictions/<timeframe>_<universe>.csv for the GUI
"""

import json

import numpy as np
import pandas as pd

from stockai.bars import build_snapshot_table, snapshots_from_30min
from stockai.config import Paths, bar_type, decision_mode, preclose_timeframes
from stockai.dataset import build_table
from stockai.features import feature_columns
from stockai.models import BaseModel, make_model

LOOKBACK_DAYS = {"1day": 45, "1week": 200, "1month": 100, "30min": 10}


def run_train_final(config, timeframe=None, universe=None):
    paths = Paths(config)
    for tf in ([timeframe] if timeframe else list(config["timeframes"])):
        for uni in ([universe] if universe else config["timeframes"][tf]["universes"]):
            path = paths.dataset(tf, uni)
            if not path.exists():
                print(f"Missing dataset {tf}/{uni}; run build first.")
                continue
            table = pd.read_parquet(path)
            features = feature_columns(table)
            # Train on everything except the most recent 10% of dates, which are
            # kept for early stopping (same recipe as inside each walk-forward fold).
            evaluation = config["evaluation"]
            all_times = np.array(sorted(table["time"].unique()))
            n_valid = max(int(len(all_times) * evaluation["validation_fraction"]), 5)
            valid_times = all_times[-n_valid:]
            train_times = all_times[:-n_valid - evaluation["embargo_periods"]]
            times = table["time"].to_numpy()
            train_rows = np.flatnonzero(times <= train_times[-1])          # date ranges, see make_folds
            valid_rows = np.flatnonzero(times >= valid_times[0])
            for name in config["models"]["final"]:
                print(f"[{tf}/{uni}] training final {name} on {len(train_rows):,} rows ...")
                model = make_model(name, config, features)
                model.fit(table, train_rows, valid_rows)
                folder = paths.model_dir(tf, uni, name)
                model.save(folder)
                (folder / "info.json").write_text(json.dumps({
                    "model": name, "timeframe": tf, "universe": uni, "train_rows": int(len(train_rows)),
                    "trained_through": str(table["time"].max()), "features": features}, indent=1))


def _refresh_recent_snapshots(paths, config):
    """Recompute 15:00 snapshots for the newest quarter files only (fast)."""
    if not paths.snapshots.exists():
        build_snapshot_table(paths, config)
        return
    settings = config["preclose"]
    recent_files = sorted(paths.bars30_dir.glob("*.parquet"))[-2:]
    bars = pd.concat([pd.read_parquet(p) for p in recent_files], ignore_index=True)
    bars["date"] = bars["time"].dt.normalize()
    bars = bars.sort_values(["symbol", "time"])
    fresh = snapshots_from_30min(bars, settings["snapshot_cutoff"], settings["entry_time"])
    old = pd.read_parquet(paths.snapshots)
    old = old[old["date"] < fresh["date"].min()]
    pd.concat([old, fresh], ignore_index=True).to_parquet(paths.snapshots, index=False)


def _instructions(timeframe, as_of, config):
    kind = bar_type(config, timeframe)
    if kind == "1day":
        decision = decision_mode(config, timeframe)
        if decision == "preclose":
            s = config["preclose"]
            return (f"Uses data through {s['snapshot_cutoff']} ET on {as_of:%a %Y-%m-%d}. "
                    f"Buy near {s['entry_time']} ET that day and sell at the next trading day's close.")
        if decision == "next_open":
            return (f"Uses the close of {as_of:%a %Y-%m-%d}. Buy at the next trading day's open and sell at "
                    "that day's close.")
        return (f"Uses the close of {as_of:%a %Y-%m-%d}. Trained to buy at that close and sell at the next close "
                "(in practice: run just before 16:00 ET, or use these picks for the next session).")
    if kind == "1week":
        return f"Uses the week ending {as_of:%a %Y-%m-%d}. Buy at the next Monday open, sell at that Friday's close."
    if kind == "1month":
        return (f"Uses the month ending {as_of:%a %Y-%m-%d}. Buy at the next month's first open, sell at that "
                "month's last close.")
    return (f"Uses the {kind[:-3]}-minute bar starting {as_of:%Y-%m-%d %H:%M} ET. Buy at the next bar's open, sell at its "
            "close. Free-plan data is 15 minutes delayed, so treat intraday picks as a demonstration.")


def predict_one(config, paths, timeframe, universe):
    model_names = [m for m in config["models"]["final"] if paths.model_dir(timeframe, universe, m).exists()]
    if not model_names:
        print(f"No trained final models for {timeframe}/{universe}; run train-final first.")
        return None
    membership_last = pd.read_parquet(paths.membership, columns=["date"])["date"].max()
    start = membership_last - pd.Timedelta(days=LOOKBACK_DAYS.get(bar_type(config, timeframe), 10))   # intraday: 10
    table = build_table(config, paths, timeframe, universe, start=start, keep_unlabeled=True)
    latest = table["time"].max()
    rows = np.flatnonzero(table["time"].to_numpy() == np.datetime64(latest))
    base = table.iloc[rows][["symbol", "time", "price_level", "f_ret", "f_log_dollar_volume", "is_ultra"]].reset_index(drop=True)
    base["dollar_volume"] = np.expm1(base.pop("f_log_dollar_volume"))
    base["return_today"] = np.expm1(base.pop("f_ret"))

    outputs = []
    for name in model_names:
        model = BaseModel.load(paths.model_dir(timeframe, universe, name))
        predicted = model.predict(table, rows).reset_index(drop=True)
        outputs.append(pd.concat([base, predicted], axis=1).assign(model=name))
    combined = pd.concat(outputs, ignore_index=True)
    averaged = combined.groupby("symbol", sort=False)[["p_up", "p_beat", "q10", "q50", "q90"]].mean().reset_index()
    outputs.append(base.merge(averaged, on="symbol").assign(model="ensemble"))
    result = pd.concat(outputs, ignore_index=True)

    # Expected % moves for display (log return -> percent)
    for q in ("q10", "q50", "q90"):
        result[f"{q}_pct"] = np.expm1(result[q]) * 100

    # Recent news sentiment, if the news step ran
    if paths.news_scored.exists():
        from stockai.news import latest_headlines
        news = latest_headlines(paths, result["symbol"].unique(), hours=36, per_symbol=50)
        stats = news.groupby("symbol")["sentiment"].agg(news_count="size", news_sentiment="mean").reset_index()
        result = result.merge(stats, on="symbol", how="left")
        result["news_count"] = result["news_count"].fillna(0).astype(int)

    out = paths.predictions_file(timeframe, universe)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    info = {"timeframe": timeframe, "universe": universe, "as_of": str(latest), "models": model_names,
            "instructions": _instructions(timeframe, pd.Timestamp(latest), config),
            "created": str(pd.Timestamp.now(tz="America/New_York"))}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1))
    top = result[result["model"] == "ensemble"].sort_values("p_beat", ascending=False).head(10)
    print(f"[{timeframe}/{universe}] as of {latest}: top by P(beat SPY): {', '.join(top['symbol'])}")
    return result


def run_predict(config, timeframe=None, universe=None, update=True):
    paths = Paths(config)
    if update:
        from stockai.download import run_download
        run_download(config, update=True)
        if preclose_timeframes(config):
            _refresh_recent_snapshots(paths, config)
        if paths.news.exists():
            from stockai.news import score_news
            score_news(paths, config)
    for tf in ([timeframe] if timeframe else list(config["timeframes"])):
        for uni in ([universe] if universe else config["timeframes"][tf]["universes"]):
            predict_one(config, paths, tf, uni)
