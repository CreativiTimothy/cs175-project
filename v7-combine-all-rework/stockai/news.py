"""News sentiment (milestone 3b).

Data limitation: on the free plan Alpaca only returns news published since
2026-04-29, about 1,500 articles per trading day. That is far too short to
train the 2016-2025 walk-forward models, so sentiment is studied separately:

  1. Score every headline (+ summary) with VADER, a rule-based sentiment
     model: a dictionary of words with positive/negative weights plus rules for
     negation ("not good"), intensifiers ("very") and punctuation. It outputs
     a "compound" score from -1 (very negative) to +1 (very positive).
  2. Attach articles to the trading decision they could influence: an article
     counts for day d if it was published after 16:00 on the previous trading
     day and by 16:00 on day d (the daily model's decision time).
  3. Questions answered for the report:
       a. Do stocks with news behave differently from stocks without news?
       b. Does more positive sentiment come before higher next-day returns? (IC)
       c. Does adding news features to LightGBM improve out-of-sample results
          over the same period?
The GUI also shows each pick's recent headlines and sentiment.
"""

import json

import numpy as np
import pandas as pd

from stockai.config import Paths
from stockai.metrics import classification_metrics, rank_ic

NEWS_FEATURES = ["f_n_count", "f_n_sent_mean", "f_n_sent_max", "f_n_sent_min", "f_n_positive_share"]


def score_news(paths, config):
    """Add a VADER sentiment score to every article (cached on disk)."""
    if not paths.news.exists():
        raise FileNotFoundError("No news downloaded. Run: python -m stockai download")
    news = pd.read_parquet(paths.news)
    if paths.news_scored.exists():
        scored = pd.read_parquet(paths.news_scored)
        news = news[~news["id"].isin(set(scored["id"]))]
    else:
        scored = None
    if len(news):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        analyzer = SentimentIntensityAnalyzer()
        text = (news["headline"].fillna("") + ". " + news["summary"].fillna("")).str.slice(0, 1000)
        news = news.assign(sentiment=[analyzer.polarity_scores(t)["compound"] for t in text])
        news = news[["id", "created_at", "headline", "url", "source", "symbols", "sentiment"]]
        scored = news if scored is None else pd.concat([scored, news], ignore_index=True)
        scored.to_parquet(paths.news_scored, index=False)
    return scored


def articles_by_symbol(scored):
    """One row per (article, symbol) with Eastern-time timestamps."""
    rows = scored.assign(symbol=scored["symbols"].str.split(",")).explode("symbol")
    rows = rows[rows["symbol"].notna() & (rows["symbol"] != "")]
    rows["time_et"] = pd.to_datetime(rows["created_at"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    return rows


def daily_news_features(scored, trading_dates, cutoff="15:00"):
    """News features per (symbol, decision date)."""
    rows = articles_by_symbol(scored)
    hours, minutes = map(int, cutoff.split(":"))
    dates = np.array(sorted(pd.to_datetime(pd.Series(trading_dates)).unique()), dtype="datetime64[ns]")
    deadlines = dates + np.timedelta64(hours * 60 + minutes, "m")
    # The first decision deadline at or after the article's time.
    position = np.searchsorted(deadlines, rows["time_et"].to_numpy(dtype="datetime64[ns]"), side="left")
    valid = position < len(dates)
    rows = rows[valid]
    rows["date"] = dates[position[valid]]
    grouped = rows.groupby(["symbol", "date"])["sentiment"]
    features = pd.DataFrame({
        "f_n_count": grouped.size(),
        "f_n_sent_mean": grouped.mean(),
        "f_n_sent_max": grouped.max(),
        "f_n_sent_min": grouped.min(),
        "f_n_positive_share": grouped.apply(lambda s: (s > 0.05).mean()),
    }).reset_index()
    return features


def latest_headlines(paths, symbols, hours=36, per_symbol=5):
    """Most recent headlines for the given symbols (for the GUI)."""
    if not paths.news_scored.exists():
        return pd.DataFrame(columns=["symbol", "time_et", "headline", "sentiment", "url", "source"])
    scored = pd.read_parquet(paths.news_scored)
    recent = scored[pd.to_datetime(scored["created_at"], utc=True) >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)]
    rows = articles_by_symbol(recent)
    rows = rows[rows["symbol"].isin(set(symbols))].sort_values("time_et", ascending=False)
    return rows.groupby("symbol").head(per_symbol)[["symbol", "time_et", "headline", "sentiment", "url", "source"]]


def _bucket(sentiment):
    bins = [-1.01, -0.5, -0.05, 0.05, 0.5, 1.01]
    labels = ["very negative", "negative", "neutral", "positive", "very positive"]
    return pd.cut(sentiment, bins=bins, labels=labels)


def _news_model_comparison(table, base_features, config):
    """Train LightGBM on the first 60% of news-period dates, test on the rest,
    with and without the news features."""
    from stockai.models.lgbm import LightGBMModel
    from stockai.models.base import OUTPUTS

    dates = np.array(sorted(table["time"].unique()))
    if len(dates) < 40:
        return {"note": "not enough news-period dates for a model comparison"}
    split = dates[int(len(dates) * 0.6)]
    valid_start = dates[int(len(dates) * 0.5)]
    train = np.flatnonzero(table["time"].to_numpy() < valid_start)
    valid = np.flatnonzero((table["time"].to_numpy() >= valid_start) & (table["time"].to_numpy() < split))
    test = np.flatnonzero(table["time"].to_numpy() > split)
    settings = dict(config["models"]["lgbm"], max_rounds=400)
    results = {"train_dates": f"{dates[0]} .. {valid_start}", "test_dates": f"{split} .. {dates[-1]}",
               "test_rows": int(len(test))}
    for label, features in (("without_news", base_features), ("with_news", base_features + NEWS_FEATURES)):
        model = LightGBMModel(settings, features, config["models"]["seed"]).fit(table, train, valid)
        predicted = model.predict(table, test)
        frame = table.iloc[test][["time", "ret", "excess", "y_up", "y_beat"]].reset_index(drop=True)
        frame = pd.concat([frame, predicted[OUTPUTS]], axis=1)
        results[label] = {
            "auc_up": classification_metrics(frame["y_up"].to_numpy(float), frame["p_up"].to_numpy(float)).get("roc_auc"),
            "auc_beat": classification_metrics(frame["y_beat"].to_numpy(float), frame["p_beat"].to_numpy(float)).get("roc_auc"),
            "ic_q50": rank_ic(frame, "q50", "ret").get("ic_mean"),
        }
        if label == "with_news":
            importance = model.importance()
            results["news_feature_importance_share"] = float(
                importance.loc[importance["feature"].isin(NEWS_FEATURES), "total"].sum() / importance["total"].sum())
    return results


def run_sentiment_study(config):
    paths = Paths(config)
    out_dir = paths.outputs / "sentiment"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Scoring news sentiment with VADER ...")
    scored = score_news(paths, config)
    print(f"  {len(scored):,} articles, {scored['created_at'].min()} to {scored['created_at'].max()}")
    # The daily "close" model decides at 16:00, so news up to 16:00 can be used.
    cutoff = "16:00"

    summary = {"articles": int(len(scored)), "first_article": str(scored["created_at"].min()),
               "last_article": str(scored["created_at"].max())}
    for universe in config["timeframes"]["1day"]["universes"]:
        path = paths.dataset("1day", universe)
        if not path.exists():
            continue
        table = pd.read_parquet(path)
        news_start = pd.Timestamp(scored["created_at"].min()).tz_convert("America/New_York").tz_localize(None).normalize()
        table = table[table["time"] > news_start].reset_index(drop=True)
        if table.empty:
            continue
        features = daily_news_features(scored, table["time"].unique(), cutoff)
        table = table.merge(features, left_on=["symbol", "time"], right_on=["symbol", "date"], how="left")
        table = table.drop(columns=["date_y"]).rename(columns={"date_x": "date"})
        table["f_n_count"] = table["f_n_count"].fillna(0)
        has_news = table["f_n_count"] > 0

        result = {"rows": int(len(table)), "dates": int(table["time"].nunique()),
                  "share_with_news": float(has_news.mean())}
        result["with_vs_without_news"] = {
            name: {"rows": int(part.shape[0]), "mean_return": float(part["ret"].mean()),
                   "up_rate": float(part["y_up"].mean()), "beat_rate": float(part["y_beat"].mean()),
                   "mean_abs_return": float(part["ret"].abs().mean())}
            for name, part in (("with_news", table[has_news]), ("without_news", table[~has_news]))
        }
        with_news = table[has_news].copy()
        with_news["bucket"] = _bucket(with_news["f_n_sent_mean"])
        buckets = with_news.groupby("bucket", observed=True).agg(
            rows=("ret", "size"), mean_return=("ret", "mean"), up_rate=("y_up", "mean"), beat_rate=("y_beat", "mean"))
        result["by_sentiment_bucket"] = buckets.reset_index().assign(bucket=lambda d: d["bucket"].astype(str)).to_dict("records")
        result["ic_sentiment_vs_return"] = rank_ic(with_news, "f_n_sent_mean", "ret")
        result["ic_sentiment_vs_excess"] = rank_ic(with_news, "f_n_sent_mean", "excess")
        result["ic_news_count_vs_abs_return"] = rank_ic(table.assign(abs_ret=table["ret"].abs()), "f_n_count", "abs_ret")

        base_features = [c for c in table.columns if c.startswith("f_") and c not in NEWS_FEATURES]
        labeled = table[table["y_up"].notna()].reset_index(drop=True)
        print(f"  [{universe}] comparing LightGBM with and without news features ...")
        result["model_comparison"] = _news_model_comparison(labeled, base_features, config)
        summary[universe] = result
        buckets.reset_index().to_csv(out_dir / f"{universe}_sentiment_buckets.csv", index=False)
        _print_universe(universe, result)

    (out_dir / "sentiment_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"Saved {out_dir / 'sentiment_summary.json'}")


def _print_universe(universe, result):
    ic = result["ic_sentiment_vs_return"]
    comparison = result["model_comparison"]
    print(f"  [{universe}] {result['share_with_news']:.1%} of stock-days had news; "
          f"sentiment IC {ic.get('ic_mean', float('nan')):+.4f} (t={ic.get('ic_t_stat', float('nan')):.2f})")
    if "with_news" in comparison:
        for label in ("without_news", "with_news"):
            r = comparison[label]
            print(f"    {label:13s} AUC(up) {r['auc_up']:.4f}  AUC(beat) {r['auc_beat']:.4f}  IC(q50) {r['ic_q50']:+.4f}")
