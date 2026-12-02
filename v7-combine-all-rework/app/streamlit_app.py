"""Stock AI dashboard (CS 175, Group 1).

Start it from the project folder with:
    streamlit run app/streamlit_app.py

Pages
  Today's picks   ranked top-k list from the latest predictions, with filters
  Stock detail    price chart, the model's past predictions, recent headlines
  Model results   out-of-sample metrics and report figures
  Backtest lab    re-run the trading simulation with your own k, costs and score
  About           what the numbers mean

The app only reads files produced by the pipeline (python -m stockai ...).
The "Refresh" button runs the predict command in the background.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stockai.backtest import run_backtest  # noqa: E402
from stockai.config import Paths, load_config, positions_carry_over  # noqa: E402
from stockai.report import RULE_ORDER as RULE_MODELS, _cost_rows  # noqa: E402
from stockai.style import (BENCHMARK_COLORS, GRID, MODEL_LABELS, SCORE_LABELS, TEXT, TEXT_SECONDARY,  # noqa: E402
                           color_for)

st.set_page_config(page_title="Stock AI - CS 175 Group 1", page_icon=":chart_with_upwards_trend:", layout="wide")

SORT_OPTIONS = {
    "P(beat SPY)": "p_beat",
    "P(up)": "p_up",
    "Predicted return": "q50",
    "Combined (average rank of all three)": "combined",
}


# Loading (cached so switching pages is instant)

@st.cache_data(show_spinner=False)
def available_configs():
    """Map run_name -> config file, for every settings file in config/.
    Extra files that share a run (intraday_study.yaml adds timeframes to
    'full') do not replace its main file; see timeframe_settings."""
    runs = {}
    for path in sorted((ROOT / "config").glob("*.yaml"), key=lambda p: (p.stem != "default", p.stem)):
        try:
            runs.setdefault(load_config(path).get("run_name", path.stem), str(path))
        except Exception:
            continue
    return runs


@st.cache_data(show_spinner=False)
def extra_timeframes(run_name):
    """Timeframe settings from every config file of this run (for results of
    side studies such as the intraday bar-size study)."""
    found = {}
    for path in sorted((ROOT / "config").glob("*.yaml")):
        try:
            other = load_config(path)
        except Exception:
            continue
        if other.get("run_name") == run_name:
            for name, settings in other["timeframes"].items():
                found.setdefault(name, settings)
    return found


@st.cache_data(show_spinner=False)
def read_parquet(path, mtime):
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def read_csv(path, mtime):
    return pd.read_csv(path, parse_dates=["time"])


def load_parquet(path):
    path = Path(path)
    return read_parquet(str(path), path.stat().st_mtime) if path.exists() else None


def plot_layout(fig, title=None, height=420, log_y=False):
    fig.update_layout(
        title=title, height=height, template="simple_white", margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        font=dict(family="Segoe UI, system-ui, sans-serif", color=TEXT, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hovermode="x unified",
    )
    # automargin grows the margin to fit long tick labels; powers of ten keep huge log ranges (1e-5 to 1e25) readable.
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2", tickfont=dict(color=TEXT_SECONDARY), automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, linecolor="#c2c2c2", tickfont=dict(color=TEXT_SECONDARY),
                     type="log" if log_y else "linear", automargin=True, exponentformat="power")
    return fig


# Sidebar: which run (full or quick) and which page

runs = available_configs()
if not runs:
    st.error("No settings files found in config/.")
    st.stop()
default_run = "full" if "full" in runs and Paths(load_config(runs["full"])).outputs.exists() else next(iter(runs))
st.sidebar.title("Stock AI")
st.sidebar.caption("CS 175 Group 1: Timothy Nguyen, Jonathan Yen Tran, Pratham Asher")
run = st.sidebar.selectbox("Run", list(runs), index=list(runs).index(default_run),
                           help="'full' is the main experiment; 'quick' is the small test run.")
config_path = runs[run]
config = load_config(config_path)
paths = Paths(config)
page = st.sidebar.radio("Page", ["Today's picks", "Stock detail", "Model results", "Backtest lab", "About"])
st.sidebar.divider()
st.sidebar.caption("Educational project. Predictions are probabilistic and frequently wrong; this is not financial advice.")

timeframes = list(config["timeframes"])
# The run's main timeframes plus those of its side studies (used by the
# result pages, which show every timeframe that has results).
all_timeframes_config = {**config, "timeframes": {**extra_timeframes(run), **config["timeframes"]}}


def universe_options(timeframe):
    return list(config["timeframes"][timeframe]["universes"])


FIGURE_TOPICS = {
    "equity_p_up": "growth of $1 for each model's top picks by P(up) versus SPY",
    "equity_p_beat": "growth of $1 for each model's top picks by P(beat SPY) versus SPY",
    "equity_q50": "growth of $1 for each model's top picks by predicted return versus SPY",
    "auc_by_year": "ROC-AUC of each model in each test year, compared with 0.5 (coin flip)",
    "accuracy_vs_majority": "up/down accuracy per test year compared with always guessing the more common outcome",
    "calibration": "predicted probability versus how often stocks actually went up",
    "return_deciles": "average actual return in each decile of predicted return",
    "importance": "the features LightGBM relied on most",
    "training_curve": "neural network training and validation loss by epoch",
}


def figure_alt(path, label):
    """Accessible description of a report figure, from its file name."""
    for topic, text in FIGURE_TOPICS.items():
        if path.stem.endswith(topic):
            return f"{label}: {text}"
    return f"{label}: {path.stem.replace('_', ' ')}"


# Page: Today's picks

def page_picks():
    st.header("Today's picks")
    c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1.6, 1])
    timeframe = c1.selectbox("Timeframe", timeframes, help="1day: buy at the close, sell at the next close. "
                             "1day_open: buy at the next open, sell at that close. 1week: Monday open to Friday "
                             "close. 1month: the next month's first open to its last close. 30min: the next "
                             "30-minute bar.")
    universe = c2.selectbox("Universe", universe_options(timeframe),
                            help="large / mid / small: ranks 1-500 / 501-1500 / 1501-3000 by dollar volume (above $5). "
                                 "penny: under $5, $500k+ a day. penny_scan: under $5, $50k+ a day and an 8%+ range "
                                 "that day. scan_all: the same scanner at any price.")
    prediction_path = paths.predictions_file(timeframe, universe)
    predictions = read_csv(str(prediction_path), prediction_path.stat().st_mtime) if prediction_path.exists() else None
    models = ["ensemble"] + [m for m in config["models"]["final"]]
    model = c3.selectbox("Model", models, format_func=lambda m: MODEL_LABELS.get(m, m))
    sort_label = c4.selectbox("Rank by", list(SORT_OPTIONS))
    top_k = c5.slider("Top k", 5, 50, 20)

    with st.expander("Filters"):
        f1, f2, f3, f4 = st.columns(4)
        min_price = f1.number_input("Minimum price ($)", 0.0, 1000.0, 0.0, step=0.5)
        min_volume = f2.number_input("Minimum daily $ volume (millions)", 0.0, 10000.0, 0.0, step=0.5)
        ultra = f3.selectbox("Ultra-risky penny stocks", ["Include", "Exclude", "Only these"])
        news_only = f4.checkbox("Only stocks with recent news")

    with st.expander("Refresh data and predictions"):
        st.write("Downloads the newest bars and news from Alpaca, then re-scores every stock. "
                 "Free-plan data is 15 minutes delayed: for the daily models run it after about 16:16 ET "
                 "so today's close is included.")
        skip_download = st.checkbox("Skip the download (re-score existing data only)")
        if st.button("Run predict now", type="primary"):
            command = [sys.executable, "-m", "stockai", "predict", "--config", config_path,
                       "--timeframe", timeframe, "--universe", universe]
            if skip_download:
                command.append("--no-update")
            with st.status("Running the predict command ...", expanded=True) as status:
                process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                log = st.empty()
                lines = []
                for line in process.stdout:
                    lines.append(line.rstrip())
                    log.code("\n".join(lines[-15:]))
                process.wait()
                status.update(label="Finished" if process.returncode == 0 else "Failed (see log)",
                              state="complete" if process.returncode == 0 else "error")
            st.cache_data.clear()
            st.rerun()

    if predictions is None:
        st.info("No predictions yet for this timeframe and universe. Run `python -m stockai train-final` and then "
                "`python -m stockai predict`, or use the refresh button above.")
        return
    info_path = prediction_path.with_suffix(".json")
    if info_path.exists():
        info = json.loads(info_path.read_text())
        st.caption(f"As of **{info['as_of']}** · generated {info['created'][:16]} · {info['instructions']}")

    frame = predictions[predictions["model"] == model].copy()
    frame = frame[(frame["price_level"] >= min_price) & (frame["dollar_volume"] >= min_volume * 1e6)]
    if ultra == "Exclude":
        frame = frame[~frame["is_ultra"]]
    elif ultra == "Only these":
        frame = frame[frame["is_ultra"]]
    if news_only and "news_count" in frame:
        frame = frame[frame["news_count"] > 0]
    if frame.empty:
        st.warning("No stocks pass these filters.")
        return

    sort_key = SORT_OPTIONS[sort_label]
    if sort_key == "combined":
        frame["combined"] = frame[["p_up", "p_beat", "q50"]].rank(pct=True).mean(axis=1)
    frame = frame.sort_values(sort_key, ascending=False).head(top_k).reset_index(drop=True)
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))

    shown = pd.DataFrame({
        "Rank": frame["rank"], "Symbol": frame["symbol"], "Price ($)": frame["price_level"],
        "Today (%)": frame["return_today"] * 100, "P(up)": frame["p_up"], "P(beat SPY)": frame["p_beat"],
        "Predicted (%)": frame["q50_pct"], "Low (10%)": frame["q10_pct"], "High (90%)": frame["q90_pct"],
        "$ volume (M)": frame["dollar_volume"] / 1e6, "Ultra risky": frame["is_ultra"],
    })
    if "news_count" in frame:
        shown["News (36h)"] = frame["news_count"]
        shown["Sentiment"] = frame["news_sentiment"]
    st.dataframe(
        shown, hide_index=True, width="stretch", height=min(38 * (len(shown) + 1), 760),
        alt=f"Top {len(shown)} {universe} stocks for the {timeframe} timeframe, ranked by {sort_label}",
        column_config={
            "P(up)": st.column_config.ProgressColumn("P(up)", min_value=0.0, max_value=1.0, format="%.3f"),
            "P(beat SPY)": st.column_config.ProgressColumn("P(beat SPY)", min_value=0.0, max_value=1.0, format="%.3f"),
            "Price ($)": st.column_config.NumberColumn(format="%.2f"),
            "Today (%)": st.column_config.NumberColumn(format="%+.2f"),
            "Predicted (%)": st.column_config.NumberColumn(format="%+.2f", help="Median predicted return of the trade"),
            "Low (10%)": st.column_config.NumberColumn(format="%+.2f", help="10th percentile: 1 in 10 trades does worse"),
            "High (90%)": st.column_config.NumberColumn(format="%+.2f", help="90th percentile: 1 in 10 trades does better"),
            "$ volume (M)": st.column_config.NumberColumn(format="%.1f"),
            "Sentiment": st.column_config.NumberColumn(format="%+.2f", help="Average VADER score of recent headlines (-1..+1)"),
        },
    )

    # Predicted return with its likely range, one row per pick
    chart = frame.iloc[::-1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=chart["q50_pct"], y=chart["symbol"], mode="markers", marker=dict(size=10, color=color_for("ensemble")),
        error_x=dict(type="data", symmetric=False, array=chart["q90_pct"] - chart["q50_pct"],
                     arrayminus=chart["q50_pct"] - chart["q10_pct"], color="#9dc8f7", thickness=2, width=0),
        name="Median prediction", hovertemplate="%{y}: %{x:+.2f}%<extra></extra>"))
    fig.add_vline(x=0, line_color="#c2c2c2")
    plot_layout(fig, "Predicted return and 10%-90% range (%)", height=max(300, 26 * len(chart) + 80))
    fig.update_layout(hovermode="closest", showlegend=False)
    st.plotly_chart(fig, width="stretch",
                    alt="Median predicted return of each pick with its 10%-90% likely range; zero line for reference")


# Page: Stock detail

def page_detail():
    st.header("Stock detail")
    c1, c2 = st.columns([1, 2])
    universe = c1.selectbox("Universe (for past predictions)", universe_options("1day"))
    prediction_path = paths.predictions_file("1day", universe)
    options = []
    if prediction_path.exists():
        latest = read_csv(str(prediction_path), prediction_path.stat().st_mtime)
        options = latest[latest["model"] == "ensemble"].sort_values("p_beat", ascending=False)["symbol"].tolist()
    typed = c2.text_input("Symbol", value=options[0] if options else "AAPL").strip().upper()
    if not typed:
        return

    daily = load_parquet(paths.daily_adj)
    if daily is None:
        st.info("No daily bars downloaded yet.")
        return
    bars = daily[daily["symbol"] == typed].tail(180)
    if bars.empty:
        st.warning(f"No data for {typed}.")
        return
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=bars["date"], open=bars["open"], high=bars["high"], low=bars["low"],
                                 close=bars["close"], name=typed, increasing_line_color="#257de0",
                                 decreasing_line_color="#ec4647"))
    for window, color in ((20, "#f47230"), (50, "#00b894")):
        fig.add_trace(go.Scatter(x=bars["date"], y=bars["close"].rolling(window).mean(), name=f"{window}-day average",
                                 line=dict(color=color, width=2)))
    plot_layout(fig, f"{typed}: last 180 trading days (split/dividend adjusted)", height=460)
    fig.update_layout(xaxis_rangeslider_visible=False)
    change = bars["close"].iloc[-1] / bars["close"].iloc[0] - 1
    st.plotly_chart(fig, width="stretch",
                    alt=f"{typed} daily prices over the last 180 trading days, {change:+.0%} overall, "
                        "with 20- and 50-day moving averages")

    # Past out-of-sample predictions for this stock
    history = load_parquet(paths.walkforward_dir("1day", universe) / "predictions_ensemble.parquet")
    if history is not None:
        mine = history[history["symbol"] == typed].sort_values("time")
        if len(mine):
            hits = ((mine["p_up"] >= 0.5) == (mine["y_up"] == 1)).mean()
            st.subheader("Past out-of-sample predictions (walk-forward, ensemble)")
            m1, m2, m3 = st.columns(3)
            m1.metric("Predictions", f"{len(mine):,}")
            m2.metric("Up/down accuracy", f"{hits:.1%}")
            m3.metric("Majority-guess accuracy", f"{max(mine['y_up'].mean(), 1 - mine['y_up'].mean()):.1%}")
            recent = mine.tail(15)[["time", "p_up", "p_beat", "q50", "ret", "ret_spy"]].copy()
            recent["predicted %"] = np.expm1(recent.pop("q50")) * 100
            recent["actual %"] = np.expm1(recent.pop("ret")) * 100
            recent["SPY %"] = np.expm1(recent.pop("ret_spy")) * 100
            st.dataframe(recent.iloc[::-1], hide_index=True, width="stretch",
                         alt=f"{typed}: the model's last 15 predictions next to the actual and SPY returns",
                         column_config={c: st.column_config.NumberColumn(format="%+.2f") for c in ("predicted %", "actual %", "SPY %")})
        else:
            st.caption(f"{typed} was not in the {universe} universe during the walk-forward test years.")

    if paths.news_scored.exists():
        from stockai.news import latest_headlines
        news = latest_headlines(paths, [typed], hours=24 * 7, per_symbol=12)
        st.subheader("Recent headlines")
        if news.empty:
            st.caption("No headlines in the last 7 days.")
        else:
            st.dataframe(news.drop(columns=["symbol"]), hide_index=True, width="stretch",
                         alt=f"Headlines about {typed} from the last 7 days with their sentiment scores",
                         column_config={"url": st.column_config.LinkColumn("link"),
                                        "sentiment": st.column_config.NumberColumn(format="%+.2f")})


# Page: Model results

def page_results():
    st.header("Model results (out-of-sample)")
    holdout = st.toggle("Show the 2026 final holdout instead of walk-forward", value=False)
    root = paths.outputs / ("holdout" if holdout else "walkforward")
    folders = sorted(root.glob("*/*/summary.csv"))
    if not folders:
        st.info("No evaluation results yet. Run `python -m stockai evaluate`.")
        return
    choices = [f"{p.parent.parent.name} / {p.parent.name}" for p in folders]
    choice = st.selectbox("Timeframe / universe", choices)
    folder = folders[choices.index(choice)].parent
    summary = pd.read_csv(folder / "summary.csv")

    columns = {"model": "Model", "up.accuracy": "Accuracy (up)", "up.majority_accuracy": "Majority guess",
               "up.roc_auc": "AUC (up)", "beat.roc_auc": "AUC (beat SPY)",
               "ranking.q50.ic_vs_return.ic_mean": "IC (pred. return)", "ranking.p_up.ic_vs_return.ic_mean": "IC (P(up))",
               "return.coverage_10_90": "Range coverage", "up.brier": "Brier (up)"}
    slice_name = st.radio("Rows", sorted(summary["slice"].unique(), key=lambda s: (s != "all", s)), horizontal=True)
    table = summary[summary["slice"] == slice_name]
    if slice_name.startswith("backtest"):
        columns = {"model": "Model", "strategy_net.annualized_return": "CAGR (net)",
                   "strategy_gross.annualized_return": "CAGR (gross)", "strategy_net.sharpe": "Sharpe (net)",
                   "strategy_net.max_drawdown": "Max drawdown", "spy.annualized_return": "SPY CAGR",
                   "equal_weight.annualized_return": "Equal-weight CAGR", "skill_vs_equal_weight.t_stat": "Skill t-stat"}
    shown = table[[c for c in columns if c in table]].rename(columns=columns)
    shown["Model"] = shown["Model"].map(lambda m: MODEL_LABELS.get(m, m))
    st.dataframe(shown, hide_index=True, width="stretch",
                 alt=f"Out-of-sample results of every model for {choice}, rows: {slice_name}",
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in shown.columns if c != "Model"})
    st.caption("AUC 0.5 = coin flip. IC = average daily rank correlation between the score and the realized return. "
               "Range coverage should be close to 0.80 (share of actual returns inside the predicted 10%-90% range).")

    # Growth of $1, from the equity curves saved during evaluation (the same ones the report figures use).
    curves_path = folder / "equity_curves.parquet"
    if curves_path.exists():
        st.subheader("Growth of $1 (top-k backtest)")
        c1, c2 = st.columns([1, 2])
        score = c1.selectbox("Rank by", list(SCORE_LABELS), index=list(SCORE_LABELS).index("p_beat"),
                             format_func=lambda s: SCORE_LABELS[s], key="results_score")
        with c2:
            view = cost_view_control("results_view")
        saved = load_parquet(curves_path)
        curves, benchmark = {}, None
        for model in [m for m in MODEL_LABELS if m in set(saved["model"])]:
            # Rule baselines always rank by their own signal, stored under p_up.
            part = saved[(saved["model"] == model) & (saved["score"] == ("p_up" if model in RULE_MODELS else score))]
            if not part.empty:
                curves[model] = part.sort_values("time")
                benchmark = curves[model] if benchmark is None else benchmark
        equity_chart(curves, benchmark, view, f"top {config['evaluation']['backtest_top_k']} picks of every model, {choice}")

        # Cost sweep and breakeven for every model at the chosen score.
        costs = _cost_rows(summary, list(MODEL_LABELS)).reset_index()
        costs = costs[(costs["score"] == score) | (costs["model"].isin(RULE_MODELS) & (costs["score"] == "p_up"))]
        if not costs.empty:
            costs = costs.drop(columns=["timeframe", "universe", "score"])
            costs["model"] = costs["model"].map(lambda m: MODEL_LABELS.get(m, m))
            st.dataframe(costs.rename(columns={"model": "Model"}), hide_index=True, width="stretch",
                         alt=f"Returns before and after trading costs, at several cost levels, and the breakeven cost "
                             f"of every model for {choice}",
                         column_config={c: st.column_config.NumberColumn(format="%.3f") for c in costs.columns
                                        if c != "model"})
            st.caption("CAGR = compound return per year. 'Net @N bp' replays the same picks at N basis points per side "
                       "(100 bp = 1%). Breakeven = the cost per side at which profit falls to zero (or to SPY's return); "
                       "empty means the strategy loses money even without costs.")

    report_dir = paths.outputs / ("report_holdout" if holdout else "report")
    shareable = report_dir / "results.html"
    if shareable.exists():
        st.download_button("Download shareable results page", shareable.read_bytes(), file_name="stockai_results.html",
                           mime="text/html", icon=":material/download:",
                           help="One interactive page with every timeframe and universe. It opens offline in any "
                                "browser, so teammates can view it without Python.")
    tf, uni = folder.parent.name, folder.name
    # Exact names, so "1day_large" does not also pick up the "1day_large_to_penny" figures. The equity PNGs are
    # skipped because the interactive chart above replaces them.
    images = [report_dir / f"{tf}_{uni}_{topic}.png" for topic in FIGURE_TOPICS
              if not topic.startswith("equity") and (report_dir / f"{tf}_{uni}_{topic}.png").exists()]
    if images:
        st.subheader("Figures")
        for left, right in zip(images[::2], images[1::2] + [None]):
            c1, c2 = st.columns(2)
            c1.image(str(left), width="stretch", alt=figure_alt(left, choice))
            if right is not None:
                c2.image(str(right), width="stretch", alt=figure_alt(right, choice))
    else:
        st.caption("Run `python -m stockai report` to create the figures.")

    sentiment = paths.outputs / "sentiment" / "sentiment_summary.json"
    if sentiment.exists():
        with st.expander("News sentiment study"):
            st.json(json.loads(sentiment.read_text()), expanded=False)


# Growth-of-$1 chart shared by Model results and the Backtest lab

def cost_view_control(key):
    """After costs / Before costs / Both toggle. Gross and net lines can be dozens of powers of ten apart
    (bid-ask bounce on penny stocks), so by default only one of them is drawn."""
    view = st.segmented_control("Returns", ["After costs", "Before costs", "Both"], default="After costs", key=key,
                                help="After costs is what a trader would keep. Before costs shows the raw signal "
                                     "of the model, before paying spreads and commissions.")
    return view or "After costs"


def equity_chart(curves, benchmark, view, description):
    """Plot growth of $1 for each model (curves: model -> per-period returns with 'time', 'net', 'gross')
    plus SPY and the equal-weight basket from `benchmark`."""
    lines = {"After costs": [("net", "", 2, 1.0)], "Before costs": [("gross", "", 2, 1.0)],
             # Both: thick line after costs, thin faded line in the same color before costs.
             "Both": [("net", "", 2, 1.0), ("gross", " (before costs)", 1, 0.5)]}[view]
    fig = go.Figure()
    for model, periods in curves.items():
        dash = "dash" if model in ("momentum", "reversal", "random") else "solid"
        for column, suffix, width, opacity in lines:
            fig.add_trace(go.Scatter(x=periods["time"], y=growth(periods[column]), opacity=opacity,
                                     name=MODEL_LABELS.get(model, model) + suffix, legendgroup=model,
                                     line=dict(color=color_for(model), width=width, dash=dash)))
    if benchmark is not None:
        for column, label, dash in (("spy", "SPY", "solid"), ("equal_weight", "Equal weight (before costs)", "dot")):
            fig.add_trace(go.Scatter(x=benchmark["time"], y=growth(benchmark[column]), name=label,
                                     line=dict(color=BENCHMARK_COLORS[column], width=1.6, dash=dash)))
    title = {"After costs": "Growth of $1 after costs, log scale", "Before costs": "Growth of $1 before costs, log scale",
             "Both": "Growth of $1 after costs (thick) and before costs (thin), log scale"}[view]
    plot_layout(fig, title, height=480, log_y=True)
    st.plotly_chart(fig, width="stretch",
                    alt=f"Growth of $1, {view.lower()}, for the {description}, versus SPY and an equal-weight basket")


def growth(returns):
    """Compound per-period returns into the value of $1 (a -100% period is capped so the log stays finite)."""
    return np.exp(np.log1p(returns.clip(lower=-0.999)).cumsum())


# Page: Backtest lab

def page_backtest():
    st.header("Backtest lab")
    st.caption("Replays the out-of-sample walk-forward predictions as a trading strategy: each period buy the top k "
               "stocks by the chosen score, sell at the exit, pay the cost on both sides. For the close-to-close 1day "
               "timeframe, stocks that stay in the top k are kept, so only the replaced ones pay costs.")
    folders = sorted((paths.outputs / "walkforward").glob("*/*/summary.csv"))
    if not folders:
        st.info("No evaluation results yet. Run `python -m stockai evaluate`.")
        return
    choices = [f"{p.parent.parent.name} / {p.parent.name}" for p in folders]
    c1, c2, c3 = st.columns([1.4, 2, 1.2])
    choice = c1.selectbox("Timeframe / universe", choices)
    folder = folders[choices.index(choice)].parent
    timeframe, universe = folder.parent.name, folder.name
    available = [p.stem.replace("predictions_", "") for p in sorted(folder.glob("predictions_*.parquet"))]
    default = [m for m in ("ensemble", "lgbm", "momentum") if m in available] or available[:1]
    models = c2.multiselect("Models", available, default=default, format_func=lambda m: MODEL_LABELS.get(m, m))
    score = c3.selectbox("Rank by", list(SCORE_LABELS), format_func=lambda s: SCORE_LABELS[s])
    d1, d2, d3 = st.columns(3)
    k = d1.slider("Top k", 1, 50, config["evaluation"]["backtest_top_k"])
    default_cost = float(config["evaluation"]["cost_bps_per_side"].get(universe.split("_to_")[-1], 10))
    cost = d2.number_input("Cost per side (basis points)", 0.0, 500.0, default_cost, step=5.0,
                           help="5 bps = 0.05%. Penny stocks have wide spreads; 50+ bps is realistic.")
    slice_choice = d3.selectbox("Stocks", ["All", "Ultra-risky only", "Progress-report 100 only"])
    view = cost_view_control("lab_view")
    if not models:
        return

    periods_per_year = all_timeframes_config["timeframes"][timeframe]["periods_per_year"]
    curves, rows, benchmark = {}, [], None
    for model in models:
        predictions = load_parquet(folder / f"predictions_{model}.parquet")
        if slice_choice == "Ultra-risky only":
            predictions = predictions[predictions["is_ultra"]]
        elif slice_choice == "Progress-report 100 only":
            predictions = predictions[predictions["is_legacy"]]
        model_score = "p_up" if model in ("momentum", "reversal", "random") else score
        periods, stats = run_backtest(predictions, model_score, k, cost, periods_per_year, bootstrap_samples=500,
                                      carry_over=positions_carry_over(all_timeframes_config, timeframe))
        if periods.empty:
            continue
        benchmark = periods
        curves[model] = periods
        rows.append({"Model": MODEL_LABELS.get(model, model), **{f"{k_} (net)": v for k_, v in stats["strategy_net"].items()
                                                               if k_ in ("total_return", "annualized_return", "sharpe", "max_drawdown")},
                     "Gross CAGR": stats["strategy_gross"].get("annualized_return"),
                     "Turnover": stats["settings"]["average_turnover"],
                     "Breakeven cost (bp)": stats["breakeven"]["zero_bps"],
                     "Skill t-stat": stats["skill_vs_equal_weight"].get("t_stat")})
    equity_chart(curves, benchmark, view, f"top {k} picks of each selected model, {choice}")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     alt="Backtest statistics for each selected model: returns after costs, Sharpe ratio, drawdown, "
                         "returns before costs, turnover and selection skill",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in pd.DataFrame(rows).columns if c != "Model"})
        st.caption("Skill t-stat compares the picks with the average candidate before costs; above about 2 is unlikely "
                   "to be luck. Gross minus net shows how much trading costs take. Breakeven cost is the cost per side "
                   "at which the strategy's profit drops to zero (empty: it loses money even without costs).")


# Page: About

def page_about():
    st.header("About this project")
    st.markdown("""
**Goal.** Rank stocks by how likely they are to go up (and to beat SPY) over the next period, predict the
size of the move with a likely range, and test honestly whether a top-k list would have made money.

**Outputs for every stock**
- **P(up)**: probability the trade return is positive.
- **P(beat SPY)**: probability it does better than SPY over the same holding window (relative strength).
- **Predicted %**: median predicted return, with a 10%-90% range: 8 out of 10 outcomes should land inside it.

**Timeframes**
- **1day**: features use today's close; buy at the close, sell at the next close (same label as the progress report).
- **1day_open**: same features; buy at the next morning's open, sell at that day's close (fully realistic).
- **1week**: buy Monday's open, sell Friday's close.
- **1month**: buy the first open of next month, sell its last close.
- **30min**: buy the next 30-minute bar's open, sell its close. A side study repeats this with every bar size that
  divides the trading day (5, 15, 65, 78, 130, 195 minutes).

**Stock universes** (decided point-in-time, using only data available before each day)
- **large / mid / small**: price at least $5, ranked by 60-day average dollar volume (a stand-in for market cap):
  ranks 1-500, 501-1500 and 1501-3000.
- **penny**: $0.05-$5 stocks; **ultra**: the riskiest of them; **legacy100**: the 100 stocks from the progress report.
- **penny_scan**: the "big mover" scanner: $0.05-$5, at least $50k traded per day, and a day range
  (high - low) / low of at least 8%. **scan_all** is the same scanner without the price cap.

**Trading costs**: every backtest pays a cost per side (10 bp for large caps up to 100 bp for scanner stocks).
Charts can show returns after costs, before costs, or both. The breakeven cost is the cost per side at which the
strategy's profit falls to zero.

**Models**: logistic/ridge regression, LightGBM, a multi-task feed-forward network, a GRU (LSTM/RNN optional),
an ensemble average, and rule baselines (momentum, reversal, random).

**Evaluation**: walk-forward by year (train on the past, test on the next year), with 2026 held out as a final
test. See `docs/HOW_IT_WORKS.md` for the details.
""")


{"Today's picks": page_picks, "Stock detail": page_detail, "Model results": page_results,
 "Backtest lab": page_backtest, "About": page_about}[page]()
