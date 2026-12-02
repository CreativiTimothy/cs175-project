"""Step 4: figures and tables for the final report.

Reads the walk-forward outputs and writes, to outputs/<run>/report/:
  RESULTS.md                  the key numbers for every timeframe/universe/model
  summary_all.csv             every metric in one big table
  results.html                one interactive page to share (pick timeframe/universe, costs on/off)
  <tf>_<universe>_*.png       figures (one set per timeframe/universe):
      equity_<score>          growth of $1, after costs, versus SPY and equal weight
      auc_by_year             ROC-AUC per test year (is the edge stable over time?)
      accuracy_vs_majority    accuracy against the majority-class baseline per year
      calibration             predicted probability versus observed frequency
      return_deciles          actual return for each decile of predicted return
      importance              which features LightGBM relied on
      training_curve          FNN training and validation loss per epoch
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from stockai.config import Paths
from stockai.style import (BENCHMARK_COLORS, MODEL_LABELS, SCORE_LABELS, SEQUENTIAL_BLUE, TEXT_SECONDARY,
                           apply_matplotlib_style, color_for)

LEARNED_ORDER = ["ensemble", "lgbm", "fnn", "logistic", "gru", "lstm", "rnn"]
RULE_ORDER = ["momentum", "reversal", "random"]


def _models_in(folder):
    found = {p.stem.replace("predictions_", "") for p in folder.glob("predictions_*.parquet")}
    return [m for m in LEARNED_ORDER + RULE_ORDER if m in found]


def _growth(returns):
    return np.exp(np.log1p(returns.clip(lower=-0.999)).cumsum())


def equity_figure(curves, score, title, path):
    """Growth of $1 (log scale) for every model, plus benchmarks.

    Thick lines are after trading costs. The thin, faded line in the same
    color is the same learned model before costs, so the gap between the two
    shows how much the costs take away."""
    fig, ax = plt.subplots(figsize=(9, 5.4))
    benchmark = None
    for model in LEARNED_ORDER + RULE_ORDER:
        part = curves[(curves["model"] == model) & (curves["score"] == (score if model not in RULE_ORDER else "p_up"))]
        if part.empty:
            continue
        part = part.sort_values("time")
        benchmark = part
        style = "--" if model in RULE_ORDER else "-"
        ax.plot(part["time"], _growth(part["net"]), style, color=color_for(model), label=MODEL_LABELS.get(model, model),
                linewidth=2)
        if model not in RULE_ORDER:
            ax.plot(part["time"], _growth(part["gross"]), "-", color=color_for(model), linewidth=1, alpha=0.45)
    if benchmark is not None:
        for column, label, style in (("spy", "SPY (same holding windows)", "-"), ("equal_weight", "Equal weight, before costs", ":")):
            ax.plot(benchmark["time"], _growth(benchmark[column]), style, color=BENCHMARK_COLORS[column], label=label,
                    linewidth=1.6)
        # One legend entry explains every thin line.
        ax.plot([], [], "-", color=TEXT_SECONDARY, linewidth=1, alpha=0.45, label="Thin lines: same model before costs")
    ax.set_yscale("log")
    # Readable ticks (0.5x, 1x, 2x ...) instead of powers of ten; small ranges
    # get extra in-between ticks so the axis never has just one label.
    low, high = ax.get_ylim()
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    if high / low > 1e4:
        # Huge ranges (penny close-to-close gross reaches 1e25): powers of ten only, written as 10^n.
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=12))
        ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10))
    else:
        subs = (1.0, 2.0, 5.0) if high / low > 8 else (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=subs))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.set_title(title)
    # Legend below the plot so it never hides a line.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8, ncol=5, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def auc_by_year_figure(metrics, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, target, label in ((axes[0], "up", "P(up)"), (axes[1], "beat", "P(beat SPY)")):
        for model, result in metrics.items():
            folds = result.get("by_fold", {})
            years = sorted(folds)
            values = [folds[y].get(target, {}).get("roc_auc", np.nan) for y in years]
            if not years or all(np.isnan(values)):
                continue
            style = "--" if model in RULE_ORDER else "-"
            ax.plot(years, values, style, marker="o", markersize=5, color=color_for(model),
                    label=MODEL_LABELS.get(model, model))
        ax.axhline(0.5, color=TEXT_SECONDARY, linewidth=1, linestyle=":")
        ax.set_title(f"ROC-AUC of {label} by test year")
        ax.set_xlabel("Test year")
    axes[0].set_ylabel("ROC-AUC (0.5 = coin flip)")
    axes[1].legend(fontsize=8, loc="best")
    fig.suptitle(title, fontsize=11, color=TEXT_SECONDARY)
    fig.savefig(path)
    plt.close(fig)


def accuracy_figure(metrics, title, path):
    models = [m for m in ("ensemble", "lgbm", "fnn", "logistic") if m in metrics]
    if not models:
        return
    years = sorted(metrics[models[0]].get("by_fold", {}))
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.8 / (len(models) + 1)
    x = np.arange(len(years))
    baseline = [metrics[models[0]]["by_fold"][y]["up"].get("majority_accuracy", np.nan) for y in years]
    ax.bar(x - 0.4 + width / 2, baseline, width * 0.92, color="#c2c2c2", label="Always guess the more common outcome")
    for i, model in enumerate(models, start=1):
        values = [metrics[model]["by_fold"][y]["up"].get("accuracy", np.nan) for y in years]
        ax.bar(x - 0.4 + width / 2 + i * width, values, width * 0.92, color=color_for(model), label=MODEL_LABELS[model])
    ax.set_xticks(x, years)
    ax.set_ylim(0.4, max(0.62, np.nanmax(baseline) + 0.03))
    ax.set_ylabel("Accuracy of up/down prediction")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def calibration_figure(predictions, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, column, label in ((axes[0], ("p_up", "y_up"), "P(up)"), (axes[1], ("p_beat", "y_beat"), "P(beat SPY)")):
        prob, outcome = column
        low, high = 1.0, 0.0
        for model, frame in predictions.items():
            if model in RULE_ORDER or model not in ("ensemble", "lgbm", "fnn", "logistic"):
                continue
            data = frame[[prob, outcome]].dropna()
            bins = pd.qcut(data[prob], 10, duplicates="drop")
            grouped = data.groupby(bins, observed=True).mean()
            ax.plot(grouped[prob], grouped[outcome], marker="o", markersize=5, color=color_for(model),
                    label=MODEL_LABELS[model])
            low, high = min(low, grouped[prob].min(), grouped[outcome].min()), max(high, grouped[prob].max(), grouped[outcome].max())
        ax.plot([low, high], [low, high], ":", color=TEXT_SECONDARY, linewidth=1, label="Perfect calibration")
        ax.set_xlabel(f"Predicted {label} (decile averages)")
        ax.set_ylabel("Observed frequency")
        ax.set_title(f"Calibration of {label}")
    axes[0].legend(fontsize=8)
    fig.suptitle(title, fontsize=11, color=TEXT_SECONDARY)
    fig.savefig(path)
    plt.close(fig)


def decile_figure(predictions, title, path):
    models = [m for m in ("ensemble", "lgbm", "fnn", "logistic") if m in predictions]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        data = predictions[model][["time", "q50", "ret"]].dropna()
        # Deciles within each period, so every period contributes equally.
        decile = data.groupby("time")["q50"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False)
                                                       if len(s) >= 10 else pd.Series(np.nan, index=s.index))
        means = data.groupby(decile)["ret"].mean() * 100
        ax.bar(means.index + 1 - 0.4 + width / 2 + i * width, means.values, width * 0.92, color=color_for(model),
               label=MODEL_LABELS[model])
    ax.axhline(0, color="#c2c2c2", linewidth=1)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Decile of predicted return (1 = lowest, 10 = highest)")
    ax.set_ylabel("Average actual return per trade (%)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def importance_figure(folder, title, path, top=20):
    details_path = folder / "details_lgbm.json"
    if not details_path.exists():
        return
    details = json.loads(details_path.read_text())
    rows = [r for fold in details for r in fold.get("importance", [])]
    if not rows:
        return
    importance = pd.DataFrame(rows).groupby("feature")["total"].sum()
    importance = (importance / importance.sum()).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(importance.index, importance.values * 100, color=SEQUENTIAL_BLUE[4], height=0.7)
    ax.set_xlabel("Share of total LightGBM gain across folds and outputs (%)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def training_curve_figure(folder, title, path):
    details_path = folder / "details_fnn.json"
    if not details_path.exists():
        return
    history = pd.DataFrame(json.loads(details_path.read_text())[-1].get("history", []))
    if history.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["epoch"], history["train_loss"], marker="o", markersize=5, color=color_for("ensemble"), label="Training")
    ax.plot(history["epoch"], history["valid_loss"], marker="o", markersize=5, color=color_for("lgbm"), label="Validation")
    best = history["valid_loss"].idxmin()
    ax.axvline(history.loc[best, "epoch"], color=TEXT_SECONDARY, linestyle=":", linewidth=1)
    ax.annotate("weights kept (early stopping)", xy=(history.loc[best, "epoch"], history.loc[best, "valid_loss"]),
                xytext=(6, 12), textcoords="offset points", fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Multi-task loss")
    ax.set_title(title)
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


def _headline_rows(summary):
    """The handful of numbers per model that the report's tables need."""
    keep = {
        "up.accuracy": "Accuracy (up)", "up.majority_accuracy": "Majority-class accuracy", "up.roc_auc": "AUC (up)",
        "beat.accuracy": "Accuracy (beat SPY)", "beat.roc_auc": "AUC (beat SPY)",
        "ranking.q50.ic_vs_return.ic_mean": "IC (pred. return)", "ranking.q50.ic_vs_return.ic_t_stat": "IC t-stat",
        "ranking.p_up.ic_vs_return.ic_mean": "IC (P(up))", "return.r2_out_of_sample": "R2 vs 0%",
        "return.coverage_10_90": "Range coverage",
    }
    table = summary[summary["slice"] == "all"].set_index(["timeframe", "universe", "model"])
    return table[[c for c in keep if c in table]].rename(columns=keep)


def _backtest_rows(summary, score):
    keep = {"strategy_net.annualized_return": "Strategy CAGR (net)", "strategy_gross.annualized_return": "Strategy CAGR (gross)",
            "strategy_net.sharpe": "Sharpe (net)", "strategy_net.max_drawdown": "Max drawdown",
            "spy.annualized_return": "SPY CAGR", "equal_weight.annualized_return": "Equal-weight CAGR",
            "skill_vs_equal_weight.mean": "Skill per period", "skill_vs_equal_weight.t_stat": "Skill t-stat"}
    rule_rows = summary[(summary["slice"] == "backtest_p_up") & summary["model"].isin(RULE_ORDER)]
    rows = summary[(summary["slice"] == f"backtest_{score}") & ~summary["model"].isin(RULE_ORDER)]
    table = pd.concat([rows, rule_rows]).set_index(["timeframe", "universe", "model"])
    return table[[c for c in keep if c in table]].rename(columns=keep)


def _cost_rows(summary, models=("ensemble",)):
    """Before-cost vs after-cost returns, the cost sweep and the breakeven cost
    for the given models and all three ranking scores."""
    rows = summary[summary["slice"].str.startswith("backtest_") & summary["model"].isin(models)].copy()
    rows["score"] = rows["slice"].str.replace("backtest_", "", regex=False)
    keep = {"settings.cost_bps_per_side": "Cost/side (bp)", "settings.average_turnover": "Turnover",
            "strategy_gross.annualized_return": "Gross CAGR", "strategy_net.annualized_return": "Net CAGR",
            "spy.annualized_return": "SPY CAGR", "equal_weight.annualized_return": "Equal-weight CAGR"}
    sweep = sorted((c for c in rows if c.startswith("cost_sweep.")), key=lambda c: float(c.split(".", 1)[1]))
    keep.update({c: f"Net @{c.split('.', 1)[1]}bp" for c in sweep})
    keep.update({"breakeven.zero_bps": "Breakeven bp (profit = 0)", "breakeven.spy_bps": "Breakeven bp (= SPY)"})
    table = rows.set_index(["timeframe", "universe", "model", "score"])
    return table[[c for c in keep if c in table]].rename(columns=keep)


def _markdown(frame, digits=4):
    frame = frame.reset_index()
    header = "| " + " | ".join(frame.columns) + " |"
    divider = "|" + "---|" * len(frame.columns)
    lines = [header, divider]
    for _, row in frame.iterrows():
        cells = ["" if isinstance(v, (float, np.floating)) and np.isnan(v)
                 else f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v) for v in row.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_report(config, holdout=False):
    apply_matplotlib_style()
    paths = Paths(config)
    root = paths.outputs / ("holdout" if holdout else "walkforward")
    out_dir = paths.outputs / ("report_holdout" if holdout else "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for summary_path in sorted(root.glob("*/*/summary.csv")):
        folder = summary_path.parent
        timeframe, universe = folder.parent.name, folder.name
        summaries.append(pd.read_csv(summary_path))
        prefix = out_dir / f"{timeframe}_{universe}"
        nice = f"{timeframe} / {universe}"
        print(f"Figures for {nice} ...")

        models = _models_in(folder)
        metrics = {m: json.loads((folder / f"metrics_{m}.json").read_text()) for m in models
                   if (folder / f"metrics_{m}.json").exists()}
        predictions = {m: pd.read_parquet(folder / f"predictions_{m}.parquet") for m in models}
        curves = pd.read_parquet(folder / "equity_curves.parquet")
        k = config["evaluation"]["backtest_top_k"]
        for score in ("p_up", "p_beat", "q50"):
            equity_figure(curves, score, f"{nice}: top {k} by {SCORE_LABELS[score]}, after and before costs",
                          f"{prefix}_equity_{score}.png")
        auc_by_year_figure(metrics, nice, f"{prefix}_auc_by_year.png")
        accuracy_figure(metrics, f"{nice}: accuracy versus the majority-class guess, by test year",
                        f"{prefix}_accuracy_vs_majority.png")
        calibration_figure(predictions, nice, f"{prefix}_calibration.png")
        decile_figure(predictions, f"{nice}: actual return by predicted-return decile", f"{prefix}_return_deciles.png")
        importance_figure(folder, f"{nice}: top LightGBM features", f"{prefix}_importance.png")
        training_curve_figure(folder, f"{nice}: FNN loss (last fold)", f"{prefix}_training_curve.png")

    if not summaries:
        print(f"No results found in {root}. Run evaluate first.")
        return
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out_dir / "summary_all.csv", index=False)

    lines = [f"# Results ({'final holdout' if holdout else 'walk-forward'}, run '{paths.run}')", "",
             "Generated by `python -m stockai report`. All numbers are out-of-sample.", "",
             "## Prediction quality", "", _markdown(_headline_rows(summary)), ""]
    for score in ("p_up", "p_beat", "q50"):
        lines += [f"## Backtest: top {config['evaluation']['backtest_top_k']} by {SCORE_LABELS[score]} "
                  "(rule baselines use their own ranking)", "", _markdown(_backtest_rows(summary, score)), ""]
    costs = _cost_rows(summary)
    if not costs.empty:
        _cost_rows(summary, LEARNED_ORDER + RULE_ORDER).to_csv(out_dir / "cost_sweep.csv")
        lines += ["## Trading costs: before vs after costs, and the breakeven cost (ensemble model)", "",
                  "CAGR = compound annual return of the top-k strategy. 'Net @Nbp' replays the same picks at a "
                  "cost of N basis points per side. The breakeven is the cost per side at which the strategy's "
                  "profit falls to zero (or to SPY's return); empty means it loses money even without costs. "
                  "Every model is in cost_sweep.csv.", "", _markdown(costs), ""]
    slices = summary[summary["slice"].isin(["ultra", "legacy100"])]
    if not slices.empty:
        lines += ["## Slices (ultra-risky penny stocks, progress-report symbols)", "",
                  _markdown(slices.set_index(["timeframe", "universe", "model", "slice"])[
                      [c for c in ("up.accuracy", "up.majority_accuracy", "up.roc_auc", "beat.roc_auc",
                                   "ranking.q50.ic_vs_return.ic_mean") if c in slices]]), ""]
    (out_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    export_html(root, summary, out_dir / "results.html", paths.run, k=config["evaluation"]["backtest_top_k"])
    print(f"Report written to {out_dir}")


def _thin(frame, points=300):
    """Keep at most about `points` rows (always the last one) so 5-minute curves don't make the page huge."""
    step = max(1, len(frame) // points)
    return pd.concat([frame.iloc[::step], frame.iloc[[-1]]]).drop_duplicates("time")


def _pair_table(summary, timeframe, universe, score):
    """HTML table of the key numbers for one timeframe/universe and ranking score."""
    part = summary[(summary["timeframe"] == timeframe) & (summary["universe"] == universe)]
    quality = part[part["slice"] == "all"].set_index("model")
    backtest = part[part["slice"] == f"backtest_{score}"].set_index("model")
    rule_backtest = part[part["slice"] == "backtest_p_up"].set_index("model")
    columns = [("AUC (up)", quality, "up.roc_auc", "{:.3f}"), ("AUC (beat SPY)", quality, "beat.roc_auc", "{:.3f}"),
               ("IC", quality, "ranking.q50.ic_vs_return.ic_mean", "{:.3f}"),
               ("CAGR after costs", None, "strategy_net.annualized_return", "{:+.1%}"),
               ("CAGR before costs", None, "strategy_gross.annualized_return", "{:+.1%}"),
               ("Sharpe (net)", None, "strategy_net.sharpe", "{:.2f}"),
               ("Max drawdown", None, "strategy_net.max_drawdown", "{:.0%}"),
               ("Breakeven cost (bp/side)", None, "breakeven.zero_bps", "{:.1f}")]
    header = "<tr><th>Model</th>" + "".join(f"<th>{name}</th>" for name, *_ in columns) + "</tr>"
    body = []
    for model in [m for m in LEARNED_ORDER + RULE_ORDER if m in quality.index]:
        cells = []
        for _, table, column, fmt in columns:
            # Rule baselines always rank by their own score, which is stored under p_up.
            source = table if table is not None else (rule_backtest if model in RULE_ORDER else backtest)
            value = source.at[model, column] if model in source.index and column in source else np.nan
            cells.append("" if pd.isna(value) else fmt.format(value))
        body.append(f"<tr><td>{MODEL_LABELS.get(model, model)}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    spy = backtest["spy.annualized_return"].dropna() if "spy.annualized_return" in backtest else pd.Series(dtype=float)
    note = f"<p class='note'>SPY over the same holding windows: {spy.iloc[0]:+.1%} per year.</p>" if len(spy) else ""
    return f"<table>{header}{''.join(body)}</table>{note}"


def export_html(root, summary, path, run, k):
    """One self-contained page (opens offline in any browser) for sharing with teammates.

    Dropdowns pick the timeframe/universe and the ranking score; a toggle switches
    between returns after costs, before costs, or both. All the data the page needs
    (thinned equity curves and the result tables) is embedded as JSON."""
    from plotly.offline import get_plotlyjs

    curves_data, tables = {}, {}
    for curves_path in sorted(root.glob("*/*/equity_curves.parquet")):
        timeframe, universe = curves_path.parent.parent.name, curves_path.parent.name
        pair = f"{timeframe} / {universe}"
        curves = pd.read_parquet(curves_path)
        curves_data[pair], tables[pair] = {}, {}
        for score in ("p_up", "p_beat", "q50"):
            lines = []
            benchmark = None
            for model in LEARNED_ORDER + RULE_ORDER:
                part = curves[(curves["model"] == model) & (curves["score"] == (score if model not in RULE_ORDER else "p_up"))]
                if part.empty:
                    continue
                part = part.sort_values("time").assign(net=lambda f: _growth(f["net"]), gross=lambda f: _growth(f["gross"]))
                benchmark = part if benchmark is None else benchmark
                part = _thin(part)
                lines.append(dict(name=MODEL_LABELS.get(model, model), color=color_for(model), rule=model in RULE_ORDER,
                                  x=part["time"].astype(str).tolist(), net=part["net"].round(6).tolist(),
                                  gross=part["gross"].round(6).tolist()))
            if benchmark is not None:
                bench = benchmark.assign(spy=lambda f: _growth(f["spy"]), equal_weight=lambda f: _growth(f["equal_weight"]))
                bench = _thin(bench)
                for column, label in (("spy", "SPY"), ("equal_weight", "Equal weight (before costs)")):
                    lines.append(dict(name=label, color=BENCHMARK_COLORS[column], benchmark=True,
                                      x=bench["time"].astype(str).tolist(), net=bench[column].round(6).tolist()))
            curves_data[pair][score] = lines
            tables[pair][score] = _pair_table(summary, timeframe, universe, score)
    if not curves_data:
        return

    options = "".join(f"<option>{pair}</option>" for pair in curves_data)
    scores = "".join(f"<option value='{s}'>{SCORE_LABELS[s]}</option>" for s in ("p_beat", "p_up", "q50"))
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Stock AI results ({run})</title>
<script>{get_plotlyjs()}</script>
<style>
body {{ font-family: "Segoe UI", system-ui, sans-serif; margin: 24px; color: #222; }}
.controls {{ display: flex; gap: 16px; flex-wrap: wrap; align-items: center; margin-bottom: 8px; }}
table {{ border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
th, td {{ border-bottom: 1px solid #ddd; padding: 4px 10px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
.note {{ color: #666; font-size: 13px; }}
</style></head><body>
<h2>Stock AI: walk-forward backtests (run '{run}', top {k} picks, out-of-sample)</h2>
<div class="controls">
  <label>Timeframe / universe <select id="pair">{options}</select></label>
  <label>Rank by <select id="score">{scores}</select></label>
  <span>Returns:
    <label><input type="radio" name="view" value="net" checked> After costs</label>
    <label><input type="radio" name="view" value="gross"> Before costs</label>
    <label><input type="radio" name="view" value="both"> Both</label></span>
</div>
<div id="chart" style="height:520px"></div>
<div id="table"></div>
<p class="note">Rule baselines (momentum, reversal, random) use their own ranking. Breakeven cost: the cost per side
at which profit drops to zero; empty means the strategy loses money even without costs. Each period buys the top {k}
stocks by the chosen score and pays the configured cost on both sides.</p>
<script>
const CURVES = {json.dumps(curves_data)};
const TABLES = {json.dumps(tables)};
function draw() {{
  const pair = document.getElementById("pair").value, score = document.getElementById("score").value;
  const view = document.querySelector("input[name=view]:checked").value;
  const traces = [];
  for (const line of CURVES[pair][score]) {{
    const dash = line.benchmark && line.name !== "SPY" ? "dot" : (line.rule ? "dash" : "solid");
    if (line.benchmark) {{
      traces.push({{x: line.x, y: line.net, name: line.name, line: {{color: line.color, width: 1.6, dash: dash}}}});
      continue;
    }}
    if (view !== "gross") traces.push({{x: line.x, y: line.net, name: line.name, legendgroup: line.name,
                                       line: {{color: line.color, width: 2, dash: dash}}}});
    if (view !== "net") traces.push({{x: line.x, y: line.gross, legendgroup: line.name,
                                     name: line.name + (view === "both" ? " (before costs)" : ""),
                                     opacity: view === "both" ? 0.5 : 1,
                                     line: {{color: line.color, width: view === "both" ? 1 : 2, dash: dash}}}});
  }}
  const title = {{net: "after costs", gross: "before costs", both: "after costs (thick) and before costs (thin)"}}[view];
  Plotly.react("chart", traces, {{
    title: {{text: pair + ": growth of $1 " + title + ", log scale"}}, template: "simple_white", hovermode: "x unified",
    yaxis: {{type: "log", automargin: true, exponentformat: "power", gridcolor: "#eee", showgrid: true}},
    xaxis: {{automargin: true}}, legend: {{orientation: "h", y: -0.15}}, margin: {{t: 50}}
  }}, {{responsive: true}});
  document.getElementById("table").innerHTML = TABLES[pair][score];
}}
document.querySelectorAll("select, input").forEach(el => el.addEventListener("change", draw));
draw();
</script></body></html>"""
    path.write_text(html, encoding="utf-8")
    print(f"Shareable page written to {path} ({path.stat().st_size / 1e6:.1f} MB)")
