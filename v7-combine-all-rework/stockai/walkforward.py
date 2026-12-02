"""Step 3: walk-forward evaluation.

A single 70/15/15 split tests the model on one short period, which can be
lucky or unlucky (the progress report's test period was an unusually strong
bull market). Walk-forward testing repeats the experiment once per year:

    fold 2020: train on everything before 2020, test on 2020
    fold 2021: train on everything before 2021, test on 2021
    ...
    fold 2025: train on everything before 2025, test on 2025

Every prediction is made by a model that never saw that year, so stitching
the test years together gives several years of honest out-of-sample results
across bull markets, bear markets and crashes. It also mirrors real use, where
you would retrain once a year as new data arrives.

Inside each fold:
  * the last 10% of training dates become the validation set (early stopping
    for LightGBM and the neural networks);
  * an "embargo" of a couple of periods is dropped between training,
    validation and test so no label overlaps the next period.

2026 onward is the locked final holdout, used only with --holdout.
"""

import json
import time

import numpy as np
import pandas as pd

from stockai.backtest import run_backtest
from stockai.config import Paths, positions_carry_over
from stockai.features import feature_columns
from stockai.metrics import evaluate_predictions, flatten
from stockai.models import RULE_MODELS, make_model

KEEP_COLUMNS = ["symbol", "time", "ret", "ret_spy", "excess", "y_up", "y_beat", "price_level", "is_ultra",
                "is_legacy", "f_log_dollar_volume"]
SCORES = ["p_up", "p_beat", "q50"]


def make_folds(table, test_years, embargo, validation_fraction, holdout_start, holdout=False):
    """Return a list of (fold_name, train_rows, valid_rows, test_rows)."""
    times = table["time"].to_numpy()
    unique_times = np.array(sorted(table["time"].unique()))
    holdout_start = np.datetime64(pd.Timestamp(holdout_start))
    if holdout:
        windows = [("holdout", holdout_start, np.datetime64("2262-01-01"))]
    else:
        windows = [(str(year), np.datetime64(pd.Timestamp(f"{year}-01-01")),
                    min(np.datetime64(pd.Timestamp(f"{year + 1}-01-01")), holdout_start)) for year in test_years]

    folds = []
    for name, test_start, test_end in windows:
        before = unique_times[unique_times < test_start]
        if len(before) <= 2 * embargo + 20:
            print(f"  skipping fold {name}: not enough training history")
            continue
        usable = before[:len(before) - embargo]                       # embargo before the test period
        n_valid = max(int(len(usable) * validation_fraction), 5)
        valid_times = usable[-n_valid:]
        train_times = usable[:len(usable) - n_valid - embargo]       # embargo before validation
        # Both sets are unbroken stretches of dates, so a range check is enough
        # (and much faster than testing membership date by date).
        train_rows = np.flatnonzero(times <= train_times[-1])
        valid_rows = np.flatnonzero((times >= valid_times[0]) & (times <= valid_times[-1]))
        test_rows = np.flatnonzero((times >= test_start) & (times < test_end))
        if len(test_rows) == 0:
            continue
        folds.append((name, train_rows, valid_rows, test_rows))
    return folds


def train_and_predict(name, config, train_table, folds, test_table=None):
    """Run one model through every fold; return its stacked test predictions."""
    test_table = train_table if test_table is None else test_table
    features = feature_columns(train_table)
    parts, details = [], []
    for fold_name, train_rows, valid_rows, test_rows in folds:
        started = time.time()
        model = make_model(name, config, features)
        model.fit(train_table, train_rows, valid_rows)
        predicted = model.predict(test_table, test_rows)
        seconds = time.time() - started

        part = test_table.iloc[test_rows][KEEP_COLUMNS].reset_index(drop=True)
        part = pd.concat([part, predicted.reset_index(drop=True)], axis=1)
        part["fold"] = fold_name
        parts.append(part)

        detail = {"fold": fold_name, "train_rows": int(len(train_rows)), "valid_rows": int(len(valid_rows)),
                  "test_rows": int(len(test_rows)), "seconds": round(seconds, 1)}
        if hasattr(model, "rounds"):
            detail["boosting_rounds"] = model.rounds()
        if hasattr(model, "history"):
            detail["epochs"] = len(model.history)
            detail["history"] = model.history
        if hasattr(model, "importance"):
            detail["importance"] = model.importance()[["feature", "total"]].head(40).to_dict("records")
        details.append(detail)

        auc = ""
        if not model.is_rule and part["y_up"].nunique() > 1:
            from sklearn.metrics import roc_auc_score
            auc = f", AUC(up) {roc_auc_score(part['y_up'], part['p_up']):.3f}"
        print(f"    {name:9s} fold {fold_name}: train {len(train_rows):,} / test {len(test_rows):,} rows, "
              f"{seconds:.0f}s{auc}")
    return pd.concat(parts, ignore_index=True), details


def ensemble(prediction_frames):
    """Average the outputs of several models (same rows in every frame)."""
    base = prediction_frames[0].drop(columns=["p_up", "p_beat", "q10", "q50", "q90"])
    keys = ["symbol", "time"]
    stacked = pd.concat([f[keys + ["p_up", "p_beat", "q10", "q50", "q90"]] for f in prediction_frames])
    averaged = stacked.groupby(keys, sort=False).mean().reset_index()
    return base.merge(averaged, on=keys, how="inner")


def score_everything(folder, predictions, config, timeframe, universe, is_rule):
    """Metrics (overall, per slice, per fold) and backtests for one model."""
    evaluation = config["evaluation"]
    top_k = evaluation["top_k"]
    results = {"all": evaluate_predictions(predictions, top_k, is_rule)}
    if predictions["is_ultra"].any():
        results["ultra"] = evaluate_predictions(predictions[predictions["is_ultra"]], top_k, is_rule)
    if predictions["is_legacy"].any() and universe != "legacy100":
        results["legacy100"] = evaluate_predictions(predictions[predictions["is_legacy"]], top_k, is_rule)
    results["by_fold"] = {fold: evaluate_predictions(part, top_k, is_rule) for fold, part in predictions.groupby("fold")}

    cost = evaluation["cost_bps_per_side"].get(universe.split("_to_")[-1], 10)
    periods_per_year = config["timeframes"][timeframe]["periods_per_year"]
    k = evaluation["backtest_top_k"]
    results["backtest"], curves = {}, []
    for score in (["p_up"] if is_rule else SCORES):
        periods, stats = run_backtest(predictions, score, k, cost, periods_per_year, evaluation["bootstrap_samples"],
                                      carry_over=positions_carry_over(config, timeframe),
                                      cost_sweep=evaluation.get("cost_sweep_bps", []))
        results["backtest"][score] = stats
        curves.append(periods.assign(score=score))
    return results, pd.concat(curves, ignore_index=True)


def evaluate_pair(config, paths, timeframe, train_universe, test_universe, models, holdout, force=False):
    name = train_universe if train_universe == test_universe else f"{train_universe}_to_{test_universe}"
    folder = paths.walkforward_dir(timeframe, name, holdout)
    folder.mkdir(parents=True, exist_ok=True)
    train_table = pd.read_parquet(paths.dataset(timeframe, train_universe))
    test_table = train_table if train_universe == test_universe else pd.read_parquet(paths.dataset(timeframe, test_universe))
    settings = config["timeframes"][timeframe]
    evaluation = config["evaluation"]

    folds = make_folds(train_table, settings["test_years"], evaluation["embargo_periods"],
                       evaluation["validation_fraction"], config["holdout_start"], holdout)
    if test_table is not train_table:
        # Same fold dates, but test rows come from the other universe.
        test_folds = {f[0]: f[3] for f in make_folds(test_table, settings["test_years"], evaluation["embargo_periods"],
                                                     evaluation["validation_fraction"], config["holdout_start"], holdout)}
        folds = [(n, tr, va, test_folds[n]) for n, tr, va, _ in folds if n in test_folds]
    if not folds:
        print(f"[{timeframe}/{name}] no usable folds")
        return
    print(f"[{timeframe}/{name}] {len(train_table):,} rows, {len(folds)} folds: {', '.join(f[0] for f in folds)}")

    produced = {}
    for model_name in models:
        target = folder / f"predictions_{model_name}.parquet"
        if target.exists() and not force:
            print(f"    {model_name:9s} already done (use --force to redo)")
            produced[model_name] = pd.read_parquet(target)
            continue
        predictions, details = train_and_predict(model_name, config, train_table, folds, test_table)
        predictions.to_parquet(target, index=False)
        (folder / f"details_{model_name}.json").write_text(json.dumps(details, indent=1, default=float))
        produced[model_name] = predictions

    # Models trained in earlier runs (e.g. "evaluate --models gru" after a full
    # run) are loaded too, so the ensemble and summary always cover everything.
    for target in sorted(folder.glob("predictions_*.parquet")):
        model_name = target.stem.replace("predictions_", "")
        if model_name != "ensemble" and model_name not in produced:
            produced[model_name] = pd.read_parquet(target)

    members = [m for m in config["models"]["ensemble"] if m in produced]
    if len(members) >= 2:
        produced["ensemble"] = ensemble([produced[m] for m in members])
        produced["ensemble"].to_parquet(folder / "predictions_ensemble.parquet", index=False)

    rows, curves = [], []
    for model_name, predictions in produced.items():
        is_rule = model_name in RULE_MODELS
        results, curve = score_everything(folder, predictions, config, timeframe, name, is_rule)
        (folder / f"metrics_{model_name}.json").write_text(json.dumps(results, indent=1, default=float))
        curves.append(curve.assign(model=model_name))
        for slice_name in ("all", "ultra", "legacy100"):
            if slice_name in results:
                rows.append({"timeframe": timeframe, "universe": name, "model": model_name, "slice": slice_name,
                             **flatten(results[slice_name])})
        for score, stats in results["backtest"].items():
            rows.append({"timeframe": timeframe, "universe": name, "model": model_name, "slice": f"backtest_{score}",
                         **flatten(stats)})
    pd.DataFrame(rows).to_csv(folder / "summary.csv", index=False)
    pd.concat(curves, ignore_index=True).to_parquet(folder / "equity_curves.parquet", index=False)
    _print_summary(rows, timeframe, name)


def _print_summary(rows, timeframe, name):
    table = pd.DataFrame([r for r in rows if r["slice"] == "all"])
    if table.empty:
        return
    columns = {"model": "model", "up.accuracy": "acc(up)", "up.majority_accuracy": "majority",
               "up.roc_auc": "AUC(up)", "beat.roc_auc": "AUC(beat)", "ranking.q50.ic_vs_return.ic_mean": "IC(q50)",
               "ranking.p_up.ic_vs_return.ic_mean": "IC(p_up)", "return.coverage_10_90": "coverage"}
    shown = table[[c for c in columns if c in table]].rename(columns=columns)
    print(f"  Results for {timeframe}/{name}:")
    print(shown.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def run_evaluate(config, timeframe=None, universe=None, models=None, holdout=False, skip_transfer=False, force=False):
    paths = Paths(config)
    models = models or config["models"]["enabled"]
    started = time.time()
    for tf in ([timeframe] if timeframe else list(config["timeframes"])):
        for uni in ([universe] if universe else config["timeframes"][tf]["universes"]):
            if not paths.dataset(tf, uni).exists():
                print(f"Missing dataset {tf}/{uni}; run the build step first.")
                continue
            evaluate_pair(config, paths, tf, uni, uni, models, holdout, force)

    if not skip_transfer and not universe:
        for experiment in config["evaluation"].get("transfer", []):
            tf = experiment["timeframe"]
            if timeframe and tf != timeframe:
                continue
            if paths.dataset(tf, experiment["train"]).exists() and paths.dataset(tf, experiment["test"]).exists():
                evaluate_pair(config, paths, tf, experiment["train"], experiment["test"], experiment["models"],
                              holdout, force)
    print(f"Evaluation finished in {(time.time() - started) / 60:.1f} minutes.")
