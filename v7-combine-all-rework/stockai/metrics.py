"""Evaluation metrics.

Three families, matching the three model outputs:

Classification (p_up and p_beat)
    accuracy versus the majority-class baseline (always guessing whichever
    outcome is more common: "up" for large caps, "down" for penny stocks),
    balanced accuracy, precision, recall, F1, ROC-AUC, Brier score, log loss.

Return prediction (q10 / q50 / q90)
    MAE and RMSE of the median prediction, compared with predicting 0%;
    out-of-sample R^2 (positive = better than predicting 0%); coverage, which
    is the share of actual returns that land inside [q10, q90] (target 80%).

Ranking (what matters for a top-k list)
    information coefficient (IC): on each date, the rank correlation between
    the score and the realized return, averaged over dates. IC > 0 means
    higher-ranked stocks really did better. The t-statistic tells whether the
    average IC is distinguishable from zero.
    precision@k: share of the top-k picks that went up / beat SPY.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)


def classification_metrics(labels, probabilities, threshold=0.5):
    mask = ~(np.isnan(labels) | np.isnan(probabilities))
    y, p = labels[mask].astype(int), np.clip(probabilities[mask], 1e-6, 1 - 1e-6)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {}
    predicted = (p >= threshold).astype(int)
    return {
        "rows": int(len(y)),
        "accuracy": float(accuracy_score(y, predicted)),
        "always_up_accuracy": float(y.mean()),                       # = share of rows that went up
        "majority_accuracy": float(max(y.mean(), 1 - y.mean())),     # always guess the more common outcome
        "accuracy_minus_majority": float(accuracy_score(y, predicted) - max(y.mean(), 1 - y.mean())),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "brier_always_base_rate": float(brier_score_loss(y, np.full(len(y), y.mean()))),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "predicted_up_rate": float(predicted.mean()),
        "probability_std": float(p.std()),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def rank_ic(frame, score, target="ret"):
    """Average daily Spearman correlation between score and target."""
    data = frame[["time", score, target]].dropna()
    if data.empty:
        return {}
    by_time = data.groupby("time")
    x = by_time[score].rank()
    y = by_time[target].rank()
    tmp = pd.DataFrame({"time": data["time"], "x": x, "y": y, "xy": x * y, "xx": x * x, "yy": y * y})
    sums = tmp.groupby("time").agg(n=("x", "size"), x=("x", "mean"), y=("y", "mean"),
                                   xy=("xy", "mean"), xx=("xx", "mean"), yy=("yy", "mean"))
    sums = sums[sums["n"] >= 5]
    cov = sums["xy"] - sums["x"] * sums["y"]
    denom = np.sqrt((sums["xx"] - sums["x"] ** 2) * (sums["yy"] - sums["y"] ** 2))
    daily = (cov / denom.where(denom > 0)).dropna()
    if daily.empty:
        return {}
    t_stat = daily.mean() / (daily.std(ddof=1) / np.sqrt(len(daily))) if len(daily) > 1 else np.nan
    return {"ic_mean": float(daily.mean()), "ic_std": float(daily.std(ddof=1)), "ic_t_stat": float(t_stat),
            "ic_positive_share": float((daily > 0).mean()), "ic_periods": int(len(daily))}


def return_metrics(frame):
    data = frame[["ret", "q10", "q50", "q90"]].dropna()
    if data.empty:
        return {}
    actual, mid = data["ret"].to_numpy(), data["q50"].to_numpy()
    sse, sse_zero = np.sum((actual - mid) ** 2), np.sum(actual ** 2)
    return {
        "mae": float(np.mean(np.abs(actual - mid))),
        "mae_predict_zero": float(np.mean(np.abs(actual))),
        "rmse": float(np.sqrt(np.mean((actual - mid) ** 2))),
        "rmse_predict_zero": float(np.sqrt(np.mean(actual ** 2))),
        "r2_out_of_sample": float(1 - sse / sse_zero) if sse_zero > 0 else np.nan,
        "coverage_10_90": float(np.mean((actual >= data["q10"]) & (actual <= data["q90"]))),
        "mean_range_width": float(np.mean(data["q90"] - data["q10"])),
    }


def precision_at_k(frame, score, k):
    picks = frame.sort_values(["time", score], ascending=[True, False]).groupby("time", sort=False).head(k)
    universe_mean = frame.groupby("time")["ret"].transform("mean")
    frame = frame.assign(_relative=frame["ret"] - universe_mean)
    picks = picks.join(frame["_relative"])
    return {
        f"up_rate_at_{k}": float(picks["y_up"].mean()),
        f"beat_rate_at_{k}": float(picks["y_beat"].mean()),
        f"mean_return_at_{k}": float(picks["ret"].mean()),
        f"mean_return_vs_universe_at_{k}": float(picks["_relative"].mean()),
    }


def evaluate_predictions(frame, top_k=(1, 5, 10, 20), is_rule=False):
    """All metrics for one model's out-of-sample predictions (one table)."""
    result = {"rows": int(len(frame)), "periods": int(frame["time"].nunique()),
              "up_rate": float(frame["y_up"].mean()), "beat_rate": float(frame["y_beat"].mean())}
    if not is_rule:
        result["up"] = classification_metrics(frame["y_up"].to_numpy(float), frame["p_up"].to_numpy(float))
        result["beat"] = classification_metrics(frame["y_beat"].to_numpy(float), frame["p_beat"].to_numpy(float))
        result["return"] = return_metrics(frame)
    else:
        # Rules only produce a ranking score; AUC still says whether the ranking is informative.
        result["up"] = {"roc_auc": float(roc_auc_score(frame["y_up"], frame["p_up"]))}
        result["beat"] = {"roc_auc": float(roc_auc_score(frame["y_beat"], frame["p_beat"]))}
    scores = ["p_up"] if is_rule else ["p_up", "p_beat", "q50"]
    result["ranking"] = {}
    for score in scores:
        entry = {"ic_vs_return": rank_ic(frame, score, "ret"), "ic_vs_excess": rank_ic(frame, score, "excess")}
        for k in top_k:
            entry.update(precision_at_k(frame, score, k))
        result["ranking"][score] = entry
    return result


def flatten(metrics, prefix=""):
    """Nested dict -> flat dict with keys like 'up.roc_auc' (for CSV tables)."""
    flat = {}
    for key, value in metrics.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, name + "."))
        elif not isinstance(value, list):
            flat[name] = value
    return flat
