"""Walk-forward folds, backtest arithmetic, metrics and a smoke test of every model."""

import numpy as np
import pandas as pd
import pytest

from conftest import make_model_table
from stockai.backtest import breakeven_cost, performance, period_returns
from stockai.metrics import evaluate_predictions, rank_ic
from stockai.models import make_model
from stockai.walkforward import make_folds

TINY_CONFIG = {"models": {"seed": 0,
                          "logistic": {"C": 0.1, "ridge_alpha": 1.0},
                          "lgbm": {"max_rounds": 30, "min_child_samples": 20, "early_stopping_rounds": 10},
                          "fnn": {"hidden_sizes": [16], "max_epochs": 2, "batch_size": 256},
                          "recurrent": {"hidden_size": 8, "max_epochs": 1, "batch_size": 256, "sequence_length": 5}}}


def test_folds_are_chronological_and_separated():
    table = make_model_table(rows_per_time=5, times=800)       # 2021 to early 2024
    folds = make_folds(table, [2022, 2023], embargo=2, validation_fraction=0.1, holdout_start="2100-01-01")
    assert len(folds) == 2
    times = table["time"].to_numpy()
    for name, train, valid, test in folds:
        assert times[train].max() < times[valid].min()
        assert times[valid].max() < times[test].min()
        gap_valid = np.sum((np.unique(times) > times[train].max()) & (np.unique(times) < times[valid].min()))
        assert gap_valid == 2                              # embargo between training and validation


def test_holdout_is_never_in_walkforward():
    table = make_model_table(rows_per_time=5, times=800)
    holdout_start = pd.Timestamp("2023-06-01")
    folds = make_folds(table, [2022, 2023], 2, 0.1, holdout_start)
    assert len(folds) == 2
    times = table["time"].to_numpy()
    for _, train, valid, test in folds:
        assert times[np.concatenate([train, valid, test])].max() < np.datetime64(holdout_start)


def test_backtest_arithmetic():
    predictions = pd.DataFrame({
        "time": pd.to_datetime(["2024-01-02"] * 3 + ["2024-01-03"] * 3),
        "symbol": list("ABC") * 2,
        "score": [3, 2, 1, 1, 2, 3],
        "ret": np.log([1.10, 1.00, 0.90, 1.00, 1.00, 1.20]),
        "ret_spy": np.log([1.01] * 6),
    })
    periods = period_returns(predictions, "score", k=1, cost_bps=10)
    assert np.allclose(periods["gross"], [0.10, 0.20])
    assert np.allclose(periods["net"], [0.10 - 0.002, 0.20 - 0.002])
    assert np.allclose(periods["equal_weight"], [0.0, 0.0666666], atol=1e-6)
    stats = performance(periods["gross"], periods_per_year=252)
    assert np.isclose(stats["total_return"], 1.10 * 1.20 - 1)

    # Holding across periods: day 2's pick (C) differs from day 1's (A), so the
    # whole position turns over; with k=3 nothing changes after day 1.
    carried = period_returns(predictions, "score", k=1, cost_bps=10, carry_over=True)
    assert np.allclose(carried["net"], [0.10 - 0.002, 0.20 - 0.002])
    kept = period_returns(predictions, "score", k=3, cost_bps=10, carry_over=True)
    assert np.allclose(kept["turnover"], [1.0, 0.0])
    assert np.isclose(kept["net"].iloc[1], kept["gross"].iloc[1])


def test_breakeven_cost():
    # 1% gross per period with full turnover: paying 2 x 50 bp per period uses it all up.
    periods = pd.DataFrame({"gross": [0.01] * 100, "turnover": [1.0] * 100, "spy": [0.0] * 100})
    assert breakeven_cost(periods, "zero") == pytest.approx(50, abs=0.01)
    # Keeping half the portfolio each period halves the cost, so twice the cost is survivable.
    periods["turnover"] = 0.5
    assert breakeven_cost(periods, "zero") == pytest.approx(100, abs=0.01)
    # Against SPY earning 0.4% per period, only 0.6% is left to pay costs with.
    periods["turnover"], periods["spy"] = 1.0, 0.004
    assert breakeven_cost(periods, "spy") == pytest.approx(30, abs=0.2)
    # A strategy that loses money before costs has no breakeven cost.
    periods["gross"] = -0.001
    assert np.isnan(breakeven_cost(periods, "zero"))


def test_rank_ic_detects_a_perfect_ranking():
    frame = pd.DataFrame({"time": np.repeat(pd.bdate_range("2024-01-01", periods=10), 6),
                          "score": np.tile(np.arange(6), 10)})
    frame["ret"] = frame["score"] * 0.01
    assert np.isclose(rank_ic(frame, "score", "ret")["ic_mean"], 1.0)


@pytest.mark.parametrize("name", ["logistic", "lgbm", "fnn", "gru", "momentum", "reversal", "random"])
def test_every_model_trains_and_predicts(model_table, name):
    features = [c for c in model_table.columns if c.startswith("f_")]
    n = len(model_table)
    times = model_table["time"].to_numpy()
    cut1, cut2 = (np.datetime64(t) for t in model_table["time"].quantile([0.6, 0.8]))
    train = np.flatnonzero(times < cut1)
    valid = np.flatnonzero((times >= cut1) & (times < cut2))
    test = np.flatnonzero(times >= cut2)
    model = make_model(name, TINY_CONFIG, features)
    model.fit(model_table, train, valid)
    predicted = model.predict(model_table, test)
    assert len(predicted) == len(test) and n > 0
    assert predicted["p_up"].between(0, 1).all() and predicted["p_beat"].between(0, 1).all()
    if not model.is_rule:
        assert (predicted["q10"] <= predicted["q50"]).all() and (predicted["q50"] <= predicted["q90"]).all()
        part = pd.concat([model_table.iloc[test].reset_index(drop=True), predicted], axis=1)
        result = evaluate_predictions(part, top_k=(1, 5))
        assert "roc_auc" in result["up"]
