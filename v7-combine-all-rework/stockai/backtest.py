"""Simulated trading ("paper trading" on history).

Rule, each period (day / week / 30 minutes):
    1. rank the candidate stocks by a score (p_up, p_beat, or predicted return)
    2. buy the top k with equal money, at the entry price used by the labels
    3. sell at the exit price; pay the trading cost on the way in and out
The strategy return for the period is the average return of the k picks minus
the trading cost. Compounding these period returns gives the equity curve.

Costs depend on whether holding windows touch each other:
    carry_over=False  every period ends with an exit (next-open, weekly and
                      30-minute trades), so all k positions pay cost on the way
                      in and out: 2 x cost per period.
    carry_over=True   the daily close-to-close trade: today's exit is
                      tomorrow's entry, so a stock that stays in the top k is
                      simply kept and pays nothing. Only the replaced share of
                      the portfolio is sold and bought: 2 x cost x turnover.

Benchmarks, over exactly the same holding windows:
    SPY            holding the S&P 500 ETF
    equal weight   buying every candidate in the universe (what a random
                   pick earns on average, before costs)
The difference between the strategy (before costs) and equal weight is the
model's stock-picking skill; costs then decide whether the skill is tradable.
The "breakeven cost" answers that directly: the cost per side at which the
strategy's profit drops to zero (or to SPY's return). If your real spread
and commissions are below it, the picks would have made money.

Simplifications (also discussed in the docs): no slippage beyond the fixed
cost, no limit on position size versus the stock's volume, and positions are
sized as if each period started with the same capital.
"""

import numpy as np
import pandas as pd


def period_returns(predictions, score, k, cost_bps, carry_over=False):
    """Per-period strategy and benchmark simple returns."""
    data = predictions.dropna(subset=["ret", score]).copy()
    data["simple"] = np.expm1(data["ret"])
    data = data.sort_values(["time", score], ascending=[True, False])
    picks = data.groupby("time", sort=False).head(k)

    cost = cost_bps / 10000.0
    by_time = picks.groupby("time")
    result = pd.DataFrame({
        "gross": by_time["simple"].mean(),
        "names": by_time["simple"].size(),
    })
    if carry_over:
        # Share of today's picks that were not held yesterday (1.0 on the first day).
        held = picks.groupby("time", sort=True)["symbol"].agg(frozenset)
        previous = held.shift(1)
        turnover = [len(now - before) / max(len(now), 1) if isinstance(before, frozenset) else 1.0
                    for now, before in zip(held, previous)]
        result["turnover"] = pd.Series(turnover, index=held.index).reindex(result.index)
    else:
        result["turnover"] = 1.0
    result["net"] = result["gross"] - 2 * cost * result["turnover"]
    result["spy"] = np.expm1(data.groupby("time")["ret_spy"].first())
    result["equal_weight"] = data.groupby("time")["simple"].mean()
    result["equal_weight_net"] = result["equal_weight"] - 2 * cost
    return result.reset_index()


def performance(returns, periods_per_year):
    """Summary statistics for one series of period returns."""
    returns = pd.Series(returns).dropna()
    if returns.empty:
        return {}
    growth = np.log1p(returns.clip(lower=-0.999)).sum()
    years = len(returns) / periods_per_year
    equity = np.exp(np.log1p(returns.clip(lower=-0.999)).cumsum())
    drawdown = equity / np.maximum.accumulate(equity) - 1
    std = returns.std(ddof=1)
    return {
        "total_return": float(np.expm1(growth)),
        "annualized_return": float(np.expm1(growth / years)) if years > 0 else np.nan,
        "annualized_volatility": float(std * np.sqrt(periods_per_year)),
        "sharpe": float(returns.mean() / std * np.sqrt(periods_per_year)) if std > 0 else np.nan,
        "max_drawdown": float(drawdown.min()),
        "hit_rate": float((returns > 0).mean()),
        "periods": int(len(returns)),
    }


def bootstrap_mean_ci(differences, samples=2000, seed=0):
    """95% confidence interval for the mean of a series by resampling periods."""
    values = pd.Series(differences).dropna().to_numpy()
    if len(values) < 10:
        return {}
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
    standard_error = values.std(ddof=1) / np.sqrt(len(values))
    return {"mean": float(values.mean()), "ci_low": float(np.quantile(means, 0.025)),
            "ci_high": float(np.quantile(means, 0.975)),
            "t_stat": float(values.mean() / standard_error) if standard_error > 0 else np.nan}


def _log_growth(returns):
    return float(np.log1p(np.clip(returns, -0.999, None)).sum())


def net_at_cost(periods, cost_bps):
    """Net period returns if the cost per side were cost_bps (same picks and
    turnover; the picks do not depend on the cost)."""
    return periods["gross"] - 2 * cost_bps / 10000.0 * periods["turnover"]


def breakeven_cost(periods, target="zero"):
    """The cost per side, in basis points, at which the strategy stops paying.

    target="zero": the net return over the whole test period is 0 (the
                   strategy neither makes nor loses money).
    target="spy":  the net return equals simply holding SPY.
    Higher costs lower the net return smoothly, so a bisection search finds
    the crossing point. Returns NaN when the strategy loses even at zero cost."""
    goal = 0.0 if target == "zero" else _log_growth(periods["spy"].to_numpy())
    gross, turnover = periods["gross"].to_numpy(), periods["turnover"].to_numpy()
    profit = lambda bps: _log_growth(gross - 2 * bps / 10000.0 * turnover) - goal
    if profit(0.0) <= 0:
        return np.nan
    low, high = 0.0, 10000.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if profit(middle) > 0 else (low, middle)
    return float(low)


def run_backtest(predictions, score, k, cost_bps, periods_per_year, bootstrap_samples=2000, carry_over=False,
                 cost_sweep=()):
    periods = period_returns(predictions, score, k, cost_bps, carry_over)
    stats = {
        "settings": {"score": score, "top_k": k, "cost_bps_per_side": cost_bps, "carry_over": carry_over,
                     "average_turnover": float(periods["turnover"].mean())},
        "strategy_net": performance(periods["net"], periods_per_year),
        "strategy_gross": performance(periods["gross"], periods_per_year),
        "spy": performance(periods["spy"], periods_per_year),
        "equal_weight": performance(periods["equal_weight"], periods_per_year),
        "equal_weight_net": performance(periods["equal_weight_net"], periods_per_year),
        # Selection skill: picks versus the average candidate, both before costs.
        "skill_vs_equal_weight": bootstrap_mean_ci(periods["gross"] - periods["equal_weight"], bootstrap_samples),
        # What a trader actually cares about: after costs versus SPY.
        "net_vs_spy": bootstrap_mean_ci(periods["net"] - periods["spy"], bootstrap_samples),
        # How much trading cost the picks can survive.
        "breakeven": {"zero_bps": breakeven_cost(periods, "zero"), "spy_bps": breakeven_cost(periods, "spy")},
        # Net annual return (CAGR) at other cost levels, e.g. {"0": 0.8, "50": 0.3, ...}.
        "cost_sweep": {str(bps): performance(net_at_cost(periods, bps), periods_per_year).get("annualized_return", np.nan)
                       for bps in cost_sweep},
    }
    return periods, stats
