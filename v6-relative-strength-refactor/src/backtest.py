import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def performance_metrics(returns, periods_per_year=252):
    returns = pd.Series(returns).fillna(0.0)
    equity = (1.0 + returns).cumprod()
    total_return = float(equity.iloc[-1] - 1.0) if len(equity) else 0.0
    volatility = float(returns.std(ddof=1) * np.sqrt(periods_per_year)) if len(returns) > 1 else 0.0
    annualized_return = float(equity.iloc[-1] ** (periods_per_year / len(returns)) - 1.0) if len(returns) else 0.0
    sharpe = float((returns.mean() / returns.std(ddof=1)) * np.sqrt(periods_per_year)) if returns.std(ddof=1) > 0 else 0.0
    drawdown = equity / equity.cummax() - 1.0
    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": volatility,
        "sharpe_ratio_no_risk_free_rate": sharpe,
        "maximum_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "positive_day_rate": float((returns > 0).mean()) if len(returns) else 0.0,
        "number_of_days": int(len(returns)),
    }


def load_spy_returns(predictions, data_path, all_dates):
    spy = predictions[predictions["symbol"] == "SPY"].drop_duplicates("target_date").set_index("target_date")
    if not spy.empty:
        return spy["target_return"].reindex(all_dates).fillna(0.0)
    if data_path and Path(data_path).exists():
        raw = pd.read_csv(data_path)
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
        spy_raw = raw[raw["symbol"] == "SPY"].sort_values("timestamp").drop_duplicates("timestamp")
        spy_raw["target_return"] = spy_raw["close"] / spy_raw["close"].shift(1) - 1.0
        return spy_raw.set_index("timestamp")["target_return"].reindex(all_dates).fillna(0.0)
    if "excess_return" in predictions.columns and "target_return" in predictions.columns:
        implied = (predictions["target_return"] - predictions["excess_return"]).groupby(predictions["target_date"]).mean()
        return implied.reindex(all_dates).fillna(0.0)
    return pd.Series(0.0, index=all_dates)


def simulate_portfolio(
    predictions,
    all_dates,
    spy_series,
    return_col,
    top_k,
    threshold,
    cost_bps,
    fallback_to_spy,
    hold_rank_buffer=0,
):
    one_way_cost = cost_bps / 10000.0
    by_date = {
        dt: grp.sort_values("probability_up", ascending=False).reset_index(drop=True)
        for dt, grp in predictions.groupby("target_date")
    }

    prev_weights = {}
    daily_rows = []
    trade_rows = []
    total_turnover = 0.0

    for dt in all_dates:
        day_df = by_date.get(dt)
        weights = {}
        if day_df is not None:
            eligible_all = day_df[day_df["probability_up"] >= threshold].reset_index(drop=True)
            chosen_symbols = []

            if hold_rank_buffer > top_k and prev_weights:
                buffer_df = eligible_all.head(hold_rank_buffer)
                for sym in buffer_df["symbol"]:
                    if sym in prev_weights and sym != "SPY":
                        chosen_symbols.append(sym)
                        if len(chosen_symbols) >= top_k:
                            break

            for sym in eligible_all["symbol"]:
                if len(chosen_symbols) >= top_k:
                    break
                if sym not in chosen_symbols:
                    chosen_symbols.append(sym)

            slot_weight = 1.0 / top_k
            for sym in chosen_symbols:
                weights[sym] = weights.get(sym, 0.0) + slot_weight

        allocated = sum(weights.values())
        if allocated < 1.0 - 1e-9 and fallback_to_spy:
            weights["SPY"] = weights.get("SPY", 0.0) + (1.0 - allocated)

        all_syms = set(prev_weights) | set(weights)
        turnover = sum(abs(weights.get(s, 0.0) - prev_weights.get(s, 0.0)) for s in all_syms)
        total_turnover += turnover

        gross_ret = 0.0
        ret_map = dict(zip(day_df["symbol"], day_df[return_col])) if day_df is not None else {}

        for sym, w in weights.items():
            if sym == "SPY" and sym not in ret_map:
                r = float(spy_series.loc[dt])
            else:
                r = float(ret_map.get(sym, 0.0))
            gross_ret += w * r
            if sym != "SPY" or not fallback_to_spy:
                trade_rows.append({
                    "target_date": dt,
                    "symbol": sym,
                    "weight": w,
                    "gross_return": r,
                })

        net_ret = gross_ret - turnover * one_way_cost
        daily_rows.append({
            "target_date": dt,
            "gross_strategy_return": gross_ret,
            "strategy_return": net_ret,
            "turnover": turnover,
        })
        prev_weights = weights

    daily = pd.DataFrame(daily_rows).set_index("target_date")
    daily["spy_return"] = spy_series.reindex(all_dates).fillna(0.0)
    daily["excess_strategy_return"] = daily["strategy_return"] - daily["spy_return"]
    daily["strategy_equity"] = (1.0 + daily["strategy_return"]).cumprod()
    daily["spy_equity"] = (1.0 + daily["spy_return"]).cumprod()
    return daily, pd.DataFrame(trade_rows), total_turnover


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data", required=False, help="Optional raw bars CSV for SPY benchmark returns.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--probability-threshold", type=float, default=0.52)
    parser.add_argument("--transaction-cost-bps", type=float, default=5.0)
    parser.add_argument(
        "--hold-rank-buffer",
        type=int,
        default=0,
        help="Optional rank buffer (e.g., 15): keep currently held stocks while they stay inside top-N eligible ranks to cut turnover.",
    )
    parser.add_argument(
        "--execution",
        choices=["close_to_close", "open_to_close"],
        default="close_to_close",
        help="close_to_close matches next_close > close predictions & SPY benchmark; open_to_close is intraday-only.",
    )
    parser.add_argument(
        "--no-spy-fallback",
        action="store_true",
        help="Hold 0%-return cash instead of SPY when fewer than top-k stocks pass threshold.",
    )
    args = parser.parse_args()

    predictions = pd.read_csv(args.predictions, parse_dates=["target_date"])
    required = {"symbol", "target_date", "probability_up", "target_return", "executable_return"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing backtest columns: {sorted(missing)}")

    all_dates = pd.Index(sorted(predictions["target_date"].unique()), name="target_date")
    spy_series = load_spy_returns(predictions, args.data, all_dates)
    return_col = "target_return" if args.execution == "close_to_close" else "executable_return"

    daily, trades, total_turnover = simulate_portfolio(
        predictions=predictions,
        all_dates=all_dates,
        spy_series=spy_series,
        return_col=return_col,
        top_k=args.top_k,
        threshold=args.probability_threshold,
        cost_bps=args.transaction_cost_bps,
        fallback_to_spy=not args.no_spy_fallback,
        hold_rank_buffer=args.hold_rank_buffer,
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    trades.to_csv(output / "trades.csv", index=False)
    daily.reset_index().to_csv(output / "portfolio_daily.csv", index=False)

    metrics = {
        "strategy_net": performance_metrics(daily["strategy_return"]),
        "strategy_gross": performance_metrics(daily["gross_strategy_return"]),
        "spy_buy_and_hold": performance_metrics(daily["spy_return"]),
        "average_daily_turnover": float(total_turnover / max(len(all_dates), 1)),
        "total_stock_allocations": int(len(trades)),
        "settings": vars(args),
    }
    with open(output / "backtest_metrics.json", "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    plt.figure(figsize=(10, 5))
    plt.plot(daily.index, daily["strategy_equity"], label=f"Model top-{args.top_k} ({args.execution})")
    plt.plot(daily.index, daily["spy_equity"], label="SPY buy and hold")
    plt.xlabel("Target date")
    plt.ylabel("Growth of $1")
    plt.title("Historical Paper-Trading Backtest")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "equity_curve.png", dpi=200)
    plt.close()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
