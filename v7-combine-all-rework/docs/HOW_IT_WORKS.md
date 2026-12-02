# How the project works

This document explains every stage of the pipeline: what it does, why it is designed that way, and where the code lives. It is written for someone who knows supervised learning (logistic regression, neural networks) but has not built a trading pipeline before.

## 1. The pipeline at a glance

Running `python -m stockai all` executes these steps in order. Each step is also its own command.

1. **download** (`stockai/download.py`): get daily bars, 30-minute bars and news from Alpaca and save them as Parquet files under `data/<run>/raw/`.
2. **build** (`stockai/dataset.py`, `features.py`, `universe.py`): decide which stocks are candidates on each day, compute the features, attach the labels, and save one table per timeframe and universe under `data/<run>/processed/`.
3. **evaluate** (`stockai/walkforward.py`): train every model on the past, predict the next year, repeat for each test year, then score the predictions and run the trading backtest.
4. **sentiment** (`stockai/news.py`): a separate study of whether news sentiment helps.
5. **report** (`stockai/report.py`): figures and result tables for the final report.
6. **train-final** (`stockai/predict.py`): train the live models on all the data.
7. **predict** (`stockai/predict.py`): score today's stocks and write the top-k list that the dashboard shows.

Two settings files control everything: `config/default.yaml` (the full experiment) and `config/quick.yaml` (a small version for testing). Each run writes to its own folders (`data/full`, `data/quick`, ...), so the two never mix.

## 2. Data

**Source.** Alpaca's market-data API on the free Basic plan. We use the SIP feed, which has the volume of all US exchanges. (The old version used IEX, which has only about 2-3% of the volume, so its volumes and prices were unrepresentative.) The free plan allows SIP data that is at least 15 minutes old, and 200 requests per minute. `alpaca_client.py` keeps us under both limits and retries on errors.

**History.** Daily bars from 2016, 30-minute bars from December 2022 (regular trading hours only, 9:30-16:00 Eastern), and news from 29 April 2026. Alpaca's free news archive does not go back further than that date.

**Adjusted vs. raw prices.** When a company splits its stock 2-for-1, the price halves overnight even though nobody lost money. *Adjusted* prices rescale the past to remove these jumps (and dividends), so returns and features use adjusted prices. Universe filters such as "price under $5" use *raw* prices. Penny stocks often do reverse splits, which makes their adjusted historical prices meaningless as "what did it cost back then".

**Delisted stocks.** We download every symbol Alpaca knows about, including inactive ones. A penny stock that went bankrupt in 2022 is still part of the 2021 universe, as it was in real life. Ignoring such stocks (*survivorship bias*) would make every strategy look better than it really was.

## 3. Universes: which stocks are candidates on a given day

A universe is decided **point-in-time**: membership on day *d* uses only data up to day *d-1* (`universe.py`). Using "the stocks that are large today" for a backtest in 2019 would leak the future: we would only be picking companies that we already know survived and grew.

| Universe | Rule | Used by |
|---|---|---|
| `large` | the 500 most traded stocks (60-day average dollar volume) priced at least $5. Roughly an S&P 500 stand-in | 1day, 1day_open, 1week, 1month |
| `mid` | ranks 501-1500 by the same measure (priced at least $5) | 1day, 1week, 1month |
| `small` | ranks 1501-3000 by the same measure (priced at least $5) | 1day, 1week, 1month |
| `penny` | priced $0.05-$5, at least $500k traded per day on average, top 300 by dollar volume | 1day, 1day_open, 1week, 1month |
| `penny_scan` | a "big mover" scanner: priced $0.05-$5, at least $50k traded per day on average, and that day's range (high - low) / low at least 8%. Up to 1,000 stocks a day (about 300 on average) | 1day, 1day_open, 1week |
| `scan_all` | the same scanner at any price above $0.05 (about 500 a day) | 1day, 1week |
| `legacy100` | the 100 symbols from our progress report | 1day |
| `large30`, `penny30` | the top 50 of `large` and `penny` | 30min |

**Size without market caps.** Alpaca does not provide market capitalization, so size is approximated by how much money trades in a stock each day. The two are closely related, but some heavily traded mid-size companies end up in `large` and some quiet large companies in `mid`.

**The scanner universes and look-ahead.** `penny_scan` and `scan_all` use the *decision day's own* range. That day's high and low are final at 16:00, and every timeframe that uses these universes decides at or after the close (1day at the close, 1day_open in the evening, 1week at the end of the week), so this is information a trader really has at decision time. The price and dollar-volume rules still use only data up to the day before. The code refuses to combine these universes with a timeframe that decides earlier (30-minute bars, preclose). Set `range_window: 5` in the config to require an 8% *average* range over the last five days instead; that picks stocks that are habitually volatile rather than stocks that are moving today.

**Ultra-risky slice.** Inside `penny`, a stock counts as *ultra* on a given day if it trades under $1 or moved 50% or more in a single day during the last five days. Results are reported separately for this slice, and the dashboard can filter it in or out.

Only ordinary common stock is eligible. ETFs, warrants, preferred shares, units and blank-check (SPAC) shells are filtered out by name and symbol pattern. SPY, QQQ and IWM are downloaded only as market context.

## 4. Timeframes and how each trade happens

A prediction is only useful if you could have traded on it. Each timeframe therefore defines exactly when the decision is made and when the trade enters and exits. The label is the return of that exact trade.

| Timeframe | Features use | Buy | Sell |
|---|---|---|---|
| `1day` | today's full bar (close at 16:00) | today's close | next trading day's close |
| `1day_open` | today's full bar | next trading day's open | that same day's close |
| `1week` | the week through Friday | Monday's open | Friday's close |
| `1month` | the month through its last trading day | the next month's first open | that month's last close |
| `30min` | the 30-minute bar that just ended | the next bar's open | that bar's close |
| `5min` ... `195min` (side study) | the N-minute bar that just ended | the next bar's open | that bar's close |

Notes:

- `1day` matches the label from our progress report. It is slightly idealized, because in practice you have to submit the order a little before 16:00. `1day_open` is fully realistic (decide in the evening, trade the next morning), but it misses the overnight gap, which is where much of a stock's move happens.
- A third daily mode, `preclose`, is in the code. It uses the day as of 15:00 (built from 30-minute bars), buys at 15:30 and sells at the next close. This is the most realistic version for illiquid penny stocks under the free plan's 15-minute delay. It is off by default because it needs 30-minute bars for every stock in the universe, which is slow to download on the free plan. To try it, uncomment `1day_preclose` in `config/default.yaml`.
- The 30-minute model never holds overnight. The last bar of the day (15:30-16:00) is only used as an exit.
- `1month` has only 12 trades a year, so seven test years give 84 periods. Its accuracy and IC numbers are still based on many stocks per month, but its backtest is noisy. Monthly features use windows of up to 12 months, because the data starts in 2016.
- **Other intraday bar sizes.** `download --minutes` keeps a 1-minute archive (`data/full/raw/bars_1min`) for `large30`, `penny30` and `penny_scan50`. Any bar size that divides the 390-minute session (5, 15, 30, 65, 78, 130 or 195 minutes) is built from it (`bars.aggregate_minutes`), with feature windows scaled to cover about one, two and five days. `config/intraday_study.yaml` runs these bar sizes as a side study. With the free plan's 15-minute delay they cannot be traded live, but they would be with a paid data plan.
- If a stock skipped a trading day (halted, delisted), that row has no label and is dropped from training and scoring.

## 5. Labels: what the models predict

For each row (a stock at a decision time) the table holds:

| Column | Definition |
|---|---|
| `ret` | log return of the trade: ln(exit price / entry price) |
| `ret_spy` | SPY's log return over the same window |
| `excess` | `ret - ret_spy` |
| `y_up` | 1 if `ret > 0` (absolute direction) |
| `y_beat` | 1 if `ret > ret_spy` (relative strength) |

Log returns are used because they add up over time and are more symmetric than percentages, which helps with very volatile penny stocks. The dashboard converts them back to percentages.

## 6. Features: what the models see

All features are computed in `features.py`, about 80-90 per table. Every feature is a ratio or a log, never a raw price, so a $3 stock and a $300 stock are comparable. The prefix tells you which family a feature belongs to:

| Prefix | Family | Examples |
|---|---|---|
| `f_` | the stock's own price and volume | today's return and gap; candle shape (body, wicks, where the close sits in the range); momentum over 2-250 periods; volatility (5/20/60); ATR; RSI; distance from moving averages and from 20/60/250-period highs and lows; biggest up/down move recently; volume vs. its average; dollar volume; price level; up/down streak |
| `f_m_` | market context | SPY, QQQ and IWM returns, momentum and volatility; small caps vs. large caps; market breadth (share of the universe that rose); average and dispersion of universe returns |
| (relative) | stock vs. market | relative strength vs. SPY over several windows; rolling beta and correlation with SPY |
| `f_x_` | cross-sectional ranks | percentile rank of the key features among all candidates that day (0 = lowest, 1 = highest) |
| `f_d_` | daily context (30-minute model only) | the stock's daily momentum, volatility and trend as of the previous day |
| `f_c_` | calendar | day of week, turn of the month, time-of-day slot (30-minute model) |
| (intraday) | 30-minute model only | return since the open, distance from the day's VWAP, high and low |

Design rules that keep the features honest:

- **No look-ahead.** A feature for decision time *t* only uses bars that are finished at *t*. Rolling statistics such as volatility and moving averages are shifted so they cover the bars *before* the current one. `tests/test_features.py` enforces this: it scrambles all future data and checks that no past feature changes.
- **Cross-sectional ranks** matter because the task is ranking stocks against each other on the same day. A rank says "this stock has the highest momentum today", whatever the overall market is doing.
- **Missing values** (for example a 250-day high for a stock listed six months ago) stay missing. LightGBM handles them natively; the other models fill them with the training median.

## 7. Models

All learned models predict all five outputs: P(up), P(beat SPY), and the 10th, 50th and 90th percentiles of the return. The percentiles are the "range" shown in the dashboard: about 80% of real outcomes should fall between the 10th and 90th percentile.

| Model | File | What it is and why it is here |
|---|---|---|
| Logistic / Ridge | `models/baselines.py` | Two logistic regressions (up, beat) and a ridge regression (return), with strong L2 regularization. The range comes from the spread of validation errors. A simple, hard-to-overfit baseline |
| LightGBM | `models/lgbm.py` | Gradient-boosted decision trees: 2 classifiers + 3 quantile regressors with early stopping. Usually the strongest method on tabular data |
| FNN | `models/neural.py` | Multi-task feed-forward network: a shared trunk (256-128-64, LayerNorm, GELU, dropout) with three heads. Loss = BCE(up) + BCE(beat) + pinball loss (the standard loss for quantiles). Trained with AdamW and early stopping |
| GRU (LSTM, RNN optional) | `models/neural.py` | Reads the stock's last 20 feature vectors as a sequence, then combines its summary with the current features. Tests whether the order of recent days carries extra information |
| Ensemble | `walkforward.py` | Average of logistic, LightGBM, FNN and GRU. Averaging models that make different mistakes usually beats each one |
| Momentum rule | `models/baselines.py` | Rank by medium-term momentum (classic "winners keep winning") |
| Reversal rule | `models/baselines.py` | Rank by the negative of today's return ("losers bounce back") |
| Random | `models/baselines.py` | Random scores. Anything that cannot beat this has no skill |

Training details that matter:

- **Standardization and clipping.** Features are standardized with training-set statistics and clipped to ±5 standard deviations, so one crazy penny-stock day cannot dominate a neural network.
- **Return targets** are winsorized (the most extreme 0.5% at each end is capped) before scaling, for the same reason.
- **LightGBM minimum size.** Daily returns are so noisy that early stopping sometimes picks only one or two trees. Those tiny models give every stock nearly the same score. We retrain with at least 50 trees in that case.
- **GPU.** The neural networks use an NVIDIA GPU automatically when PyTorch can see one. Everything also runs on a CPU.

## 8. Evaluation: how we know whether it works

### Walk-forward testing

Financial data changes over time, so random train/test splits are invalid: they let the model learn from 2024 to predict 2023. Instead, for each test year Y (for example 2019 to 2025 for daily data):

1. **Training data:** everything before Y, except the last 10% of those dates.
2. **Validation data:** that last 10%, used only for early stopping and the logistic model's error spread.
3. **Embargo:** two periods are left out between training and validation, and between validation and test, so that no trade window overlaps the next set.
4. **Test data:** year Y. The model never saw it.

Every model is retrained for every test year. All reported metrics come from these out-of-sample predictions.

### The 2026 holdout

Everything from 1 January 2026 onward is excluded from the walk-forward runs. We used the walk-forward results to make design decisions, so those results are slightly optimistic. The holdout is the final, untouched test: `python -m stockai evaluate --holdout` trains on everything before 2026 and tests on 2026 once, at the end.

### Metrics

| Metric | What it tells you | "Good" for daily stock data |
|---|---|---|
| Accuracy vs. majority guess | share of correct up/down calls, compared with always guessing the more common outcome ("up" for large caps, "down" for penny stocks) | beating the majority guess at all is hard; AUC is more informative |
| ROC-AUC | how well the probabilities rank winners above losers; 0.5 = coin flip | 0.51-0.53 is realistic; 0.55+ is very strong |
| Brier score, log loss | quality of the probabilities themselves (lower is better) | compare against the baseline models |
| Precision@k | of the top-k picks each day, how many went up / beat SPY | compare with the base rate |
| Rank IC | the average daily Spearman correlation between the score and the realized return, with a t-statistic | IC 0.02-0.05 is useful in practice; a t-stat above 2 is unlikely to be luck |
| MAE, out-of-sample R² | error of the predicted return vs. simply predicting 0% | R² near 0 is normal; returns are mostly noise |
| Range coverage | share of real returns inside the predicted 10%-90% range | should be close to 0.80 |

### Backtest

`backtest.py` turns the predictions into a simple strategy. Each period it buys the top k stocks (10 by default) by a chosen score, with equal money in each, enters and exits at the label's prices, and pays a cost on both sides, a rough estimate of the bid-ask spread: 0.05% per side for large caps, 0.1% for mid caps, 0.2% for small caps, 0.5% for penny stocks and 1% for the scanner universes. It is compared with:

- **SPY** over exactly the same holding windows.
- **Equal weight**: buying every candidate, which is what picking at random earns on average.

The gap between the strategy (before costs) and equal weight is the model's stock-picking skill. Costs then decide whether that skill is tradable. A bootstrap over periods gives confidence intervals, and a "skill t-statistic" tests whether the picks really beat the average candidate.

For the close-to-close `1day` timeframe, one day's exit is the next day's entry. A stock that stays in the top k is simply kept, and only the replaced positions pay costs. In practice 60-90% of the top 10 changes every day, so this saves less than you might expect. The other timeframes end every trade with an exit (next open, Friday close, end of a 30-minute bar), so they pay the full round trip every period.

**Gross vs. net and the breakeven cost.** Real costs depend on your broker, order type and the stock, so the report shows both sides: the equity figures draw each model before costs (thin line) and after costs (thick line), and the cost table replays the same picks at 0, 0.5%, 1%, 2% and 4% per side. It also finds the **breakeven cost**: the cost per side at which the strategy's total profit drops to zero (and the cost at which it only matches SPY). If your real spread plus commission is below that number, the picks would have made money. Because the picks do not depend on the cost, net = gross - 2 x cost x turnover, and the breakeven is found by a simple bisection search.

Simplifications: no market impact (we assume you can trade any size at that price), no shorting, and the same capital every period.

### Transfer experiment

`large_to_penny` trains on large caps and tests on penny stocks over the same years, and `penny_to_large` does the reverse. This tells us whether the two kinds of stocks follow the same patterns.

## 9. News sentiment study

Each headline and summary is scored with VADER, a rule-based sentiment model from -1 (negative) to +1 (positive). An article counts toward the first decision time (16:00 on a trading day) that is at or after its publication time, so news from after the close counts toward the next day. Per stock-day we compute the article count and the average, maximum and minimum sentiment, plus the share of positive articles.

Because the free news archive starts on 29 April 2026, there is far too little history to train the main models with news. The study therefore reports, from May 2026 on:

- the IC between average sentiment and the next-day return,
- average returns by sentiment bucket,
- LightGBM with vs. without the news features on the same dates.

This period overlaps the 2026 holdout, so treat it as a separate, exploratory analysis. The dashboard also shows recent headlines and sentiment next to each pick.

## 10. Live predictions and the dashboard

`train-final` trains logistic, LightGBM and FNN on all the data (the last 10% of dates is used for early stopping). `predict` downloads the newest bars, rebuilds the most recent features, and saves, for every timeframe and universe:

- `outputs/<run>/predictions/<timeframe>_<universe>.csv`: one row per stock and model, plus the ensemble average.
- a `.json` file with the "as of" time and plain-English trading instructions.

The dashboard (`app/streamlit_app.py`) reads those files and has five pages:

- **Today's picks:** sort by P(beat SPY), P(up), predicted return, or a combination; filter by price, volume and ultra-risky status; a button re-runs `predict`.
- **Stock detail:** a candlestick chart, this stock's past out-of-sample predictions vs. what really happened, and recent headlines with sentiment.
- **Model results:** metric tables and report figures, for walk-forward or holdout.
- **Backtest lab:** re-run the backtest with your own k, costs, score and stock slice.
- **About.**

Free-plan data is 15 minutes delayed. Run the daily prediction after about 16:16 Eastern so today's close is included.

## 11. What changed from the earlier (Copilot/Gemini) version

| Problem in V5 (`legacy_v5/`) | What this version does |
|---|---|
| IEX feed (a small share of real volume) | SIP feed, all exchanges |
| A fixed list of 100 stocks that exist today (survivorship bias) | point-in-time universes that include delisted stocks |
| Decisions tuned on the same period they were tested on | walk-forward testing plus an untouched 2026 holdout |
| Models collapsing to "always up" | early stopping on validation data, balanced metrics (AUC, IC), and comparison with the majority-class guess |
| Only relative strength, no size of move | P(up), P(beat SPY) and a predicted return with a range, from one model |
| Large caps only, daily only | large, penny and ultra-risky stocks; 30-minute, daily and weekly timeframes |
| No trading costs | per-side costs by universe, with gross vs. net reported |

## 12. Limitations and honest expectations

- **Markets are close to efficient.** For large caps, an AUC of 0.51-0.53 and an IC of about 0.02 is what published research and our results show. That is real but small, and daily trading costs can absorb it.
- **Penny stocks are more predictable but hard to trade.** The strongest penny-stock signal is that stocks with big recent swings (high volatility, a huge one-day jump) tend to fall afterwards. This is the documented "lottery stock" / low-volatility anomaly. Part of it is *volatility drag*: a stock that goes +50% then -33% ends where it started, but its log returns average negative. The models are much better at spotting losers to avoid than winners to buy. Because shorting penny stocks is expensive or impossible, and their spreads are wide, a long-only top-k strategy still loses money after costs.
- **The costs are estimates.** Real penny-stock spreads can be far wider than 0.5%, especially for sub-$1 stocks and outside regular hours.
- **Symbol reuse.** Tickers are sometimes reassigned to new companies (for example BBBY). Alpaca keys bars by symbol, so a few histories may join two companies.
- **News history is short** (since April 2026), so sentiment conclusions are tentative.
- **The 30-minute model** has only a few years of history, and its universe is kept small (50 stocks) so it can be downloaded on the free plan.
