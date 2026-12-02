# Stock AI: predicting direction, relative strength and size of stock moves

CS 175 (Project in AI), Fall 2026, Group 1

- Timothy Nguyen (timotn14)
- Jonathan Yen Tran (jonatyt1)
- Pratham Asher (pbasher)

For every stock in a universe, this project predicts:

| Output | Meaning |
|---|---|
| **P(up)** | probability the stock goes up over the next period (absolute direction) |
| **P(beat SPY)** | probability it does better than SPY over the same window (relative strength) |
| **Predicted %** | median predicted return, with a 10%-90% range |

It covers four main timeframes (30-minute, daily, weekly, monthly) and several groups of stocks: large, mid and small caps, penny stocks, the "ultra-risky" penny stocks, a "big mover" scanner (stocks with an 8%+ daily range and at least $50k traded a day), and the 100 stocks from our progress report. A side study repeats the intraday experiment with every bar size that divides the trading day (5 to 195 minutes). A Streamlit dashboard shows today's top-k list. Every model is judged out-of-sample with walk-forward testing, and a backtest that charges trading costs.

## Quick start (Windows)

Full beginner instructions are in [docs/SETUP_AND_RUN.md](docs/SETUP_AND_RUN.md). The short version, from the **Anaconda Prompt**:

```bat
cd "path\to\v7-combine-all-rework"
conda env create -f environment.yml
conda activate stockai
copy .env.example .env          &REM then paste your Alpaca keys into .env
python -m pytest                 &REM quick self-checks, no internet needed
python -m stockai all --config config/quick.yaml     &REM small run, ~20 minutes
streamlit run app/streamlit_app.py                    &REM opens the dashboard
```

For the real experiment, use `config/default.yaml` (or `scripts\run_full.cmd`) instead of the quick config.

## Documentation

| File | What it covers |
|---|---|
| [docs/SETUP_AND_RUN.md](docs/SETUP_AND_RUN.md) | installing, getting API keys, every command, the GPU PC, troubleshooting |
| [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | data, universes, features, labels, models, evaluation, limitations |
| [docs/DEMO_VIDEO_GUIDE.md](docs/DEMO_VIDEO_GUIDE.md) | a script and checklist for recording the demo video |
| `outputs/<run>/report/RESULTS.md` | the result tables (created by `python -m stockai report`) |

## Project layout

```
config/            settings files (default.yaml = full run, quick.yaml = small test run,
                   intraday_study.yaml = the bar-size side study)
stockai/           the Python package
  alpaca_client.py   talks to the Alpaca market-data API (rate limits, retries)
  download.py        downloads daily bars, 30-minute bars and news
  universe.py        point-in-time stock universes (large, penny, ...)
  bars.py            loads bars, builds weekly bars (and 15:00 snapshots for the optional pre-close mode)
  features.py        all model inputs (momentum, volatility, market, ranks ...)
  dataset.py         joins features and labels into one table per timeframe/universe
  models/            logistic, LightGBM, FNN, GRU/LSTM/RNN, rule baselines
  walkforward.py     walk-forward training and testing
  metrics.py         accuracy, AUC, IC, coverage ...
  backtest.py        top-k trading simulation with costs
  news.py            news-sentiment study (VADER)
  report.py          figures and result tables
  predict.py         final models and today's predictions
app/streamlit_app.py the dashboard
tests/             automated checks (no look-ahead, labels, folds, backtest math)
scripts/           double-click helpers for Windows
legacy_v5/         the earlier Copilot/Gemini version, kept for comparison
```

Generated folders (not in version control): `data/` (downloaded and processed data), `outputs/` (results), `models/` (trained models).

## Disclaimer

This is a class project. The predictions are probabilistic, usually only slightly better than a coin flip, and should not be used as financial advice.
