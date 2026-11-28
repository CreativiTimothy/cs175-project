# Stock Direction AI — Multi-Timeframe Excess-Return & Pattern Geometry Pipeline

Supervised machine-learning pipeline for predicting next-day stock and ETF direction across a 100-symbol US equity universe (`configs/symbols_100.txt`), comparing **Logistic Regression**, **FNN**, **RNN**, **GRU**, and **LSTM** models with multi-seed ensembling and turnover-aware backtesting.

> **Disclaimer:** Educational research project (COMPSCI 175). Historical backtests and probability rankings are not financial advice.

---

## Key Features & Pipeline Architecture

* **115 Scale-Invariant Features per Bar (`src/data/preprocess.py`):**
  * 96 trailing candlestick geometry, multi-horizon log-return, support/resistance range-location, log-slope, convergence, volatility/ATR, and volume features.
  * 2 volatility-adjusted return channels (`vol_adj_return_1`, `vol_adj_return_5`) to normalize momentum across high-beta and low-beta tickers.
  * 11 trailing `SPY` market-regime and relative-strength features (`spy_return_1/5/10/20`, `spy_volatility_10/20`, `spy_range_location_20`, `rel_spy_return_1/5/10/20`).
  * 6 daily cross-sectional percentile ranks (`cs_rank_*`) comparing each stock against all other symbols on the exact same timestamp.
  * Strict training-only `StandardScaler` fit with `[-10, 10]` outlier clipping to prevent earnings/volume spikes from destabilizing training.
* **Flexible Target Modes (`data.target_mode`):**
  * `excess_spy` *(recommended)*: predicts whether a stock beats `SPY` tomorrow (`stock_return - spy_return > 0`), removing shared macro market drift and excluding `SPY` as a target symbol (99 target stocks, `137,076` examples).
  * `absolute`: predicts raw next-day direction (`next_close > close`, 100 symbols, `138,465` examples).
  * `intraday` / `excess_intraday`: predicts Open-to-Close return (`next_close / next_open - 1`) or Open-to-Close relative to `SPY`.
* **Leak-Free Multi-Timeframe Synchronization (`src/data/multitimeframe.py`):**
  * Combines `1week` (since 2005) and `1day` (since 2016) bars using completed-bar timestamps (`available_at = timestamp + duration`) with zero look-ahead.
  * Zero-pads unavailable higher-frequency bars and passes an explicit timeframe availability mask (`context_mask`) so pre-2024 daily history is never discarded.
  * Strict chronological splits: `70%` Train / `15%` Validation / `15%` Test prior to `final_holdout_start: "2026-01-02"`, plus a locked `2026-01-02+` Final Holdout split (`21,978` examples).
* **Anti-Collapse Training & Validation Thresholding (`src/train_multitimeframe_models.py`, `src/metrics.py`):**
  * `AdamW` + cosine learning-rate decay + gradient clipping (`max_norm = 1.0`).
  * 5-epoch warmup (`min_epochs: 5`) before checkpoint selection (`selection_metric: loss` or `roc_auc`) to avoid saving noisy untrained Epoch 1–2 checkpoints.
  * Non-degenerate validation threshold search (`find_best_accuracy_threshold`) that maximizes accuracy while requiring at least `8%` minority-class predictions, preventing trivial always-up collapse.
  * Logs `accuracy`, `always_up_baseline`, `predicted_up_rate`, `top_decile_up_accuracy`, `roc_auc`, `brier`, `log_loss`, `confusion_matrix`, and `decision_threshold`.
* **Multi-Seed / Multi-Architecture Ensembling (`src/ensemble.py`):**
  * Averages predicted probabilities across multiple runs/seeds to reduce initialization variance.
* **Turnover-Aware Backtesting (`src/backtest.py`):**
  * Charges transaction fees (`--transaction-cost-bps`, default `5.0` bps one-way) strictly on net daily portfolio turnover.
  * Supports `--hold-rank-buffer` (e.g., `15`) to keep currently held stocks while they stay inside the top-N eligible ranks, slashing daily turnover and fee drag.
  * Supports `--execution close_to_close` (default, matching `SPY` buy-and-hold) or `--execution open_to_close`, plus `--no-spy-fallback` (hold cash instead of `SPY` in unfilled slots).

---

## 1. Environment Setup & Verification

Activate the project environment (e.g. Conda `cs175`):

```powershell
conda activate cs175
```

### Verify All Files & Unit Tests

Run syntax compilation and the full `pytest` suite from the repository root:

```powershell
python -m compileall -q src tests scripts
pytest -v
```

*(If `pytest` reports `No module named src`, run `python -m pytest -v` instead.)*

---

## 2. Data Acquisition

Create a `.env` file in the repository root with your Alpaca Market Data API credentials:

```env
ALPACA_API_KEY=your_key_here
ALPACA_SECRET_KEY=your_secret_here
ALPACA_DATA_FEED=iex
```

Validate symbols and download `1week` and `1day` bars (resumable in batches):

```powershell
python scripts/validate_symbol_universe.py --symbols-file configs/symbols_100.txt
python -m src.data.bulk_alpaca_downloader --symbols-file configs/symbols_100.txt --timeframe 1Week --start 2005-01-01 --end 2026-11-27 --output data/raw/1week.csv
python -m src.data.bulk_alpaca_downloader --symbols-file configs/symbols_100.txt --timeframe 1Day --start 2016-01-01 --end 2026-11-27 --output data/raw/1day.csv
```

*(For quick synthetic pipeline smoke tests only—never for reported results—you can run `python scripts/generate_demo_data.py`.)*

---

## 3. Configuration Guide (`configs/`)

| Config File(s) | Model Type | Target Mode | Purpose |
| :--- | :--- | :--- | :--- |
| `multitimeframe_fnn_excess_spy.yaml` (+ `_seed123`, `_seed999`, `_seed7`, `_seed2026`) | FNN (13,073 params) | `excess_spy` | Primary regularized 1week + 1day FNN suite (5-seed ensemble) |
| `multitimeframe_gru_excess_spy.yaml` (+ `_seed123`, `_seed999`) | GRU (15,233 params) | `excess_spy` | Regularized 1week + 1day GRU suite |
| `multitimeframe_lstm_excess_spy.yaml` | LSTM (16,241 params) | `excess_spy` | Regularized 1week + 1day LSTM |
| `multitimeframe_rnn_excess_spy.yaml` | RNN (13,217 params) | `excess_spy` | Regularized 1week + 1day vanilla RNN |
| `multitimeframe_logistic_excess_spy.yaml` | Logistic Regression | `excess_spy` | Convex linear baseline with `C` grid search |
| `multitimeframe_fnn_auc_seed42/123/999.yaml` | FNN | `excess_spy` | Ablation using `selection_metric: roc_auc` |
| `multitimeframe_{fnn,gru,lstm,rnn,logistic}.yaml` | Multi-timeframe | `absolute` | Raw next-day direction comparison (`1week` + `1day`) |
| `daily_fnn.yaml`, `daily_fnn_summary.yaml`, `daily_lstm.yaml`, `daily_lstm_sequence.yaml`, `daily_regression.yaml`, `weekly_fnn.yaml`, `intraday_30min_fnn.yaml` | Single-timeframe | `absolute` | Single-timeframe experiments via `src.train` |

---

## 4. Training Models

### Multi-Timeframe (`excess_spy` Recommended Suite)

Train any multi-timeframe model with `src.train_multitimeframe_models`:

```powershell
# Linear baseline
python -m src.train_multitimeframe_models --config configs/multitimeframe_logistic_excess_spy.yaml

# Neural architectures (seed 42)
python -m src.train_multitimeframe_models --config configs/multitimeframe_fnn_excess_spy.yaml
python -m src.train_multitimeframe_models --config configs/multitimeframe_gru_excess_spy.yaml
python -m src.train_multitimeframe_models --config configs/multitimeframe_lstm_excess_spy.yaml
python -m src.train_multitimeframe_models --config configs/multitimeframe_rnn_excess_spy.yaml

# Additional FNN seeds for 5-seed ensemble
python -m src.train_multitimeframe_models --config configs/multitimeframe_fnn_excess_spy_seed123.yaml
python -m src.train_multitimeframe_models --config configs/multitimeframe_fnn_excess_spy_seed999.yaml
python -m src.train_multitimeframe_models --config configs/multitimeframe_fnn_excess_spy_seed7.yaml
python -m src.train_multitimeframe_models --config configs/multitimeframe_fnn_excess_spy_seed2026.yaml
```

> **Final Holdout (`2026-01-02+`):** Add `--unlock-holdout` to any `src.train_multitimeframe_models` command **only after** model selection is finalized. This writes `final_holdout_predictions.csv` and `final_holdout_metrics.json` without editing YAML files.

### Single-Timeframe Models & Baselines

```powershell
python -m src.baselines --config configs/daily_fnn_summary.yaml
python -m src.train --config configs/daily_fnn_summary.yaml
```

---

## 5. Ensembling (`src/ensemble.py`)

Average probabilities across the 5 FNN seeds (2025 Test split):

```powershell
python -m src.ensemble --predictions outputs/multitimeframe_fnn_excess_spy_seed42/test_predictions.csv outputs/multitimeframe_fnn_excess_spy_seed123/test_predictions.csv outputs/multitimeframe_fnn_excess_spy_seed999/test_predictions.csv outputs/multitimeframe_fnn_excess_spy_seed7/test_predictions.csv outputs/multitimeframe_fnn_excess_spy_seed2026/test_predictions.csv --output-dir outputs/ensemble_fnn_5seeds
```

Cross-architecture ensemble (FNN + GRU + LSTM + RNN, seed 42):

```powershell
python -m src.ensemble --predictions outputs/multitimeframe_fnn_excess_spy_seed42/test_predictions.csv outputs/multitimeframe_gru_excess_spy_seed42/test_predictions.csv outputs/multitimeframe_lstm_excess_spy_seed42/test_predictions.csv outputs/multitimeframe_rnn_excess_spy_seed42/test_predictions.csv --output-dir outputs/ensemble_all_arch_seed42
```

For the locked 2026 Final Holdout ensemble (after running the 5 seeds with `--unlock-holdout`), pass `--filename final_holdout_predictions.csv`:

```powershell
python -m src.ensemble --predictions outputs/multitimeframe_fnn_excess_spy_seed42/final_holdout_predictions.csv outputs/multitimeframe_fnn_excess_spy_seed123/final_holdout_predictions.csv outputs/multitimeframe_fnn_excess_spy_seed999/final_holdout_predictions.csv outputs/multitimeframe_fnn_excess_spy_seed7/final_holdout_predictions.csv outputs/multitimeframe_fnn_excess_spy_seed2026/final_holdout_predictions.csv --output-dir outputs/ensemble_fnn_5seeds --filename final_holdout_predictions.csv
```

---

## 6. Backtesting (`src/backtest.py`)

### Key Flags

* `--top-k 5`: equal-weight top-5 stocks per day.
* `--probability-threshold <float>`: minimum `probability_up` required to enter/hold a position (typically read from `metrics.json`'s `decision_threshold`).
* `--hold-rank-buffer 15`: keep currently held stocks while they stay inside the top-15 eligible ranks to reduce daily turnover and fee drag (`0` disables buffering).
* `--transaction-cost-bps 5.0`: one-way transaction cost in basis points (`5.0` bps = `0.05%` per buy/sell on net turnover).
* `--execution close_to_close`: matches `next_close > close` predictions and `SPY` buy-and-hold (use `open_to_close` for intraday-only execution).
* `--no-spy-fallback`: hold 0%-return cash in unfilled slots instead of defaulting to `SPY`.

### PowerShell Backtest Commands

```powershell
# 2025 Test — Unbuffered Top-5
python -m src.backtest --predictions outputs/ensemble_fnn_5seeds/test_predictions.csv --data data/raw/1day.csv --output outputs/ensemble_fnn_5seeds/backtest_active --top-k 5 --probability-threshold ((Get-Content outputs/ensemble_fnn_5seeds/metrics.json | ConvertFrom-Json).decision_threshold) --no-spy-fallback

# 2025 Test — Buffered Top-5 (Buffer 15)
python -m src.backtest --predictions outputs/ensemble_fnn_5seeds/test_predictions.csv --data data/raw/1day.csv --output outputs/ensemble_fnn_5seeds/backtest_buffered --top-k 5 --hold-rank-buffer 15 --probability-threshold ((Get-Content outputs/ensemble_fnn_5seeds/metrics.json | ConvertFrom-Json).decision_threshold) --no-spy-fallback

# 2026 Final Holdout — Buffered Top-5 (uses validation-tuned threshold from metrics.json)
python -m src.backtest --predictions outputs/ensemble_fnn_5seeds/final_holdout_predictions.csv --data data/raw/1day.csv --output outputs/ensemble_fnn_5seeds/holdout_backtest_buffered --top-k 5 --hold-rank-buffer 15 --probability-threshold ((Get-Content outputs/ensemble_fnn_5seeds/metrics.json | ConvertFrom-Json).decision_threshold) --no-spy-fallback
```

*(macOS/Linux Bash equivalent for extracting the threshold: `THRESH=$(python -c "import json; print(json.load(open('outputs/ensemble_fnn_5seeds/metrics.json'))['decision_threshold'])")` then pass `--probability-threshold "$THRESH"`.)*

---

## 7. Evaluation Plots, Live Inference & Dashboard

Generate confusion matrix, ROC curve, and probability calibration plots for any run directory:

```powershell
python -m src.evaluate --run-dir outputs/ensemble_fnn_5seeds
```

Rank the latest market bars (single-timeframe checkpoints):

```powershell
python -m src.predict_latest --run-dir outputs/rich_summary_fnn_seed42 --config configs/daily_fnn_summary.yaml
```

Launch the Streamlit dashboard to inspect daily probability rankings:

```powershell
streamlit run dashboard/app.py
```

---

## 8. Reference Results Summary (`excess_spy`, `1week` + `1day`)

| Split & Model / Strategy | Acc (Base Rate) | ROC-AUC | Net Return | Gross Return | Net Sharpe | Max Drawdown | Avg Daily Turnover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2025 Test (176d) — `SPY` Buy & Hold** | — (59.09% up) | — | 33.81% | 33.81% | 3.51 | -5.08% | 0.00 |
| **2025 Test — Logistic (`excess_spy`)** | — | — | 16.23% | 16.34% | 1.21 | -14.75% | 0.01 |
| **2025 Test — FNN Seed 42 (Active)** | 49.93% (49.31%) | 0.5158 | 80.17% | 100.75% | 3.67 | -5.26% | 1.23 |
| **2025 Test — GRU Seed 42 (Active)** | 51.04% (49.31%) | 0.5094 | 57.66% | 66.34% | 3.35 | -9.05% | 0.61 |
| **2025 Test — 5-Seed FNN Ensemble (Active)** | 50.76% (49.31%) | 0.5114 | 38.52% | 54.20% | 2.23 | -9.07% | 1.22 |
| **2025 Test — 5-Seed FNN Ensemble (Buffer 15)** | 50.76% (49.31%) | 0.5114 | **66.05%** | **73.13%** | **3.47** | -6.45% | 0.48 |
| **2026 Holdout (222d) — `SPY` Buy & Hold** | — (50.45% up) | — | 7.96% | 7.96% | 0.69 | -8.88% | 0.00 |
| **2026 Holdout — 5-Seed FNN Ensemble (Active)** | 50.51% (49.37%) | 0.5042 | -6.86% | 6.47% | -0.16 | -20.97% | 1.20 |
| **2026 Holdout — 5-Seed FNN Ensemble (Buffer 15)** | **50.51%** (49.37%) | 0.5042 | 3.03% | 7.82% | 0.26 | -15.02% | 0.41 |
