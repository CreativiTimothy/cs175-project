# Setup and running guide (beginner friendly)

This guide assumes Windows 10/11. Mac and Linux steps are the same except where noted. Every command goes in the **Anaconda Prompt** (Start menu → type "Anaconda Prompt") unless stated otherwise.

## 1. One-time setup

### 1.1 Install Anaconda

If the Anaconda Prompt is not in your Start menu, install Anaconda from https://www.anaconda.com/download (default options are fine).

### 1.2 Open the project folder

```bat
cd "C:\Users\<you>\...\Project\v7-combine-all-rework"
```

Tip: in File Explorer, open the `v7-combine-all-rework` folder, click the address bar, copy the path, and paste it after `cd ` (keep the quotes, because the path has spaces). Typing `dir` should now list `README.md`, `stockai`, `config` and so on.

### 1.3 Create the Python environment

An *environment* is a private copy of Python with exactly the packages this project needs, so it cannot clash with other projects.

```bat
conda env create -f environment.yml
conda activate stockai
```

The first command takes 5-10 minutes. Afterwards your prompt starts with `(stockai)`. **Run `conda activate stockai` every time you open a new Anaconda Prompt.**

Check that it worked:

```bat
python -c "import lightgbm, torch, streamlit; print('ok', torch.__version__)"
```

### 1.4 Add your Alpaca API keys

1. Log in at https://alpaca.markets. On the paper-trading dashboard, find **API Keys** and generate a key. You get a *Key ID* and a *Secret Key*; the secret is shown only once.
2. In the project folder, copy the example file:
   ```bat
   copy .env.example .env
   ```
3. Open `.env` in Notepad (`notepad .env`) and replace the placeholders:
   ```
   ALPACA_API_KEY=PK...your key id...
   ALPACA_SECRET_KEY=...your secret...
   ```
4. Save and close. `.env` is listed in `.gitignore`, so it is never committed. Don't email it or paste it anywhere.

The free Basic plan is enough. The project uses the SIP feed with a 16-minute delay, which the free plan allows.

### 1.5 Run the self-checks

```bat
python -m pytest
```

Before any run you should see `21 passed, 5 skipped`. These tests use made-up data (no internet needed). They check that features never look into the future, that labels match the intended trades, that train/validation/test periods never overlap, and that the backtest arithmetic is right. The 5 skipped tests open each dashboard page; they run (`26 passed`) once the quick run has produced results.

## 2. The quick run (do this first)

```bat
python -m stockai all --config config/quick.yaml
```

Or double-click `scripts\run_quick.cmd`. The quick run uses a few years of data and small universes (60 large caps, 40 penny stocks). It checks that everything works on your machine in about 20-25 minutes, most of it downloading. Here is what it prints, step by step:

| Step | Example output | Meaning |
|---|---|---|
| download | `Downloading raw daily bars for 6,3xx symbols ...` | gets the daily bars of every US stock (needed to decide the universes point-in-time) |
| | `large 161 distinct symbols, 60 per day on average` | universe sizes |
| | `30-minute bars 2025Q1: 60 days, ~24 symbols per day` | intraday bars for the 30-minute model |
| build | `saved 1day_large.parquet: 73,920 rows, 80 features, up rate 0.507` | one table per timeframe/universe. "Up rate" is how often stocks went up |
| evaluate | `lgbm fold 2025: train ... / test ... rows, 3s, AUC(up) 0.52` | one line per model per test year |
| | a results table | out-of-sample accuracy, AUC, IC, coverage for every model |
| sentiment | `sentiment IC +0.04 (t=0.58)` | the news study |
| report | `Report written to ...outputs\quick\report` | figures and RESULTS.md |
| train-final, predict | `top by P(beat SPY): ...` | today's picks |

Results end up in:

- `outputs\quick\report\RESULTS.md` and `*.png`: tables and figures
- `outputs\quick\walkforward\<timeframe>\<universe>\`: raw predictions, metrics JSON, `summary.csv`
- `outputs\quick\predictions\`: today's picks (CSV + JSON)

## 3. The dashboard

```bat
streamlit run app/streamlit_app.py
```

Or double-click `scripts\start_dashboard.cmd`. Your browser opens http://localhost:8501. Choose the run (quick or full) at the top of the sidebar. To stop the dashboard, close the window or press `Ctrl + C` in the prompt.

If the browser does not open by itself, go to http://localhost:8501 manually.

**Sharing results with teammates:** `python -m stockai report` also writes `outputs\full\report\results.html`, one interactive page (about 15 MB) with every timeframe/universe in a dropdown and an after/before-costs toggle. Send it via Google Drive or OneDrive; it opens offline in any browser, with no Python needed. For the live picks, run the dashboard and share your screen.

## 4. The full run (the real experiment)

```bat
python -m stockai all --config config/default.yaml
```

Or double-click `scripts\run_full.cmd`. This uses daily data from 2016; large, mid and small caps, penny stocks and the two "big mover" scanner universes; daily, weekly and monthly timeframes; the 30-minute model; all seven models, two transfer experiments, and the news study since April 2026. Expected time on an i7-14700 without a GPU:

| Step | Time (first run) |
|---|---|
| download | about 60-75 minutes (about 2.7 GB; mostly the news and 30-minute bars) |
| build | about 2 minutes |
| evaluate | about 105 minutes (most of it the GRU and FNN) |
| sentiment, report, train-final, predict | about 20 minutes |

The download only happens once; after that, `download --update` takes 1-2 minutes, so a complete re-run is about 2 hours. On the RTX 4060 PC (section 6) the neural networks train several times faster.

Every step can be resumed. If something stops halfway (closed window, network error), run the same command again. Downloads continue where they stopped, and models that already have saved predictions are skipped (add `--force` to `evaluate` to retrain them).

You can also run the steps one at a time, which is handy when changing things:

```bat
python -m stockai download   --config config/default.yaml
python -m stockai build      --config config/default.yaml
python -m stockai evaluate   --config config/default.yaml
python -m stockai sentiment  --config config/default.yaml
python -m stockai report     --config config/default.yaml
python -m stockai train-final --config config/default.yaml
python -m stockai predict    --config config/default.yaml
```

`--config config/default.yaml` is the default, so you can leave it out for the full run.

Useful options:

```bat
python -m stockai evaluate --timeframe 1day --universe penny        & REM only one table
python -m stockai evaluate --models lgbm,fnn --force                & REM retrain only these models
python -m stockai evaluate --timeframe 1day --models lstm,rnn       & REM add LSTM/RNN to the comparison
python -m stockai predict --timeframe 1day --universe large         & REM refresh one list of picks
python -m stockai predict --no-update                               & REM re-score without downloading
```

### Side study: other intraday bar sizes (optional)

The 1-minute archive lets you test any bar size that divides the 6.5-hour trading day (5, 15, 30, 65, 78, 130, 195 minutes). It is not part of the normal run because it adds a few hours:

```bat
python -m stockai download --only-minutes --config config/intraday_study.yaml   & REM about 1-2 hours, about 1-2 GB
python -m stockai build    --config config/intraday_study.yaml --timeframe 15min
python -m stockai evaluate --config config/intraday_study.yaml --timeframe 15min --models logistic,lgbm,momentum,reversal,random
python -m stockai report
```

The results appear next to the others in `outputs\full` and in the dashboard.

### The 2026 holdout (do this once, at the end)

After you have finished all design changes, run:

```bat
python -m stockai evaluate --holdout
python -m stockai report --holdout
```

This trains on everything before 2026 and tests on 2026 data the models have never been evaluated on. Report these numbers as the final test. If you change the design after seeing them, they stop being a fair test.

## 5. Daily use: getting today's picks

The free plan's data is 15 minutes delayed, so:

- **1day** (buy at the close, sell at the next close): run after about 16:16 Eastern (13:16 Pacific) to include today's close. Strictly speaking you would then trade at the next session. The model is trained for the close-to-close trade, so treat the list as "stocks with an edge for tomorrow".
- **1day_open**: run any time in the evening; buy at the next open, sell at that close.
- **1week**: run on the weekend; buy Monday's open, sell Friday's close.
- **30min**: refresh during market hours; each prediction is for the next 30-minute bar.

In the dashboard, open **Today's picks → Refresh data and predictions → Run predict now**, or run `python -m stockai predict` in the prompt. Updating takes about 1-2 minutes.

## 6. Training on the GPU PC (RTX 4060)

The neural networks (FNN, GRU, LSTM, RNN) train several times faster on the GPU. LightGBM and logistic regression use the CPU either way.

1. Copy the whole `v7-combine-all-rework` folder to the GPU PC, including `.env` and, to skip downloading again, the `data\` folder. A USB drive or OneDrive works.
2. Install Anaconda and create the environment as in section 1.3.
3. Replace the CPU build of PyTorch with the CUDA build:
   ```bat
   conda activate stockai
   pip uninstall -y torch
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   The last line should print `True NVIDIA GeForce RTX 4060`. If it prints `False`, update the NVIDIA driver (GeForce Experience or nvidia.com/drivers) and try again.
4. Run the pipeline as usual. The code uses the GPU automatically when one is available.
5. Copy the `outputs\` and `models\` folders back to the other PC if you want to show the results there.

With a GPU you can afford bigger recurrent models. In `config/default.yaml`, raise `models.recurrent.max_train_rows` (e.g. to 3000000) and `max_epochs`, and add `lstm` to `models.enabled` and `models.ensemble`.

## 7. Changing settings

Everything is in `config/default.yaml`, and each setting has a comment. Common edits:

- **Universe sizes**: `universes.large.top_n`, `universes.penny.top_n`.
- **Which models run**: `models.enabled`. Which go into the ensemble: `models.ensemble`. Which are used for live picks: `models.final`.
- **Trading costs**: `evaluation.cost_bps_per_side` (1 basis point = 0.01%).
- **Top-k in the backtest**: `evaluation.backtest_top_k`.
- **Pre-close daily mode**: uncomment the `1day_preclose` block.

After changing data or feature settings, re-run `build` and then `evaluate --force`. After changing only model settings, `evaluate --force` is enough.

To make your own variant without touching the defaults, create `config/my_test.yaml`:

```yaml
extends: default.yaml
run_name: my_test
universes:
  penny:
    top_n: 100
```

Its results go to `outputs\my_test`, and it shows up in the dashboard's run selector.

## 8. Docker (optional)

If Docker Desktop is installed, you can run the project without Anaconda:

```bat
docker build -t stockai .
docker run --rm -it --env-file .env -v "%cd%/data:/app/data" -v "%cd%/outputs:/app/outputs" -v "%cd%/models:/app/models" stockai python -m stockai all --config config/quick.yaml
docker run --rm -it --env-file .env -p 8501:8501 -v "%cd%/data:/app/data" -v "%cd%/outputs:/app/outputs" -v "%cd%/models:/app/models" stockai
```

The second command runs the pipeline, and the third starts the dashboard at http://localhost:8501.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `'conda' is not recognized` | Use the **Anaconda Prompt**, not the normal Command Prompt or PowerShell. The `scripts\*.cmd` files find conda on their own |
| `No module named stockai` | Run commands from the `v7-combine-all-rework` folder (the one that contains `stockai\`), and activate the environment first |
| `Alpaca keys not found` | `.env` is missing or still holds the placeholders (section 1.4). The file must be named exactly `.env`, not `.env.txt`. In Explorer, turn on View → File name extensions to check |
| `Alpaca error 401/403` | Wrong or regenerated keys: paste them again. A message about SIP means your plan cannot access SIP: set `alpaca.feed: iex` in the config |
| `429` messages or a slow download | The rate limit; the code waits and retries automatically. Lower `alpaca.parallel_requests` if it happens constantly |
| Download interrupted | Run the same command again; it resumes |
| `MemoryError` during build/evaluate | Close other programs, or lower `universes.*.top_n`, or lower `models.lgbm.max_train_rows` / `models.recurrent.max_train_rows` |
| Dashboard says "No predictions yet" | Run `train-final` and then `predict` for that run, or pick the other run in the sidebar |
| Dashboard port already in use | `streamlit run app/streamlit_app.py --server.port 8502` |
| Tests fail after you edited code | Read the test's name and message: they describe which rule was broken (for example a feature that uses future data) |
