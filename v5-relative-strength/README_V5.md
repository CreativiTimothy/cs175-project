# V5: Relative-Strength Multi-Timeframe Stock Ranker

V5 is an experimental successor to V4. It does not guarantee improved results. It changes the task and evaluation so that FNN, RNN, GRU, and LSTM are not rewarded merely for predicting the market's majority direction.

## Why V4 converged

V4 predicted absolute next-day direction. Because the test set was about 54.3% up, all neural architectures found a low-risk near-constant solution around the class prior. At the 0.50 threshold, every observation became an up prediction.

## V5 changes

1. **Recommendation-aligned target**
   - Positive label: the stock's next target-bar return is greater than SPY's return on the same target date.
   - Negative label: the stock does not outperform SPY.
   - SPY is removed from recommendation candidates.

2. **Separated validation roles**
   - Earlier validation dates: model selection and early stopping.
   - Later validation dates: Platt calibration and threshold selection.

3. **Validation-selected threshold**
   - The classification threshold maximizes balanced accuracy on calibration dates.
   - V5 does not force 0.50 when calibrated probabilities cluster elsewhere.

4. **Ranking metrics**
   - Precision@1, @3, @5, and @10.
   - Average excess return and raw return among the top-ranked stocks.

5. **Collapse diagnostics each epoch**
   - Validation ROC-AUC.
   - Validation log loss.
   - Probability standard deviation.
   - Predicted-positive rate.

6. **Raw and calibrated predictions**
   - `raw_probability_outperform_spy`
   - `probability_outperform_spy`

## Installation

Copy the package contents over the existing AI_5 project:

- Add `src/models/multitimeframe_v5.py`
- Add `src/train_multitimeframe_v5.py`
- Copy `configs/v5_*.yaml` into `configs/`
- Add `tests/test_v5.py`

The package depends on existing AI_5 files:

- `src/data/multitimeframe.py`
- `src/data/preprocess.py`
- the six downloaded CSV files

## Test

```cmd
python -m compileall -q src
pytest -q tests/test_v5.py
```

## Run

Run logistic regression first:

```cmd
python -m src.train_multitimeframe_v5 --config configs/v5_logistic.yaml
```

Then the neural models:

```cmd
python -m src.train_multitimeframe_v5 --config configs/v5_fnn.yaml
python -m src.train_multitimeframe_v5 --config configs/v5_rnn.yaml
python -m src.train_multitimeframe_v5 --config configs/v5_gru.yaml
python -m src.train_multitimeframe_v5 --config configs/v5_lstm.yaml
```

## Outputs

Each output folder contains:

- `metrics.json`
- `test_predictions.csv`
- model/calibration artifacts

V5 predictions rank the probability of outperforming SPY, not merely the probability of closing up.

## Reading the result

A useful V5 model should show all of the following on development test data:

- ROC-AUC consistently above 0.50.
- Probability standard deviation materially above zero.
- Predicted-positive rate not equal to 0% or 100%.
- Precision@3 above the overall outperformance rate.
- Positive mean excess return among top-ranked stocks.

Do not unlock the final holdout until the feature set, architecture, threshold selection method, and model choice are final.
