@echo off
setlocal
python -m src.train_multitimeframe_v5 --config configs\v5_logistic.yaml || exit /b 1
python -m src.train_multitimeframe_v5 --config configs\v5_fnn.yaml || exit /b 1
python -m src.train_multitimeframe_v5 --config configs\v5_rnn.yaml || exit /b 1
python -m src.train_multitimeframe_v5 --config configs\v5_gru.yaml || exit /b 1
python -m src.train_multitimeframe_v5 --config configs\v5_lstm.yaml || exit /b 1
echo V5 model runs complete.
