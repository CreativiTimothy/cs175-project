"""
V5 stock-ranking trainer.

Key changes from V4:
1. Predicts whether each stock outperforms SPY on the next target bar.
2. Removes SPY itself from candidate rows.
3. Separates validation dates into early-stopping/tuning and calibration parts.
4. Saves raw and calibrated probabilities.
5. Selects the classification threshold on calibration dates only.
6. Reports ranking diagnostics (Precision@K and top-K excess return).
7. Keeps the final holdout locked unless explicitly enabled in the config.
"""

import argparse
import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.multitimeframe import prepare_multitimeframe_data
from src.models.multitimeframe_v5 import V5MultiTimeframeModel

DIRECT_FEATURES = [
    "open_prev_close_log", "high_prev_close_log", "low_prev_close_log",
    "close_return_1", "body_log", "open_to_high_log", "open_to_low_log",
    "range_log", "upper_wick_fraction", "lower_wick_fraction",
    "body_fraction", "close_location", "open_location", "bullish_bar",
    "volume_change_1",
]


class MultiDataset(Dataset):
    def __init__(self, target, context, labels):
        self.target = torch.as_tensor(target, dtype=torch.float32)
        self.context = torch.as_tensor(context, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.target[index], self.context[index], self.labels[index]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def relabel_and_filter(target, context, metadata, benchmark="SPY"):
    """Create a cross-sectional label: stock next return > SPY next return."""
    metadata = metadata.copy().reset_index(drop=True)
    dates = pd.to_datetime(metadata["target_date"], utc=True)
    metadata["target_date"] = dates
    benchmark_rows = metadata[metadata["symbol"] == benchmark]
    benchmark_map = benchmark_rows.groupby("target_date")["target_return"].first()
    metadata["benchmark_return"] = metadata["target_date"].map(benchmark_map)
    metadata["excess_return"] = metadata["target_return"] - metadata["benchmark_return"]
    usable = metadata["benchmark_return"].notna() & (metadata["symbol"] != benchmark)
    positions = np.flatnonzero(usable.to_numpy())
    filtered_meta = metadata.loc[usable].reset_index(drop=True)
    labels = (filtered_meta["excess_return"] > 0).astype(np.float32).to_numpy()
    return target[positions], context[positions], labels, filtered_meta


def split_validation_by_date(meta, calibration_fraction=0.33):
    dates = pd.to_datetime(meta["target_date"], utc=True)
    unique_dates = np.array(sorted(dates.unique()))
    cut = min(
        max(1, int(len(unique_dates) * (1.0 - calibration_fraction))),
        len(unique_dates) - 1,
    )
    tuning_dates = set(unique_dates[:cut])
    tuning_mask = dates.isin(tuning_dates).to_numpy()
    return tuning_mask, ~tuning_mask


def choose_threshold(labels, probabilities):
    """Choose a threshold on calibration data using balanced accuracy."""
    candidates = np.unique(
        np.r_[np.linspace(0.30, 0.70, 161), probabilities]
    )
    rows = []
    for threshold in candidates:
        predicted = (probabilities >= threshold).astype(int)
        rows.append(
            (
                balanced_accuracy_score(labels, predicted),
                -abs(predicted.mean() - labels.mean()),
                float(threshold),
            )
        )
    return max(rows)[2]


def metrics(labels, probabilities, threshold):
    predicted = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "predicted_positive_rate": float(predicted.mean()),
        "probability_mean": float(np.mean(probabilities)),
        "probability_std": float(np.std(probabilities)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def ranking_metrics(meta, probabilities, top_values=(1, 3, 5, 10)):
    frame = meta.copy()
    frame["probability_up"] = probabilities
    rows = {}
    for k in top_values:
        selected = (
            frame.sort_values(["target_date", "probability_up"], ascending=[True, False])
            .groupby("target_date", sort=False)
            .head(k)
        )
        rows[f"precision_at_{k}"] = float((selected["excess_return"] > 0).mean())
        rows[f"mean_excess_return_at_{k}"] = float(selected["excess_return"].mean())
        rows[f"mean_raw_return_at_{k}"] = float(selected["target_return"].mean())
        rows[f"positions_at_{k}"] = int(len(selected))
    return rows


def save_predictions(meta, raw_probability, calibrated_probability, threshold, path):
    frame = meta.copy()
    frame["raw_probability_outperform_spy"] = raw_probability
    frame["probability_outperform_spy"] = calibrated_probability
    # Keep probability_up for compatibility with the existing backtester/UI.
    frame["probability_up"] = calibrated_probability
    frame["direction"] = (frame["excess_return"] > 0).astype(int)
    frame["predicted_direction"] = (
        calibrated_probability >= threshold
    ).astype(int)
    frame.to_csv(path, index=False)


def neural_scores(model, loader, device):
    model.eval()
    values = []
    with torch.no_grad():
        for target, context, _ in loader:
            values.append(model(target.to(device), context.to(device)).cpu().numpy())
    return np.concatenate(values)


def platt_from_scores(scores, labels):
    calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    calibrator.fit(scores.reshape(-1, 1), labels.astype(int))
    return calibrator


def prepare_v5(config, output):
    raw = prepare_multitimeframe_data(config, output)
    benchmark = config["data"].get("benchmark_symbol", "SPY")
    values = {}
    for split in ("train", "validation", "test", "holdout"):
        values[split] = relabel_and_filter(
            getattr(raw, f"target_{split}"),
            getattr(raw, f"context_{split}"),
            getattr(raw, f"meta_{split}"),
            benchmark,
        )
    return raw, values


def train_logistic(config, raw, values, output):
    tr_t, tr_c, y_train, meta_train = values["train"]
    va_t, va_c, y_validation, meta_validation = values["validation"]
    te_t, te_c, y_test, meta_test = values["test"]
    ho_t, ho_c, y_holdout, meta_holdout = values["holdout"]

    X_train = tr_c.reshape(len(tr_c), -1)
    X_validation = va_c.reshape(len(va_c), -1)
    X_test = te_c.reshape(len(te_c), -1)
    X_holdout = ho_c.reshape(len(ho_c), -1)
    scaler = StandardScaler().fit(X_train)
    X_train, X_validation, X_test, X_holdout = (
        scaler.transform(X_train), scaler.transform(X_validation),
        scaler.transform(X_test), scaler.transform(X_holdout)
    )
    tune_mask, calibration_mask = split_validation_by_date(
        meta_validation,
        float(config["training"].get("calibration_fraction", 0.33)),
    )

    candidates = config["model"].get(
        "c_values", [0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0]
    )
    tuning_rows = []
    for C in candidates:
        candidate = LogisticRegression(
            C=float(C), solver="liblinear", max_iter=4000, random_state=42
        )
        candidate.fit(X_train, y_train.astype(int))
        probability = candidate.predict_proba(X_validation[tune_mask])[:, 1]
        tuning_rows.append(
            {
                "C": float(C),
                "roc_auc": float(roc_auc_score(y_validation[tune_mask], probability)),
                "log_loss": float(log_loss(y_validation[tune_mask], probability)),
            }
        )
    tuning = pd.DataFrame(tuning_rows).sort_values(
        ["roc_auc", "log_loss"], ascending=[False, True]
    )
    tuning.to_csv(output / "c_tuning_results.csv", index=False)
    best_C = float(tuning.iloc[0]["C"])

    model = LogisticRegression(
        C=best_C, solver="liblinear", max_iter=4000, random_state=42
    )
    model.fit(
        np.concatenate([X_train, X_validation[tune_mask]]),
        np.concatenate([y_train, y_validation[tune_mask]]).astype(int),
    )
    calibration_scores = model.decision_function(X_validation[calibration_mask])
    calibrator = platt_from_scores(
        calibration_scores, y_validation[calibration_mask]
    )
    calibration_probability = calibrator.predict_proba(
        calibration_scores.reshape(-1, 1)
    )[:, 1]
    threshold = choose_threshold(y_validation[calibration_mask], calibration_probability)

    test_scores = model.decision_function(X_test)
    raw_test = model.predict_proba(X_test)[:, 1]
    calibrated_test = calibrator.predict_proba(test_scores.reshape(-1, 1))[:, 1]
    results = {
        "model": "logistic",
        "target": "outperform_spy",
        "best_C": best_C,
        "test": metrics(y_test, calibrated_test, threshold),
        "ranking": ranking_metrics(meta_test, calibrated_test),
    }
    save_predictions(meta_test, raw_test, calibrated_test, threshold, output / "test_predictions.csv")
    joblib.dump(
        {"scaler": scaler, "model": model, "calibrator": calibrator, "threshold": threshold},
        output / "model.joblib",
    )
    (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

    if config.get("evaluation", {}).get("unlock_final_holdout", False):
        scores = model.decision_function(X_holdout)
        raw_probability = model.predict_proba(X_holdout)[:, 1]
        calibrated = calibrator.predict_proba(scores.reshape(-1, 1))[:, 1]
        save_predictions(
            meta_holdout, raw_probability, calibrated, threshold,
            output / "final_holdout_predictions.csv",
        )


def train_neural(config, raw, values, output):
    seed_everything(int(config["project"].get("seed", 42)))
    tr_t, tr_c, y_train, meta_train = values["train"]
    va_t, va_c, y_validation, meta_validation = values["validation"]
    te_t, te_c, y_test, meta_test = values["test"]
    ho_t, ho_c, y_holdout, meta_holdout = values["holdout"]
    tune_mask, calibration_mask = split_validation_by_date(
        meta_validation,
        float(config["training"].get("calibration_fraction", 0.33)),
    )

    batch_size = int(config["training"].get("batch_size", 128))
    train_loader = DataLoader(MultiDataset(tr_t, tr_c, y_train), batch_size, shuffle=True)
    tune_loader = DataLoader(
        MultiDataset(va_t[tune_mask], va_c[tune_mask], y_validation[tune_mask]),
        batch_size,
    )
    calibration_loader = DataLoader(
        MultiDataset(va_t[calibration_mask], va_c[calibration_mask], y_validation[calibration_mask]),
        batch_size,
    )
    test_loader = DataLoader(MultiDataset(te_t, te_c, y_test), batch_size)
    holdout_loader = DataLoader(MultiDataset(ho_t, ho_c, y_holdout), batch_size)

    direct_indices = [raw.feature_names.index(name) for name in DIRECT_FEATURES]
    mc = config["model"]
    model = V5MultiTimeframeModel(
        model_type=mc["type"],
        feature_count=len(raw.feature_names),
        timeframe_count=len(raw.timeframe_names),
        direct_indices=direct_indices,
        projection_size=int(mc.get("projection_size", 16)),
        hidden_size=int(mc.get("hidden_size", 32)),
        context_hidden=int(mc.get("context_hidden", 128)),
        fusion_hidden=int(mc.get("fusion_hidden", 32)),
        dropout=float(mc.get("dropout", 0.30)),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(
        f"V5 model={mc['type']}; parameters="
        f"{sum(p.numel() for p in model.parameters()):,}; device={device}"
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"].get("learning_rate", 0.0001)),
        weight_decay=float(config["training"].get("weight_decay", 0.001)),
    )
    best_state, best_auc, best_loss, stale = None, -np.inf, np.inf, 0
    patience = int(config["training"].get("patience", 12))

    for epoch in range(1, int(config["training"].get("epochs", 80)) + 1):
        model.train()
        losses = []
        for target, context, labels in train_loader:
            optimizer.zero_grad()
            logits = model(target.to(device), context.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        tune_scores = neural_scores(model, tune_loader, device)
        tune_probability = 1.0 / (1.0 + np.exp(-tune_scores))
        tune_auc = roc_auc_score(y_validation[tune_mask], tune_probability)
        tune_loss = log_loss(y_validation[tune_mask], tune_probability)
        tune_std = float(np.std(tune_probability))
        tune_up_rate = float((tune_probability >= 0.5).mean())
        print(
            f"Epoch {epoch:03d} train={np.mean(losses):.6f} "
            f"val_logloss={tune_loss:.6f} val_auc={tune_auc:.6f} "
            f"prob_std={tune_std:.6f} predicted_positive={tune_up_rate:.3f}"
        )

        improved = tune_auc > best_auc + 1e-4 or (
            abs(tune_auc - best_auc) <= 1e-4 and tune_loss < best_loss - 1e-4
        )
        if improved:
            best_auc, best_loss, stale = tune_auc, tune_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                print("Early stopping on validation ROC-AUC/log loss")
                break

    model.load_state_dict(best_state)
    calibration_scores = neural_scores(model, calibration_loader, device)
    calibrator = platt_from_scores(
        calibration_scores, y_validation[calibration_mask]
    )
    raw_calibration = 1.0 / (1.0 + np.exp(-calibration_scores))
    calibrated_calibration = calibrator.predict_proba(
        calibration_scores.reshape(-1, 1)
    )[:, 1]
    threshold = choose_threshold(
        y_validation[calibration_mask], calibrated_calibration
    )

    test_scores = neural_scores(model, test_loader, device)
    raw_test = 1.0 / (1.0 + np.exp(-test_scores))
    calibrated_test = calibrator.predict_proba(test_scores.reshape(-1, 1))[:, 1]
    results = {
        "model": mc["type"],
        "target": "outperform_spy",
        "validation_raw_roc_auc": float(
            roc_auc_score(y_validation[calibration_mask], raw_calibration)
        ),
        "test": metrics(y_test, calibrated_test, threshold),
        "ranking": ranking_metrics(meta_test, calibrated_test),
    }
    save_predictions(meta_test, raw_test, calibrated_test, threshold, output / "test_predictions.csv")
    torch.save(model.state_dict(), output / "best_model.pt")
    joblib.dump(
        {"calibrator": calibrator, "threshold": threshold},
        output / "calibration.joblib",
    )
    (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

    if config.get("evaluation", {}).get("unlock_final_holdout", False):
        scores = neural_scores(model, holdout_loader, device)
        raw_probability = 1.0 / (1.0 + np.exp(-scores))
        calibrated = calibrator.predict_proba(scores.reshape(-1, 1))[:, 1]
        save_predictions(
            meta_holdout, raw_probability, calibrated, threshold,
            output / "final_holdout_predictions.csv",
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    output = Path(config["project"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    raw, values = prepare_v5(config, output)
    model_type = config["model"]["type"]
    if model_type == "logistic":
        train_logistic(config, raw, values, output)
    else:
        train_neural(config, raw, values, output)


if __name__ == "__main__":
    main()
