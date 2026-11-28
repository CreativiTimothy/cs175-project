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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.multitimeframe import prepare_multitimeframe_data
from src.metrics import classification_metrics, find_best_accuracy_threshold
from src.models.multitimeframe import MultiTimeframeModel

DIRECT = [
    "open_prev_close_log", "high_prev_close_log", "low_prev_close_log", "close_return_1", "body_log",
    "open_to_high_log", "open_to_low_log", "range_log", "upper_wick_fraction", "lower_wick_fraction",
    "body_fraction", "close_location", "open_location", "bullish_bar", "volume_change_1",
]


class DS(Dataset):
    def __init__(self, t, c, m, y):
        self.t = torch.tensor(t, dtype=torch.float32)
        self.c = torch.tensor(c, dtype=torch.float32)
        self.m = torch.tensor(m, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.t[i], self.c[i], self.m[i], self.y[i]


def predict_probs(model, loader, device):
    model.eval()
    values = []
    with torch.no_grad():
        for t, c, m, _ in loader:
            logits = model(t.to(device), c.to(device), m.to(device))
            values.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(values)


def logistic(config, data, output, unlock_holdout=False):
    Xtr = np.hstack([data.context_train.reshape(len(data.context_train), -1), data.mask_train])
    Xv = np.hstack([data.context_validation.reshape(len(data.context_validation), -1), data.mask_validation])
    Xte = np.hstack([data.context_test.reshape(len(data.context_test), -1), data.mask_test])
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xv, Xte = scaler.transform(Xtr), scaler.transform(Xv), scaler.transform(Xte)

    rows = []
    for C in config["model"].get("c_values", [0.0001, 0.001, 0.01, 0.1, 1.0]):
        m = LogisticRegression(C=C, solver="liblinear", max_iter=4000)
        m.fit(Xtr, data.y_train.astype(int))
        p = m.predict_proba(Xv)[:, 1]
        rows.append({
            "C": C,
            "roc_auc": roc_auc_score(data.y_validation, p),
            "log_loss": log_loss(data.y_validation, p),
        })
    table = pd.DataFrame(rows).sort_values(["roc_auc", "log_loss"], ascending=[False, True])
    table.to_csv(output / "c_tuning_results.csv", index=False)

    best_C = float(table.iloc[0].C)
    val_model = LogisticRegression(C=best_C, solver="liblinear", max_iter=4000)
    val_model.fit(Xtr, data.y_train.astype(int))
    threshold = find_best_accuracy_threshold(data.y_validation, val_model.predict_proba(Xv)[:, 1])

    model = LogisticRegression(C=best_C, solver="liblinear", max_iter=4000)
    model.fit(np.r_[Xtr, Xv], np.r_[data.y_train, data.y_validation].astype(int))
    probability = model.predict_proba(Xte)[:, 1]

    frame = data.meta_test.copy()
    frame["probability_up"] = probability
    frame["predicted_direction"] = (probability >= threshold).astype(int)
    frame.to_csv(output / "test_predictions.csv", index=False)

    metrics = classification_metrics(data.y_test, probability, threshold=threshold)
    metrics["best_C"] = best_C
    metrics["decision_threshold"] = threshold
    with open(output / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    joblib.dump({"scaler": scaler, "model": model, "threshold": threshold}, output / "model.joblib")
    print(json.dumps(metrics, indent=2))

    if unlock_holdout or config.get("evaluation", {}).get("unlock_final_holdout", False):
        Xho = np.hstack([data.context_holdout.reshape(len(data.context_holdout), -1), data.mask_holdout])
        ho_prob = model.predict_proba(scaler.transform(Xho))[:, 1]
        ho_frame = data.meta_holdout.copy()
        ho_frame["probability_up"] = ho_prob
        ho_frame["predicted_direction"] = (ho_prob >= threshold).astype(int)
        ho_frame.to_csv(output / "final_holdout_predictions.csv", index=False)
        ho_metrics = classification_metrics(data.y_holdout, ho_prob, threshold=threshold)
        ho_metrics["best_C"] = best_C
        ho_metrics["decision_threshold"] = threshold
        with open(output / "final_holdout_metrics.json", "w", encoding="utf-8") as f:
            json.dump(ho_metrics, f, indent=2)
        print("FINAL HOLDOUT")
        print(json.dumps(ho_metrics, indent=2))


def neural(config, data, output, unlock_holdout=False):
    seed = int(config["project"].get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    indices = [data.feature_names.index(n) for n in DIRECT if n in data.feature_names]
    mc = config["model"]
    model = MultiTimeframeModel(
        mc["type"],
        len(data.feature_names),
        len(data.timeframe_names),
        indices,
        mc.get("projection_size", 16),
        mc.get("hidden_size", 32),
        mc.get("context_hidden", 128),
        mc.get("fusion_hidden", 32),
        mc.get("dropout", 0.35),
    ).to(device)
    print(f"Model={mc['type']}; parameters={sum(p.numel() for p in model.parameters()):,}; device={device}")

    tc = config["training"]
    bs = int(tc.get("batch_size", 256))
    tr = DataLoader(DS(data.target_train, data.context_train, data.mask_train, data.y_train), bs, shuffle=True)
    va = DataLoader(DS(data.target_validation, data.context_validation, data.mask_validation, data.y_validation), bs)
    te = DataLoader(DS(data.target_test, data.context_test, data.mask_test, data.y_test), bs)

    epochs = int(tc.get("epochs", 100))
    patience = int(tc.get("patience", 15))
    min_epochs = int(tc.get("min_epochs", 5))
    selection_metric = str(tc.get("selection_metric", "loss")).lower()
    if selection_metric not in {"roc_auc", "loss"}:
        raise ValueError("training.selection_metric must be 'loss' or 'roc_auc'")

    lossfn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(tc.get("learning_rate", 3e-4)),
        weight_decay=float(tc.get("weight_decay", 1e-2)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best = None
    best_epoch = 0
    best_val_loss = float("inf")
    best_val_auc = -1.0
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tl = []
        for t, c, m, y in tr:
            opt.zero_grad()
            loss = lossfn(model(t.to(device), c.to(device), m.to(device)), y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl.append(loss.item())
        scheduler.step()

        model.eval()
        vl = []
        v_probs = []
        with torch.no_grad():
            for t, c, m, y in va:
                logits = model(t.to(device), c.to(device), m.to(device))
                vl.append(lossfn(logits, y.to(device)).item())
                v_probs.append(torch.sigmoid(logits).cpu().numpy())

        v_loss = float(np.mean(vl))
        v_auc = float(roc_auc_score(data.y_validation, np.concatenate(v_probs)))
        print(f"Epoch {epoch:03d} train={np.mean(tl):.6f} val_loss={v_loss:.6f} val_auc={v_auc:.4f}")

        # Ignore noisy untrained warmup epochs completely before starting checkpoint selection.
        if epoch < min_epochs:
            continue

        if selection_metric == "roc_auc":
            improved = (best is None) or (v_auc > best_val_auc + 1e-5)
        else:
            improved = (best is None) or (v_loss < best_val_loss - 1e-6)

        if improved:
            best = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_val_loss = v_loss
            best_val_auc = v_auc
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(
                    f"Early stopping (best epoch={best_epoch:03d}, "
                    f"val_loss={best_val_loss:.6f}, val_auc={best_val_auc:.4f})"
                )
                break

    if best is None:
        best = copy.deepcopy(model.state_dict())
        best_epoch = epochs

    model.load_state_dict(best)
    val_probs = predict_probs(model, va, device)
    threshold = find_best_accuracy_threshold(data.y_validation, val_probs)

    test_probs = predict_probs(model, te, device)
    frame = data.meta_test.copy()
    frame["probability_up"] = test_probs
    frame["predicted_direction"] = (test_probs >= threshold).astype(int)
    frame.to_csv(output / "test_predictions.csv", index=False)

    metrics = classification_metrics(data.y_test, test_probs, threshold=threshold)
    metrics["decision_threshold"] = threshold
    metrics["selection_metric"] = selection_metric
    metrics["best_epoch"] = best_epoch
    metrics["best_val_auc"] = best_val_auc
    metrics["best_val_loss"] = best_val_loss
    with open(output / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    torch.save({"state_dict": model.state_dict(), "threshold": threshold, "best_epoch": best_epoch}, output / "best_model.pt")
    print(json.dumps(metrics, indent=2))

    if unlock_holdout or config.get("evaluation", {}).get("unlock_final_holdout", False):
        ho = DataLoader(DS(data.target_holdout, data.context_holdout, data.mask_holdout, data.y_holdout), bs)
        ho_probs = predict_probs(model, ho, device)
        ho_frame = data.meta_holdout.copy()
        ho_frame["probability_up"] = ho_probs
        ho_frame["predicted_direction"] = (ho_probs >= threshold).astype(int)
        ho_frame.to_csv(output / "final_holdout_predictions.csv", index=False)
        ho_metrics = classification_metrics(data.y_holdout, ho_probs, threshold=threshold)
        ho_metrics["decision_threshold"] = threshold
        ho_metrics["best_epoch"] = best_epoch
        with open(output / "final_holdout_metrics.json", "w", encoding="utf-8") as f:
            json.dump(ho_metrics, f, indent=2)
        print("FINAL HOLDOUT")
        print(json.dumps(ho_metrics, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--unlock-holdout",
        action="store_true",
        help="Evaluate on the locked final holdout split (2026-01-02+) without editing the YAML config.",
    )
    args = ap.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    output = Path(config["project"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    data = prepare_multitimeframe_data(config, output)
    if config["model"]["type"] == "logistic":
        logistic(config, data, output, unlock_holdout=args.unlock_holdout)
    else:
        neural(config, data, output, unlock_holdout=args.unlock_holdout)


if __name__ == "__main__":
    main()
