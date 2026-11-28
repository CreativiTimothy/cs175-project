import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.multitimeframe import prepare_multitimeframe_data
from src.metrics import classification_metrics, find_best_accuracy_threshold
from src.models.multitimeframe import MultiTimeframeModel

DIRECT_NAMES = [
    "open_prev_close_log", "high_prev_close_log", "low_prev_close_log", "close_return_1",
    "body_log", "open_to_high_log", "open_to_low_log", "range_log",
    "upper_wick_fraction", "lower_wick_fraction", "body_fraction", "close_location",
    "open_location", "bullish_bar", "volume_change_1",
]


class MultiDataset(Dataset):
    def __init__(self, target, context, mask, labels):
        self.target = torch.tensor(target, dtype=torch.float32)
        self.context = torch.tensor(context, dtype=torch.float32)
        self.mask = torch.tensor(mask, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.target[index], self.context[index], self.mask[index], self.labels[index]


def predict_probs(model, loader, device):
    values = []
    model.eval()
    with torch.no_grad():
        for target, context, mask, _ in loader:
            logits = model(target.to(device), context.to(device), mask.to(device))
            values.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    output = Path(config["project"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    data = prepare_multitimeframe_data(config, output)

    torch.manual_seed(int(config["project"].get("seed", 42)))
    direct_indices = [data.feature_names.index(name) for name in DIRECT_NAMES if name in data.feature_names]
    mc = config["model"]
    model = MultiTimeframeModel(
        model_type=mc.get("type", "lstm"),
        feature_count=len(data.feature_names),
        timeframe_count=len(data.timeframe_names),
        direct_indices=direct_indices,
        projection_size=int(mc.get("projection_size", 16)),
        hidden_size=int(mc.get("lstm_hidden_size", mc.get("hidden_size", 32))),
        context_hidden=int(mc.get("context_hidden_size", mc.get("context_hidden", 128))),
        fusion_hidden=int(mc.get("fusion_hidden", 32)),
        dropout=float(mc.get("dropout", 0.30)),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}; device={device}")

    batch_size = int(config["training"].get("batch_size", 128))
    train_loader = DataLoader(
        MultiDataset(data.target_train, data.context_train, data.mask_train, data.y_train),
        batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        MultiDataset(data.target_validation, data.context_validation, data.mask_validation, data.y_validation),
        batch_size,
    )
    test_loader = DataLoader(
        MultiDataset(data.target_test, data.context_test, data.mask_test, data.y_test),
        batch_size,
    )
    holdout_loader = DataLoader(
        MultiDataset(data.target_holdout, data.context_holdout, data.mask_holdout, data.y_holdout),
        batch_size,
    )

    epochs = int(config["training"].get("epochs", 100))
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"].get("learning_rate", 3e-4)),
        weight_decay=float(config["training"].get("weight_decay", 1e-2)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_state, best_loss, stale = None, float("inf"), 0
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for target, context, mask, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(target.to(device), context.to(device), mask.to(device)), labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())
        scheduler.step()

        model.eval()
        validation_losses = []
        with torch.no_grad():
            for target, context, mask, labels in validation_loader:
                validation_losses.append(
                    criterion(model(target.to(device), context.to(device), mask.to(device)), labels.to(device)).item()
                )
        train_loss, validation_loss = np.mean(train_losses), np.mean(validation_losses)
        print(f"Epoch {epoch:03d} train={train_loss:.6f} validation={validation_loss:.6f}")
        if validation_loss < best_loss - 1e-6:
            best_loss, stale, best_state = validation_loss, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= int(config["training"].get("patience", 15)):
                print("Early stopping")
                break

    model.load_state_dict(best_state)
    val_probs = predict_probs(model, validation_loader, device)
    threshold = find_best_accuracy_threshold(data.y_validation, val_probs)

    test_probability = predict_probs(model, test_loader, device)
    prediction_frame = data.meta_test.copy()
    prediction_frame["probability_up"] = test_probability
    prediction_frame["predicted_direction"] = (test_probability >= threshold).astype(int)
    prediction_frame.to_csv(output / "test_predictions.csv", index=False)

    metrics = classification_metrics(data.y_test, test_probability, threshold=threshold)
    metrics["decision_threshold"] = threshold
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_names": data.feature_names,
            "timeframe_names": data.timeframe_names,
            "target_timeframe": config["data"]["target_timeframe"],
            "threshold": threshold,
        },
        output / "best_model.pt",
    )

    if config.get("evaluation", {}).get("unlock_final_holdout", False):
        holdout_probability = predict_probs(model, holdout_loader, device)
        holdout_frame = data.meta_holdout.copy()
        holdout_frame["probability_up"] = holdout_probability
        holdout_frame["predicted_direction"] = (holdout_probability >= threshold).astype(int)
        holdout_frame.to_csv(output / "final_holdout_predictions.csv", index=False)
        holdout_metrics = classification_metrics(data.y_holdout, holdout_probability, threshold=threshold)
        holdout_metrics["decision_threshold"] = threshold
        (output / "final_holdout_metrics.json").write_text(json.dumps(holdout_metrics, indent=2), encoding="utf-8")
        print("FINAL HOLDOUT")
        print(json.dumps(holdout_metrics, indent=2))


if __name__ == "__main__":
    main()
