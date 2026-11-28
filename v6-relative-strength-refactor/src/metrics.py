import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_best_accuracy_threshold(y_true, probabilities, min_minority_rate=0.08):
    """
    Find the probability threshold on validation data that maximizes actual
    classification accuracy while preventing trivial collapse into predicting
    100% Up or 100% Down.
    """
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    candidates = np.unique(np.quantile(probabilities, np.linspace(0.05, 0.95, 181)))

    best_threshold = 0.50
    best_acc = -1.0
    for thresh in candidates:
        preds = (probabilities >= thresh).astype(int)
        pos_rate = float(np.mean(preds))
        if pos_rate < min_minority_rate or pos_rate > (1.0 - min_minority_rate):
            continue
        acc = float(accuracy_score(y_true, preds))
        if acc > best_acc:
            best_acc = acc
            best_threshold = float(thresh)

    return best_threshold


def classification_metrics(y_true, probabilities, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.clip(np.asarray(probabilities), 1e-7, 1 - 1e-7)
    predictions = (probabilities >= threshold).astype(int)

    top_cutoff = float(np.quantile(probabilities, 0.90))
    top_mask = probabilities >= top_cutoff
    top_decile_acc = float(np.mean(y_true[top_mask] == 1)) if np.any(top_mask) else None

    metrics = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "always_up_baseline": float(np.mean(y_true == 1)),
        "predicted_up_rate": float(np.mean(predictions == 1)),
        "top_decile_up_accuracy": top_decile_acc,
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
    }
    metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) == 2 else None
    return metrics


def regression_metrics(y_true, predictions):
    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)
    error = predictions - y_true
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "direction_accuracy": float(np.mean((predictions > 0) == (y_true > 0))),
    }
