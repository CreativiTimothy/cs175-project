from src.metrics import classification_metrics, find_best_accuracy_threshold


def test_perfect_classification_metrics():
    metrics = classification_metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_accuracy_threshold_avoids_collapse():
    y = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    probs = [0.42, 0.45, 0.48, 0.51, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65]
    t = find_best_accuracy_threshold(y, probs, min_minority_rate=0.20)
    assert 0.45 <= t <= 0.55
