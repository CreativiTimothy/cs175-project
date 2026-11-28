import numpy as np
import pandas as pd

from src.train_multitimeframe_v5 import choose_threshold, relabel_and_filter


def test_v5_relabels_stock_relative_to_spy():
    metadata = pd.DataFrame(
        {
            "symbol": ["SPY", "AAA", "BBB", "SPY", "AAA", "BBB"],
            "target_date": pd.to_datetime(
                ["2026-01-02"] * 3 + ["2026-01-05"] * 3, utc=True
            ),
            "target_return": [0.01, 0.02, -0.01, -0.02, 0.00, -0.03],
        }
    )
    target = np.zeros((6, 100, 2), dtype=np.float32)
    context = np.zeros((6, 6, 2), dtype=np.float32)
    _, _, labels, result = relabel_and_filter(target, context, metadata)
    assert result["symbol"].tolist() == ["AAA", "BBB", "AAA", "BBB"]
    assert labels.tolist() == [1.0, 0.0, 1.0, 0.0]
    assert np.allclose(result["excess_return"], [0.01, -0.02, 0.02, -0.01])


def test_threshold_selection_need_not_be_point_five():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.46, 0.47, 0.48, 0.49])
    threshold = choose_threshold(labels, probabilities)
    assert 0.47 < threshold <= 0.49
