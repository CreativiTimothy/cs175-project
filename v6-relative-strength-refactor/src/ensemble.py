import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import classification_metrics


def main():
    parser = argparse.ArgumentParser(
        description="Average predicted probabilities across multiple runs/seeds to reduce variance."
    )
    parser.add_argument(
        "--predictions",
        nargs="+",
        required=True,
        help="List of prediction CSV paths (e.g., outputs/.../test_predictions.csv).",
    )
    parser.add_argument("--output-dir", required=True, help="Directory to save ensemble CSV and metrics.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional decision threshold; defaults to mean of constituent runs' thresholds (or 0.50).",
    )
    parser.add_argument(
        "--filename",
        default="test_predictions.csv",
        help="Output predictions filename inside --output-dir.",
    )
    args = parser.parse_args()

    frames = []
    thresholds = []
    for path_str in args.predictions:
        path = Path(path_str)
        df = pd.read_csv(path, parse_dates=["target_date"])
        df = df.sort_values(["target_date", "symbol"]).reset_index(drop=True)
        frames.append(df)

        metrics_path = path.parent / "metrics.json"
        if metrics_path.exists():
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            if "decision_threshold" in m:
                thresholds.append(float(m["decision_threshold"]))

    base = frames[0].copy()
    for idx, df in enumerate(frames[1:], start=2):
        if len(df) != len(base) or not (df["symbol"].equals(base["symbol"]) and df["target_date"].equals(base["target_date"])):
            raise ValueError(f"Prediction file #{idx} ({args.predictions[idx - 1]}) does not align on (target_date, symbol).")

    probs_matrix = np.column_stack([df["probability_up"].to_numpy(dtype=float) for df in frames])
    avg_prob = probs_matrix.mean(axis=1)

    if args.threshold is not None:
        threshold = float(args.threshold)
    elif thresholds:
        threshold = float(np.mean(thresholds))
    else:
        threshold = 0.50

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base["probability_up"] = avg_prob
    base["probability_std"] = probs_matrix.std(axis=1)
    base["predicted_direction"] = (avg_prob >= threshold).astype(int)
    base.to_csv(out_dir / args.filename, index=False)

    metrics = classification_metrics(base["direction"].to_numpy(), avg_prob, threshold=threshold)
    metrics["decision_threshold"] = threshold
    metrics["num_models"] = len(frames)
    metrics["sources"] = list(args.predictions)

    metrics_file = "final_holdout_metrics.json" if "holdout" in args.filename else "metrics.json"
    (out_dir / metrics_file).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
