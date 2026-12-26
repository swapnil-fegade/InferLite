import argparse
from pathlib import Path

import pandas as pd


parser = argparse.ArgumentParser()

parser.add_argument(
    "--input",
    default="experiments",
)

args = parser.parse_args()

ROOT = Path(args.input)

models = ["pytorch", "fp32", "int8"]

results = pd.concat(
    [pd.read_csv(ROOT / f"{model}_benchmark.csv") for model in models],
    ignore_index=True,
)

columns = [
    "model",
    "samples",
    "model_size_mb",
    "median_latency_ms",
    "p95_latency_ms",
    "throughput_samples_sec",
    "incremental_rss_mib",
    "accuracy",
    "macro_f1",
]

print("\nMODEL COMPARISON\n")

print(results[columns].round(4).to_string(index=False))

predictions = {
    model: pd.read_csv(ROOT / f"{model}_predictions.csv") for model in models
}

fp32 = predictions["fp32"]
int8 = predictions["int8"]

for model, df in predictions.items():
    if not df[["text", "true_label"]].equals(fp32[["text", "true_label"]]):
        raise ValueError(f"Evaluation samples differ for {model}")

agreement = (fp32["prediction"] == int8["prediction"]).mean()

confidence_drift = (fp32["confidence"] - int8["confidence"]).abs()

print(f"\nPrediction agreement: {agreement:.2%}")

print(f"Mean absolute confidence drift: {confidence_drift.mean():.4f}")

print(f"Maximum confidence drift: {confidence_drift.max():.4f}")

results.to_csv(
    ROOT / "comparison.csv",
    index=False,
)

pd.DataFrame(
    [
        {
            "samples": len(fp32),
            "prediction_agreement": agreement,
            "mean_confidence_drift": confidence_drift.mean(),
            "max_confidence_drift": confidence_drift.max(),
        }
    ]
).to_csv(
    ROOT / "prediction_comparison.csv",
    index=False,
)

print(f"\nComparison saved to {ROOT}")
