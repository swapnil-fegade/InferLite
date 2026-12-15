import pandas as pd

models = ["pytorch", "fp32", "int8"]

results = pd.concat(
    [pd.read_csv(f"experiments/{model}_benchmark.csv") for model in models],
    ignore_index=True,
)

columns = [
    "model",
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

results.to_csv("experiments/comparison.csv", index=False)

# Compare prediction agreement and confidence drift
fp32 = pd.read_csv("experiments/fp32_predictions.csv")

int8 = pd.read_csv("experiments/int8_predictions.csv")

agreement = (fp32["prediction"] == int8["prediction"]).mean()

confidence_drift = (fp32["confidence"] - int8["confidence"]).abs()

print(f"\nPrediction agreement: {agreement:.2%}")

print(f"Mean absolute confidence drift: {confidence_drift.mean():.4f}")

print(f"Maximum confidence drift: {confidence_drift.max():.4f}")
