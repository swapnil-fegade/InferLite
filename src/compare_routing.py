from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "experiments"

static = pd.read_csv(OUTPUT / "routing_static_summary.csv")

adaptive = pd.read_csv(OUTPUT / "routing_adaptive_summary.csv")

comparison = pd.concat(
    [static, adaptive],
    ignore_index=True,
)

comparison.to_csv(
    OUTPUT / "routing_comparison.csv",
    index=False,
)

print(comparison.round(2).to_string(index=False))

s = static.iloc[0]
a = adaptive.iloc[0]

load_reduction = (1 - a["model_loads"] / s["model_loads"]) * 100

latency_reduction = (1 - a["mean_latency_ms"] / s["mean_latency_ms"]) * 100

speedup = s["total_execution_ms"] / a["total_execution_ms"]

print("\nAdaptive routing improvements:")

print(f"Model load reduction: {load_reduction:.2f}%")

print(f"Mean latency reduction: {latency_reduction:.2f}%")

print(f"Overall speedup: {speedup:.2f}x")
