import time
from pathlib import Path

import pandas as pd
import numpy as np

from src.engine import InferenceEngine


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "experiments"

TEXTS = [
    "This product exceeded my expectations.",
    "The service was absolutely terrible.",
    "I really enjoyed this movie.",
    "It was a complete waste of money.",
    "The experience was wonderful.",
    "I would never recommend this.",
]

MODES = [
    "accurate",
    "auto",
    "auto",
    "accurate",
    "auto",
    "fast",
    "auto",
    "accurate",
    "auto",
    "efficient",
]

REPEATS = 3


def benchmark(policy):
    engine = InferenceEngine()

    original_select = engine.router.select_model

    if policy == "static":

        def static_select(*args, **kwargs):
            # Ignore active session when selecting.
            # The engine still reuses an identical model.
            kwargs["active_model"] = None

            return original_select(*args, **kwargs)

        engine.router.select_model = static_select

    records = []

    for i, mode in enumerate(MODES * REPEATS):
        text = TEXTS[i % len(TEXTS)]

        start = time.perf_counter()

        result = engine.predict(
            text=text,
            mode=mode,
            min_accuracy=0.90,
            allow_cloud=False,
        )

        elapsed_ms = (time.perf_counter() - start) * 1000

        records.append(
            {
                "policy": policy,
                "request_id": i + 1,
                "mode": mode,
                "model": result["model_used"],
                "prediction": result["prediction"],
                "model_switched": result["model_switched"],
                "model_load_ms": result["model_load_ms"],
                "inference_ms": result["inference_ms"],
                "total_latency_ms": elapsed_ms,
            }
        )

        print(
            f"{policy:8} | "
            f"{i + 1:02d} | "
            f"{mode:10} | "
            f"{result['model_used']:5} | "
            f"{elapsed_ms:.2f} ms"
        )

    return pd.DataFrame(records)


def summarize(df):
    summaries = []

    for policy, group in df.groupby("policy"):
        latency = group["total_latency_ms"]

        loads = int(group["model_switched"].sum())

        summaries.append(
            {
                "policy": policy,
                "requests": len(group),
                "model_loads": loads,
                "session_reuses": len(group) - loads,
                "mean_latency_ms": latency.mean(),
                "median_latency_ms": latency.median(),
                "p95_latency_ms": np.percentile(latency, 95),
                "total_execution_ms": latency.sum(),
                "total_loading_ms": group["model_load_ms"].sum(),
            }
        )

    return pd.DataFrame(summaries)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--policy",
        choices=["static", "adaptive"],
        required=True,
    )

    args = parser.parse_args()

    OUTPUT.mkdir(exist_ok=True)

    results = benchmark(args.policy)

    summary = summarize(results)

    results.to_csv(
        OUTPUT / f"routing_{args.policy}.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT / f"routing_{args.policy}_summary.csv",
        index=False,
    )

    print("\nBenchmark summary:")

    print(summary.round(2).to_string(index=False))
