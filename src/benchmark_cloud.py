import argparse
import time
from pathlib import Path
from dotenv import load_dotenv

import pandas as pd
import numpy as np

from sklearn.metrics import accuracy_score, f1_score

from src.cloud import CloudInference, CloudInferenceError


ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

parser = argparse.ArgumentParser()

parser.add_argument(
    "--samples",
    type=int,
    default=200,
)

parser.add_argument(
    "--delay",
    type=float,
    default=3.0,
)

args = parser.parse_args()

source = ROOT / "experiments/baseline_200/fp32_predictions.csv"

OUTPUT = ROOT / "experiments/cloud_200"

OUTPUT.mkdir(parents=True, exist_ok=True)

checkpoint = OUTPUT / "cloud_predictions.csv"

dataset = pd.read_csv(source)

if not 1 <= args.samples <= len(dataset):
    raise ValueError("Invalid sample count")

dataset = dataset.head(args.samples)

cloud = CloudInference()

if not cloud.available:
    raise RuntimeError("Cloud credentials are not configured")

records = []

if checkpoint.exists():
    records = pd.read_csv(checkpoint).to_dict(orient="records")

    for row in records:
        if row["model"] != cloud.model:
            raise RuntimeError("Checkpoint belongs to a different model")

        sample = dataset.loc[int(row["sample_id"])]

        if row["text"] != sample["text"] or row["true_label"] != sample["true_label"]:
            raise RuntimeError("Checkpoint dataset does not match")

completed = {int(row["sample_id"]) for row in records}

print(f"Cloud model: {cloud.model}")
print(f"Requested samples: {len(dataset)}")
print(f"Already completed: {len(completed)}")

for i, row in dataset.iterrows():
    if i in completed:
        continue

    try:
        result = cloud.predict(row["text"])

    except CloudInferenceError as error:
        print(f"\nStopped at sample {i}: {error}")

        print("Progress has been saved. Run the same command to resume.")

        break

    prediction = 1 if result["prediction"] == "POSITIVE" else 0

    usage = result.get("usage") or {}

    records.append(
        {
            "sample_id": i,
            "model": cloud.model,
            "text": row["text"],
            "true_label": int(row["true_label"]),
            "prediction": prediction,
            "latency_ms": result["inference_ms"],
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        }
    )

    pd.DataFrame(records).to_csv(
        checkpoint,
        index=False,
    )

    print(
        f"{i + 1}/{len(dataset)} | "
        f"{result['prediction']} | "
        f"{result['inference_ms']:.2f} ms"
    )

    time.sleep(args.delay)

if not records:
    raise RuntimeError("No completed predictions")

results = pd.DataFrame(records)

results = results.sort_values("sample_id")

latency = results["latency_ms"]

summary = {
    "model": cloud.model,
    "provider": "groq",
    "requested_samples": len(dataset),
    "completed_samples": len(results),
    "evaluation_complete": len(results) == len(dataset),
    "accuracy": accuracy_score(
        results["true_label"],
        results["prediction"],
    ),
    "macro_f1": f1_score(
        results["true_label"],
        results["prediction"],
        average="macro",
        labels=[0, 1],
        zero_division=0,
    ),
    "mean_latency_ms": latency.mean(),
    "median_latency_ms": latency.median(),
    "p95_latency_ms": np.percentile(latency, 95),
    "total_tokens": results["total_tokens"].sum(min_count=1),
}

pd.DataFrame([summary]).to_csv(
    OUTPUT / "cloud_benchmark.csv",
    index=False,
)

print("\nCLOUD BENCHMARK RESULTS\n")

for key, value in summary.items():
    print(f"{key}: {value}")

if not summary["evaluation_complete"]:
    print("\nWARNING: Evaluation is incomplete.")
