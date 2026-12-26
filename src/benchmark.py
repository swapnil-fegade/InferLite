import argparse
import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"


WARMUP_RUNS = 10
MAX_LENGTH = 128
NUM_THREADS = 4

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    choices=["pytorch", "fp32", "int8"],
    required=True,
)

parser.add_argument(
    "--samples",
    type=int,
    default=200,
)

parser.add_argument(
    "--output",
    type=str,
    default="experiments",
)

args = parser.parse_args()

NUM_SAMPLES = args.samples

OUTPUT = Path(args.output)

OUTPUT.mkdir(parents=True, exist_ok=True)

process = psutil.Process(os.getpid())


def memory_mb():
    return process.memory_info().rss / (1024**2)


# Load tokenizer and evaluation dataset
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

dataset = load_dataset("nyu-mll/glue", "sst2", split="validation")

if not 1 <= NUM_SAMPLES <= len(dataset):
    raise ValueError(f"Samples must be between 1 and {len(dataset)}")

dataset = dataset.shuffle(seed=42).select(range(NUM_SAMPLES))

texts = dataset["sentence"]
true_labels = dataset["label"]

# Tokenize before benchmarking
inputs = [
    tokenizer(text, return_tensors="np", truncation=True, max_length=MAX_LENGTH)
    for text in texts
]

# Import backend before measuring baseline memory
if args.model == "pytorch":
    import torch

    from transformers import AutoModelForSequenceClassification

    torch.set_num_threads(NUM_THREADS)
    torch.set_num_interop_threads(1)

else:
    import onnxruntime as ort

gc.collect()
baseline_memory = memory_mb()


# Load selected model
if args.model == "pytorch":
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

    model.eval()

    model_size = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6

    def infer(data):
        tensors = {key: torch.from_numpy(value) for key, value in data.items()}

        with torch.inference_mode():
            return model(**tensors).logits.numpy()

else:
    model_path = f"models/model_{args.model}.onnx"

    options = ort.SessionOptions()

    options.intra_op_num_threads = NUM_THREADS
    options.inter_op_num_threads = 1

    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        model_path, sess_options=options, providers=["CPUExecutionProvider"]
    )

    model_size = Path(model_path).stat().st_size / 1e6

    def infer(data):
        return session.run(
            None,
            {"input_ids": data["input_ids"], "attention_mask": data["attention_mask"]},
        )[0]


# Warm-up
print(f"\nBenchmarking: {args.model}")

for i in range(min(WARMUP_RUNS, NUM_SAMPLES)):
    infer(inputs[i])

loaded_memory = memory_mb()
observed_peak_memory = loaded_memory

latencies = []
predictions = []
confidences = []

# Main benchmark
for i, data in enumerate(inputs):
    start = time.perf_counter()

    logits = infer(data)

    elapsed = (time.perf_counter() - start) * 1000

    latencies.append(elapsed)

    exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))

    probs = exp / exp.sum(axis=1, keepdims=True)

    predictions.append(int(np.argmax(probs[0])))

    confidences.append(float(np.max(probs[0])))

    observed_peak_memory = max(observed_peak_memory, memory_mb())

    if (i + 1) % 50 == 0:
        print(f"Processed {i + 1}/{NUM_SAMPLES}")


# Calculate metrics
results = {
    "model": args.model,
    "samples": NUM_SAMPLES,
    "model_size_mb": model_size,
    "mean_latency_ms": np.mean(latencies),
    "median_latency_ms": np.median(latencies),
    "p95_latency_ms": np.percentile(latencies, 95),
    "min_latency_ms": np.min(latencies),
    "max_latency_ms": np.max(latencies),
    "throughput_samples_sec": (1000 / np.mean(latencies)),
    "baseline_rss_mib": baseline_memory,
    "loaded_rss_mib": loaded_memory,
    "observed_peak_rss_mib": observed_peak_memory,
    "incremental_rss_mib": (observed_peak_memory - baseline_memory),
    "accuracy": accuracy_score(true_labels, predictions),
    "macro_f1": f1_score(true_labels, predictions, average="macro"),
    "mean_confidence": np.mean(confidences),
}


# Print results
print("\n" + "=" * 45)
print("BENCHMARK RESULTS")
print("=" * 45)

for key, value in results.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")


# Save benchmark summary

pd.DataFrame([results]).to_csv(
    OUTPUT / f"{args.model}_benchmark.csv",
    index=False,
)

# Save individual predictions

pd.DataFrame(
    {
        "text": texts,
        "true_label": true_labels,
        "prediction": predictions,
        "confidence": confidences,
        "latency_ms": latencies,
    }
).to_csv(
    OUTPUT / f"{args.model}_predictions.csv",
    index=False,
)

print(f"\nResults saved to {OUTPUT}")
