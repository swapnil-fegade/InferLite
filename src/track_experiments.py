import math
import os
from pathlib import Path

import mlflow
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000",
)

mlflow.set_tracking_uri(TRACKING_URI)


def log_metrics(row, fields):
    metrics = {}

    for field in fields:
        value = row.get(field)

        if value is not None and pd.notna(value):
            value = float(value)

            if math.isfinite(value):
                metrics[field] = value

    mlflow.log_metrics(metrics)


def log_artifacts(*paths):
    for path in paths:
        if path.exists():
            mlflow.log_artifact(str(path))


def log_local_models(folder, experiment_name):
    directory = EXPERIMENTS / folder

    comparison = pd.read_csv(directory / "comparison.csv")

    mlflow.set_experiment(experiment_name)

    for _, row in comparison.iterrows():
        model = row["model"]

        with mlflow.start_run(run_name=model):
            mlflow.set_tags(
                {
                    "project": "InferLite",
                    "evaluation_type": "local_model",
                    "execution_target": "local",
                    "device": "CPU",
                    "source": "recorded_benchmark",
                }
            )

            mlflow.log_params(
                {
                    "model_variant": model,
                    "base_model": ("distilbert-base-uncased-finetuned-sst-2-english"),
                    "dataset": "nyu-mll/glue",
                    "subset": "sst2",
                    "split": "validation",
                    "samples": int(row["samples"]),
                    "seed": 42,
                    "max_length": 128,
                    "batch_size": 1,
                    "warmup_runs": 10,
                    "cpu_threads": 4,
                    "precision": ("INT8" if model == "int8" else "FP32"),
                    "backend": ("PyTorch" if model == "pytorch" else "ONNX Runtime"),
                }
            )

            log_metrics(
                row,
                [
                    "model_size_mb",
                    "mean_latency_ms",
                    "median_latency_ms",
                    "p95_latency_ms",
                    "min_latency_ms",
                    "max_latency_ms",
                    "throughput_samples_sec",
                    "baseline_rss_mib",
                    "loaded_rss_mib",
                    "observed_peak_rss_mib",
                    "incremental_rss_mib",
                    "accuracy",
                    "macro_f1",
                    "mean_confidence",
                ],
            )

            log_artifacts(
                directory / f"{model}_benchmark.csv",
                directory / f"{model}_predictions.csv",
                EXPERIMENTS / "experiment_config.json",
            )

            print(f"Logged: {experiment_name}/{model}")


def log_routing():
    mlflow.set_experiment("InferLite-03-Routing-Policies")

    df = pd.read_csv(EXPERIMENTS / "routing_comparison.csv")

    for _, row in df.iterrows():
        policy = row["policy"]

        with mlflow.start_run(run_name=policy):
            mlflow.set_tags(
                {
                    "project": "InferLite",
                    "evaluation_type": "routing",
                    "source": "recorded_benchmark",
                }
            )

            mlflow.log_params(
                {
                    "policy": policy,
                    "requests": int(row["requests"]),
                    "environment": "native",
                    "session_aware": policy == "adaptive",
                    "min_accuracy": 0.90,
                }
            )

            log_metrics(
                row,
                [
                    "model_loads",
                    "session_reuses",
                    "mean_latency_ms",
                    "median_latency_ms",
                    "p95_latency_ms",
                    "total_execution_ms",
                    "total_loading_ms",
                ],
            )

            mlflow.log_metric(
                "session_reuse_rate",
                row["session_reuses"] / row["requests"],
            )

            log_artifacts(
                EXPERIMENTS / f"routing_{policy}.csv",
                EXPERIMENTS / (f"routing_{policy}_summary.csv"),
                EXPERIMENTS / "routing_comparison.csv",
            )

            print(f"Logged routing policy: {policy}")


def log_stress_tests():
    mlflow.set_experiment("InferLite-04-API-Stress-Tests")

    df = pd.read_csv(EXPERIMENTS / "stress_test_summary.csv")

    for _, row in df.iterrows():
        concurrency = int(row["concurrency"])

        with mlflow.start_run(run_name=f"concurrency-{concurrency}"):
            mlflow.set_tags(
                {
                    "project": "InferLite",
                    "evaluation_type": "stress_test",
                    "source": "recorded_benchmark",
                }
            )

            mlflow.log_params(
                {
                    "concurrency": concurrency,
                    "requests": int(row["requests"]),
                    "environment": "Docker",
                    "api_memory_limit_mib": 1024,
                    "api_cpu_limit": 2,
                    "ort_threads": 2,
                    "cloud_enabled_for_test": False,
                }
            )

            log_metrics(
                row,
                [
                    "successes",
                    "failures",
                    "success_rate",
                    "throughput_requests_sec",
                    "mean_latency_ms",
                    "median_latency_ms",
                    "p95_latency_ms",
                    "duration_sec",
                ],
            )

            log_artifacts(
                EXPERIMENTS / "stress_test_summary.csv",
                EXPERIMENTS / "stress_test_requests.csv",
            )

            print(f"Logged stress test: {concurrency}")


def log_cloud():
    mlflow.set_experiment("InferLite-05-Cloud-Evaluation")

    directory = EXPERIMENTS / "cloud_200"

    row = pd.read_csv(directory / "cloud_benchmark.csv").iloc[0]

    with mlflow.start_run(run_name=row["model"]):
        mlflow.set_tags(
            {
                "project": "InferLite",
                "evaluation_type": "cloud_model",
                "execution_target": "cloud",
                "source": "recorded_benchmark",
            }
        )

        mlflow.log_params(
            {
                "model": row["model"],
                "provider": row["provider"],
                "dataset": "nyu-mll/glue",
                "subset": "sst2",
                "split": "validation",
                "requested_samples": int(row["requested_samples"]),
                "completed_samples": int(row["completed_samples"]),
                "evaluation_complete": row["evaluation_complete"],
                "temperature": 0,
                "max_completion_tokens": 16,
                "latency_scope": "HTTP_round_trip",
            }
        )

        log_metrics(
            row,
            [
                "accuracy",
                "macro_f1",
                "mean_latency_ms",
                "median_latency_ms",
                "p95_latency_ms",
                "total_tokens",
            ],
        )

        log_artifacts(
            directory / "cloud_benchmark.csv",
            directory / "cloud_predictions.csv",
            EXPERIMENTS / "experiment_config.json",
        )

        print("Logged cloud evaluation")


def log_hybrid():
    mlflow.set_experiment("InferLite-06-Hybrid-Acceptance")

    df = pd.read_csv(EXPERIMENTS / "hybrid_inference.csv")

    for _, row in df.iterrows():
        with mlflow.start_run(run_name=f"test-{row['test_id']}"):
            mlflow.set_tags(
                {
                    "project": "InferLite",
                    "evaluation_type": "acceptance_test",
                    "source": "recorded_benchmark",
                }
            )

            mlflow.log_params(
                {
                    "min_accuracy": row["min_accuracy"],
                    "allow_cloud": row["allow_cloud"],
                    "allow_unverified_cloud": row["allow_unverified_cloud"],
                    "execution_target": row["execution_target"],
                    "model": row["model"],
                    "status": row["status"],
                }
            )

            log_metrics(
                row,
                [
                    "inference_ms",
                    "total_latency_ms",
                ],
            )

            log_artifacts(
                EXPERIMENTS / "hybrid_inference.csv",
                EXPERIMENTS / "cloud_metrics.csv",
            )

            print(f"Logged hybrid test: {row['test_id']}")


if __name__ == "__main__":
    log_local_models(
        "baseline_200",
        "InferLite-01-Baseline-200",
    )

    log_local_models(
        "full_872",
        "InferLite-02-Full-Validation",
    )

    log_routing()

    log_stress_tests()

    log_cloud()

    log_hybrid()

    print("\nAll InferLite experiments successfully logged to MLflow.")
