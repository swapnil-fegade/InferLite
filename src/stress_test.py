import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import requests
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

API_URL = "http://127.0.0.1:8000"

CONCURRENCY_LEVELS = [1, 2, 4, 8]

REQUESTS_PER_LEVEL = 50

TEXTS = [
    "This is an excellent product.",
    "I hated every moment of this movie.",
    "The customer service was wonderful.",
    "The food was disappointing.",
]


def send_request(request_id):
    start = time.perf_counter()

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json={
                "text": TEXTS[request_id % len(TEXTS)],
                "mode": "auto",
                "min_accuracy": 0.90,
                "allow_cloud": False,
            },
            timeout=30,
        )

        response.raise_for_status()

        result = response.json()

        return {
            "request_id": request_id,
            "success": True,
            "status_code": response.status_code,
            "client_latency_ms": (time.perf_counter() - start) * 1000,
            "engine_latency_ms": result["total_latency_ms"],
            "model": result["model_used"],
        }

    except requests.RequestException as error:
        return {
            "request_id": request_id,
            "success": False,
            "status_code": (
                error.response.status_code if error.response is not None else None
            ),
            "client_latency_ms": (time.perf_counter() - start) * 1000,
            "engine_latency_ms": None,
            "model": None,
        }


def run_test(concurrency):
    start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(
            executor.map(
                send_request,
                range(REQUESTS_PER_LEVEL),
            )
        )

    duration = time.perf_counter() - start

    df = pd.DataFrame(results)

    df["concurrency"] = concurrency

    successful = df[df["success"]]

    latency = successful["client_latency_ms"]

    summary = {
        "concurrency": concurrency,
        "requests": len(df),
        "successes": len(successful),
        "failures": len(df) - len(successful),
        "success_rate": len(successful) / len(df),
        "throughput_requests_sec": (len(successful) / duration),
        "mean_latency_ms": latency.mean(),
        "median_latency_ms": latency.median(),
        "p95_latency_ms": (np.percentile(latency, 95) if len(latency) else None),
        "duration_sec": duration,
    }

    print(summary)

    return df, summary


if __name__ == "__main__":
    # Warm the active model before measuring.
    for i in range(5):
        result = send_request(i)

        if not result["success"]:
            raise RuntimeError("Warmup request failed")

    all_results = []
    summaries = []

    for concurrency in CONCURRENCY_LEVELS:
        print(f"\nTesting concurrency: {concurrency}")

        results, summary = run_test(concurrency)

        all_results.append(results)

        summaries.append(summary)

        time.sleep(2)

    output = ROOT / "experiments"

    pd.concat(
        all_results,
        ignore_index=True,
    ).to_csv(
        output / "stress_test_requests.csv",
        index=False,
    )

    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(
        output / "stress_test_summary.csv",
        index=False,
    )

    print("\nFinal stress test results:")

    print(summary_df.round(3).to_string(index=False))
