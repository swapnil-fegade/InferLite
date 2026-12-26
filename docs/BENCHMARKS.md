# Benchmark methodology

Hardware reported by the developer: ASUS Vivobook K5504VA/S5504VA, Intel Core i9-13900H (14 cores, 20 logical processors), 15.64 GiB reported physical RAM, Windows 11. Python 3.11.18. CPU-only native model benchmarks use four threads, batch size one, max length 128, ten warmups, SST-2 validation split from nyu-mll/glue, shuffled with seed 42. Tokenization is outside timed inference. Each backend runs in a separate process. Incremental RSS is sampled observed peak minus baseline, not total memory or exact instantaneous peak.

| Model | Samples | Accuracy | Macro F1 | Median ms | P95 ms | Incremental RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch | 872 | .91055 | .91043 | 27.26 | 39.60 | 358.79 |
| ONNX FP32 | 872 | .91055 | .91043 | 21.35 | 32.96 | 269.48 |
| ONNX INT8 | 872 | .90023 | .90007 | 10.01 | 14.92 | 84.56 |

FP32/INT8 prediction agreement: 97.59% (851/872). Mean absolute confidence drift: .01305; maximum: .45763. Confidence is not calibrated probability of correctness.

## Routing ablation

| Policy | Requests | Loads | Reuses | Mean ms | Median ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Static | 30 | 18 | 12 | 586.05 | 577.76 | 1351.81 |
| Adaptive | 30 | 12 | 18 | 370.31 | 30.54 | 1258.05 |

One workload per policy, recorded before the full-validation profiles were adopted. Mean latency reduction 36.81%; loads reduced 33.33%. Results are workload-dependent and not a universal speedup.

## API stress tests

| Concurrent clients | Successes | Requests/s | Median ms | P95 ms |
|---|---:|---:|---:|---:|
| 1 | 50/50 | 36.53 | 24.56 | 40.04 |
| 2 | 50/50 | 45.32 | 42.28 | 69.03 |
| 4 | 50/50 | 37.29 | 91.72 | 174.39 |
| 8 | 50/50 | 42.70 | 172.81 | 201.98 |

Short bursts, not sustained load or proof of production reliability.

## Cloud evaluation

GPT-OSS-20B via Groq: 200/200 completed, accuracy .915, macro F1 .91498, median HTTP round-trip 505.24 ms, P95 629.92 ms, 32,184 tokens. On the same 200 sentences, PyTorch and FP32 achieved .915 accuracy and INT8 .905. Cloud latency includes network and provider overhead, unlike native model inference timings. Cloud accuracy does not establish a guaranteed threshold or a meaningful advantage over FP32.

## Evidence

See `experiments/baseline_200/`, `experiments/full_872/`, `experiments/cloud_200/`, `experiments/routing_comparison.csv`, `experiments/stress_test_summary.csv` and `experiments/experiment_config.json`. MLflow imports these recorded measurements. Exact model revisions, repeated routing trials and sustained stress tests remain future reproducibility improvements.
