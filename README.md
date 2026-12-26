# ⚡ InferLite

**Resource-Aware Hybrid AI Inference Engine**

InferLite is a CPU-first inference system that selects between FP32 and INT8 ONNX models using available memory, benchmark accuracy requirements, estimated inference latency and model-switching costs. An explicitly authorized cloud fallback extends execution when local routing constraints cannot be met. Binary sentiment classification is the reference workload.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![ONNX](https://img.shields.io/badge/ONNX-Runtime-blue) ![Docker](https://img.shields.io/badge/Docker-Compose-blue) ![MLflow](https://img.shields.io/badge/MLflow-Tracking-blue)

## Results

| Metric | PyTorch | ONNX FP32 | ONNX INT8 |
|---|---:|---:|---:|
| Model size (MB) | 267.82 | 267.93 | 67.34 |
| Median inference (ms) | 27.26 | 21.35 | 10.01 |
| P95 inference (ms) | 39.60 | 32.96 | 14.92 |
| Throughput (samples/s) | 35.57 | 46.18 | 98.60 |
| Incremental RSS (MiB) | 358.79 | 269.48 | 84.56 |
| Accuracy | 91.06% | 91.06% | 90.02% |
| Macro F1 | 0.9104 | 0.9104 | 0.9001 |

Full SST-2 validation split (872 samples), CPU-only. INT8 reduces ONNX model size by **74.86%**, improves median inference speed by **2.72×** versus PyTorch and reduces incremental RSS by **76.43%** versus PyTorch, with a 1.03 percentage-point accuracy loss.

Session-aware routing reduced mean latency by **36.81%** and model loads by **33.33%** in a 30-request workload per policy. All 200 requests succeeded in short API stress tests at concurrency levels 1, 2, 4 and 8. MLflow tracks 18 runs across six experiments.

## Architecture

```mermaid
flowchart TD
 U[Streamlit / API client] --> A[FastAPI]
 A --> E[Inference engine]
 E --> R[Adaptive router]
 M[Resource monitor: psutil / cgroups] --> R
 P[Benchmark profiles] --> R
 T[Runtime EMA and active session] --> R
 R -->|Eligible local model| L[ONNX FP32 or INT8]
 R -->|No eligible local model and permission| C[Groq GPT-OSS-20B]
 L --> O[Prediction and telemetry]
 C --> O
 O --> T
 B[Offline experiments] --> F[MLflow tracking]
```

## Quick start

Prerequisites: Python 3.11, Conda or an equivalent virtual environment, Git, Docker with Compose, internet access for dependency installation and model preparation.

```powershell
git clone https://github.com/swapnil-fegade/InferLite.git
cd InferLite
conda create -n inferlite python=3.11.18 -y
conda activate inferlite
python -m pip install -r requirements.txt
python -m pip check
python -m src.prepare_models
docker compose up --build -d
docker compose ps
```

Open the [dashboard](http://localhost:8501) or [API documentation](http://localhost:8000/docs). Local inference does not require cloud credentials. The API and dashboard are bound to localhost.

Optional cloud configuration: copy `.env.example` to `.env`, set `GROQ_API_KEY`, `GROQ_MODEL=openai/gpt-oss-20b` and `CLOUD_ENABLED=true`, then recreate the API container with `docker compose up -d --force-recreate api`. Never commit `.env`. Cloud requests transmit input text to the provider and require explicit permission. Cloud availability and quotas depend on the provider.

### Native execution

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a separate activated terminal:

```powershell
python -m streamlit run dashboard/app.py
```

Native cloud execution requires the corresponding environment variables to be exported separately.

### Example API request

```powershell
$body = @{text='This product is excellent.'; mode='auto'; min_accuracy=0.90; allow_cloud=$false; allow_unverified_cloud=$false} | ConvertTo-Json
Invoke-RestMethod http://localhost:8000/predict -Method Post -ContentType 'application/json' -Body $body
```

## Routing modes

| Mode | Selection policy |
|---|---|
| auto | Filter by memory and benchmark accuracy, minimize estimated inference plus switching cost |
| fast | Lowest estimated inference latency among memory-eligible models |
| accurate | Highest benchmark accuracy among memory-eligible models |
| efficient | Lowest benchmark incremental memory among memory-eligible models |

The minimum accuracy parameter applies to auto mode. Benchmark accuracy is not a per-request guarantee. Cloud fallback in auto mode requires explicit permission to use an unverified accuracy path.

## Experiments and tests

```powershell
python -m unittest discover -s src -p 'test_*.py' -v
python -m src.benchmark --model pytorch --samples 872 --output experiments/reproduction_872
python -m src.benchmark --model fp32 --samples 872 --output experiments/reproduction_872
python -m src.benchmark --model int8 --samples 872 --output experiments/reproduction_872
python -m src.compare --input experiments/reproduction_872
```

Stop Docker and other heavy workloads before native benchmarks. Keep reproduction results separate from production profiles. For MLflow, start the server in one terminal:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

Then run `python -m src.track_experiments` in another terminal and open http://localhost:5000. The importer logs existing measurements; repeated execution creates duplicate runs.

## Documentation

- [Architecture and trade-offs](docs/ARCHITECTURE.md)
- [Benchmark methodology and results](docs/BENCHMARKS.md)
- [API reference](docs/API.md)

## Scope and limitations

This is a capstone prototype, not a production-hardened service. The router uses deterministic policies with runtime feedback, not agentic AI. Memory admission is heuristic, inference is serialized, and telemetry is process-local. Cloud accuracy was measured on 200 samples and is not guaranteed. The system has not been validated on physical edge hardware. Exact upstream model revisions and transitive dependency locks are not yet pinned.

Developed by me as part of the Deploy AI programme at IIT Ropar.



## Dashboard

### Adaptive Local Inference
![Local Inference](docs/screenshots/live-local.png)

### Benchmark Analytics
![Benchmarks](docs/screenshots/benchmark-analytics.png)

### Resource Monitoring
![System Monitor](docs/screenshots/system-monitor.png)

### Experiment Tracking
![MLflow](docs/screenshots/mlflow-model-comparison.png)
