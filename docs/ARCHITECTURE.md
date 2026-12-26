# Architecture

InferLite separates model preparation, serving, monitoring and offline evaluation. DistilBERT is exported to ONNX and dynamically quantized to INT8. The API image uses ONNX Runtime rather than PyTorch. Model and experiment directories are mounted read-only.

## Routing

The resource monitor reads host memory through psutil and container limits through cgroups v1/v2 when available. The router filters candidates by estimated memory needs, using a 2× incremental RSS safety factor for unloaded models and a 64 MiB reserve for an active session. Auto mode additionally filters by measured benchmark accuracy. It minimizes estimated inference latency plus switching cost. Runtime estimates use exponential moving averages (alpha 0.2). Fast, accurate and efficient modes prioritize inference latency, benchmark accuracy and incremental RSS respectively.

Only one local session is kept active to limit memory. This reduces residency but makes switches expensive. A lock serializes API inference. The cloud path is invoked when local routing fails and permission permits it, not on every possible runtime failure. In auto mode an additional unverified-accuracy permission is required. Cloud confidence is null rather than fabricated.

## Deployment and observability

Docker Compose runs an API with a 1 GiB memory limit and two CPUs and a dashboard with a 512 MiB limit and one CPU. ONNX Runtime uses two threads in the container. The dashboard exposes live inference, benchmarks and system monitoring. Runtime telemetry tracks requests, loads and latency EMAs. MLflow imports offline experimental CSVs into six experiments; it is not required for serving.

## Trade-offs

The single-session policy can retain a slower warm model indefinitely under a myopic cost estimate. Memory safety margins are heuristic and do not guarantee absence of OOM. CPU utilization is not necessarily normalized to the container quota. Runtime statistics reset on restart. The API is intended for localhost use and does not implement authentication or production traffic management. Cloud execution transmits input to a third party.
