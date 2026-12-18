import time
import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="InferLite",
    page_icon="\u26a1",
    layout="wide",
)


# -------------------------------
# API Communication
# -------------------------------


def get_api(endpoint):
    response = requests.get(f"{API_URL}{endpoint}", timeout=10)

    response.raise_for_status()

    return response.json()


def predict_api(payload):
    response = requests.post(
        f"{API_URL}/predict",
        json=payload,
        timeout=60,
    )

    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text

        raise RuntimeError(f"HTTP {response.status_code}: {detail}")

    return response.json()


def format_metric(value, suffix="", decimals=2, scale=1):
    if value is None:
        return "N/A"

    return f"{value * scale:.{decimals}f}{suffix}"


# -------------------------------
# Header
# -------------------------------

st.title("\u26a1 InferLite")

st.caption("Resource-Aware Hybrid AI Inference Engine")

try:
    health = get_api("/health")
    model_data = get_api("/models")
    cloud_status = get_api("/cloud/status")

    profiles = pd.DataFrame(model_data["available_models"])

except requests.RequestException:
    st.error("Cannot connect to InferLite API. Ensure the FastAPI server is running.")
    st.stop()


st.sidebar.header("Deployment Status")

st.sidebar.success("API Online")

active_model_slot = st.sidebar.empty()

active_model_slot.write(f"Active local model: {health['active_model'] or 'Not loaded'}")

st.sidebar.write(f"Uptime: {health['uptime_seconds']:.0f} sec")

st.sidebar.divider()

st.sidebar.subheader("Cloud Provider")

if cloud_status["configured"]:
    st.sidebar.success("Cloud configured")

    st.sidebar.write("Provider:", cloud_status["provider"].title())

    st.sidebar.caption(cloud_status["model"])

    if not cloud_status["accuracy_verified"]:
        st.sidebar.warning("Cloud accuracy not benchmarked")

else:
    st.sidebar.info("Local-only deployment")

st.sidebar.divider()

st.sidebar.button("Refresh dashboard")


# -------------------------------
# Benchmark Highlights
# -------------------------------

fp32 = profiles[profiles["model"] == "fp32"].iloc[0]

int8 = profiles[profiles["model"] == "int8"].iloc[0]

compression = (1 - int8["model_size_mb"] / fp32["model_size_mb"]) * 100

speedup = fp32["median_latency_ms"] / int8["median_latency_ms"]

ram_reduction = (1 - int8["incremental_rss_mib"] / fp32["incremental_rss_mib"]) * 100

c1, c2, c3, c4 = st.columns(4)

c1.metric("Model Size Reduction", f"{compression:.2f}%")

c2.metric("Median Inference Speedup", f"{speedup:.2f}x")

c3.metric("Incremental RAM Reduction", f"{ram_reduction:.2f}%")

c4.metric("INT8 Accuracy", f"{int8['accuracy'] * 100:.2f}%")

st.caption("All headline improvements are relative to ONNX FP32.")

st.divider()


# -------------------------------
# Tabs
# -------------------------------

live_tab, benchmark_tab, system_tab, telemetry_tab = st.tabs(
    [
        "Live Inference",
        "Benchmark Analytics",
        "System Monitor",
        "Runtime Telemetry",
    ]
)


# -------------------------------
# Live Inference
# -------------------------------

with live_tab:
    st.subheader("Adaptive Hybrid Sentiment Inference")

    text = st.text_area(
        "Enter text",
        value="This product is absolutely amazing.",
        height=120,
        max_chars=10000,
    )

    c1, c2 = st.columns(2)

    mode = c1.selectbox(
        "Inference mode",
        ["auto", "fast", "accurate", "efficient"],
    )

    min_accuracy = c2.slider(
        "Minimum benchmark accuracy (%)",
        min_value=85.0,
        max_value=100.0,
        value=90.0,
        step=0.5,
        disabled=(mode != "auto"),
    )

    st.markdown("#### Cloud Fallback Settings")

    allow_cloud = st.checkbox(
        "Allow external cloud inference",
        value=False,
        disabled=not cloud_status["configured"],
    )

    allow_unverified_cloud = False

    if allow_cloud and cloud_status["configured"]:
        st.warning(
            "If local inference is unavailable, "
            "your input text may be transmitted to Groq."
        )

        if mode == "auto":
            allow_unverified_cloud = st.checkbox(
                "Accept unverified cloud accuracy",
                value=False,
            )

            st.caption(
                "Cloud predictions are not guaranteed "
                "to meet the selected accuracy threshold."
            )
        else:
            st.caption(
                "Cloud fallback is permitted if no local "
                "model satisfies the resource constraints."
            )

    else:
        st.caption("Local-only processing. Input text will not be sent to Groq.")

    if st.button(
        "Run Inference",
        type="primary",
        use_container_width=True,
    ):
        if not text.strip():
            st.warning("Please enter some text.")

        else:
            payload = {
                "text": text,
                "mode": mode,
                "min_accuracy": min_accuracy / 100,
                "allow_cloud": (allow_cloud and cloud_status["configured"]),
                "allow_unverified_cloud": (allow_cloud and allow_unverified_cloud),
            }

            try:
                with st.spinner("Running inference..."):
                    start = time.perf_counter()

                    result = predict_api(payload)

                    result["client_latency_ms"] = (time.perf_counter() - start) * 1000

                    st.session_state["result"] = result

                    if result["execution_target"] == "local":
                        active_model_slot.write(
                            f"Active local model: {result['model_used']}"
                        )

            except (
                requests.RequestException,
                RuntimeError,
            ) as e:
                st.session_state.pop("result", None)

                st.error(str(e))

    if "result" in st.session_state:
        result = st.session_state["result"]

        target = result.get("execution_target", "local")

        is_cloud = target == "cloud"

        routing = result["routing"]

        st.divider()

        if result["prediction"] == "POSITIVE":
            st.success("Prediction: POSITIVE")
        else:
            st.warning("Prediction: NEGATIVE")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Confidence",
            format_metric(
                result.get("confidence"),
                suffix="%",
                scale=100,
            ),
        )

        c2.metric(
            "Execution Target",
            target.upper(),
        )

        c3.metric(
            "Engine Latency",
            format_metric(
                result.get("total_latency_ms"),
                suffix=" ms",
            ),
        )

        c4.metric(
            "Client Latency",
            format_metric(
                result.get("client_latency_ms"),
                suffix=" ms",
            ),
        )

        st.markdown("#### Execution Details")

        c1, c2 = st.columns(2)

        c1.markdown(f"**Model:** {result['model_used']}")

        c2.markdown(f"**Provider:** {result.get('provider', 'onnxruntime')}")

        if is_cloud:
            st.info("Cloud fallback executed successfully.")

            st.warning("Cloud confidence and benchmark accuracy are unavailable.")

        elif result["model_switched"]:
            st.warning(
                "Model loaded or switched. "
                f"Loading time: "
                f"{result['model_load_ms']:.2f} ms"
            )

        else:
            st.success("Warm inference: active session reused.")

        # Routing explanation

        st.subheader("Routing Explanation")

        st.info(routing["reason"])

        if is_cloud:
            st.write(
                "**Fallback reason:**",
                routing.get(
                    "fallback_reason",
                    "Local inference unavailable",
                ),
            )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Benchmark Accuracy",
            format_metric(
                routing.get("benchmark_accuracy"),
                suffix="%",
                scale=100,
            ),
        )

        c2.metric(
            "Estimated Inference Latency",
            format_metric(
                routing.get("expected_latency_ms"),
                suffix=" ms",
            ),
        )

        c3.metric(
            "Available RAM at Routing",
            format_metric(
                routing.get("available_ram_mib"),
                suffix=" MiB",
                decimals=0,
            ),
        )

        if not is_cloud:
            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Estimated Loading Cost",
                format_metric(
                    routing.get("expected_switching_cost_ms"),
                    suffix=" ms",
                ),
            )

            c2.metric(
                "Required RAM Headroom",
                format_metric(
                    routing.get("required_ram_mib"),
                    suffix=" MiB",
                ),
            )

            c3.metric(
                "Session Reused",
                "Yes" if routing.get("session_reused") else "No",
            )

        # Latency breakdown

        if is_cloud:
            usage = result.get("usage") or {}

            queue_ms = (usage.get("queue_time") or 0) * 1000

            prompt_ms = (usage.get("prompt_time") or 0) * 1000

            completion_ms = (usage.get("completion_time") or 0) * 1000

            cloud_ms = result["inference_ms"]

            other_ms = max(
                0,
                cloud_ms - queue_ms - prompt_ms - completion_ms,
            )

            engine_overhead_ms = max(
                0,
                result["total_latency_ms"] - cloud_ms,
            )

            latency_data = pd.DataFrame(
                {
                    "Stage": [
                        "Provider Queue",
                        "Prompt Processing",
                        "Token Generation",
                        "Other Request Overhead",
                        "Local Engine Overhead",
                    ],
                    "Latency (ms)": [
                        queue_ms,
                        prompt_ms,
                        completion_ms,
                        other_ms,
                        engine_overhead_ms,
                    ],
                }
            )

            chart_title = "Cloud Latency Breakdown"

            st.markdown("#### Token Usage")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Prompt Tokens",
                usage.get("prompt_tokens", "N/A"),
            )

            c2.metric(
                "Completion Tokens",
                usage.get("completion_tokens", "N/A"),
            )

            c3.metric(
                "Total Tokens",
                usage.get("total_tokens", "N/A"),
            )

            st.caption(
                "Provider timing fields may be unavailable. "
                "Unattributed time is included in other "
                "request overhead."
            )

        else:
            other_ms = max(
                0,
                result["total_latency_ms"]
                - result["model_load_ms"]
                - result["inference_ms"],
            )

            latency_data = pd.DataFrame(
                {
                    "Stage": [
                        "Model Loading",
                        "Model Inference",
                        "Other Engine Processing",
                    ],
                    "Latency (ms)": [
                        result["model_load_ms"],
                        result["inference_ms"],
                        other_ms,
                    ],
                }
            )

            chart_title = "Local Latency Breakdown"

        fig = px.bar(
            latency_data,
            x="Stage",
            y="Latency (ms)",
            color="Stage",
            title=chart_title,
            text_auto=".2f",
        )

        fig.update_layout(
            showlegend=False,
            height=350,
            margin=dict(l=20, r=20, t=50, b=20),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        with st.expander("Raw API Response"):
            st.json(result)

# -------------------------------
# Benchmark Analytics
# -------------------------------

with benchmark_tab:
    st.subheader("Model Performance Comparison")

    benchmark = profiles.copy()

    benchmark["model"] = benchmark["model"].str.upper()

    benchmark["accuracy_pct"] = benchmark["accuracy"] * 100

    charts = [
        ("model_size_mb", "Model Size (MB)"),
        ("median_latency_ms", "Median Latency (ms)"),
        ("p95_latency_ms", "P95 Latency (ms)"),
        ("throughput_samples_sec", "Throughput (samples/sec)"),
        ("incremental_rss_mib", "Incremental RAM (MiB)"),
        ("accuracy_pct", "Accuracy (%)"),
    ]

    for i in range(0, len(charts), 2):
        columns = st.columns(2)

        for col, (metric, title) in zip(columns, charts[i : i + 2]):
            fig = px.bar(
                benchmark,
                x="model",
                y=metric,
                color="model",
                title=title,
                text_auto=".2f",
                color_discrete_map={"FP32": "#3B82F6", "INT8": "#14B8A6"},
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title=None,
                yaxis_title=title,
                height=300,
                margin=dict(l=20, r=20, t=50, b=20),
            )

            col.plotly_chart(fig, use_container_width=True)

    st.subheader("Complete Benchmark Results")

    st.dataframe(benchmark.round(4), use_container_width=True)

    st.download_button(
        "Download Benchmark CSV",
        data=benchmark.to_csv(index=False),
        file_name="inferlite_benchmarks.csv",
        mime="text/csv",
    )


# -------------------------------
# System Monitor
# -------------------------------

with system_tab:
    st.subheader("System Resource Monitor")

    st.caption("Snapshot updated whenever the dashboard reruns.")

    try:
        system = get_api("/system")

        memory_source = system.get("memory_source", "psutil")

        container_aware = memory_source.startswith("cgroup")

        if container_aware:
            st.success(f"Container-aware monitoring: {memory_source}")
        else:
            st.info("System-level memory monitoring")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "System CPU Utilization",
            f"{system['cpu_percent']:.1f}%",
        )

        c2.metric(
            "RAM Utilization",
            f"{system['ram_usage_percent']:.1f}%",
        )

        c3.metric(
            "API Process Memory",
            f"{system['process_rss_mib']:.2f} MiB",
        )

        st.write("CPU Usage")

        st.progress(
            min(
                max(system["cpu_percent"] / 100, 0),
                1.0,
            )
        )

        st.write("Memory Budget Utilization")

        st.progress(
            min(
                max(
                    system["ram_usage_percent"] / 100,
                    0,
                ),
                1.0,
            )
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Container Memory Limit" if container_aware else "Total System RAM",
            f"{system['total_ram_mib']:.2f} MiB",
        )

        c2.metric(
            "Available Memory",
            f"{system['available_ram_mib']:.2f} MiB",
        )

        c3.metric(
            "Used Memory",
            format_metric(
                system.get("used_ram_mib"),
                suffix=" MiB",
            ),
        )

        if system["ram_usage_percent"] >= 90:
            st.warning("High memory pressure detected.")

        st.caption(
            "CPU utilization is system-level. "
            "Memory utilization respects detected "
            "container limits."
        )

        st.button("Refresh system metrics")

    except requests.RequestException as e:
        st.error(str(e))


# -------------------------------
# Runtime Telemetry
# -------------------------------

with telemetry_tab:
    st.subheader("Runtime Performance Telemetry")

    st.caption(
        "Live performance estimates and execution statistics since the API started."
    )

    try:
        telemetry = get_api("/telemetry")

        stats = telemetry["runtime_stats"]

        cloud_stats = telemetry.get("cloud_stats", {})

        local_requests = sum(item["requests"] for item in stats.values())

        local_loads = sum(item["loads"] for item in stats.values())

        reused_sessions = local_requests - local_loads

        reuse_rate = reused_sessions / local_requests * 100 if local_requests else 0

        cloud_requests = cloud_stats.get("requests", 0)

        cloud_successes = cloud_stats.get("successes", 0)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Local Executions",
            local_requests,
        )

        c2.metric(
            "Model Loads",
            local_loads,
        )

        c3.metric(
            "Session Reuse Rate",
            f"{reuse_rate:.1f}%" if local_requests else "N/A",
        )

        c4.metric(
            "Cloud Attempts",
            cloud_requests,
        )

        st.markdown("#### Local Model Statistics")

        runtime_df = pd.DataFrame.from_dict(
            stats,
            orient="index",
        )

        runtime_df.index.name = "model"

        runtime_df = runtime_df.reset_index()

        runtime_df["model"] = runtime_df["model"].str.upper()

        st.dataframe(
            runtime_df.round(2),
            use_container_width=True,
            hide_index=True,
        )

        c1, c2 = st.columns(2)

        runtime_charts = [
            (
                "inference_ema_ms",
                "Runtime Inference EMA (ms)",
            ),
            (
                "load_ema_ms",
                "Runtime Loading EMA (ms)",
            ),
        ]

        for col, (metric, title) in zip(
            [c1, c2],
            runtime_charts,
        ):
            chart_data = runtime_df.dropna(subset=[metric])

            if chart_data.empty:
                col.info("Not enough runtime measurements.")

            else:
                fig = px.bar(
                    chart_data,
                    x="model",
                    y=metric,
                    color="model",
                    title=title,
                    text_auto=".2f",
                    color_discrete_map={
                        "FP32": "#3B82F6",
                        "INT8": "#14B8A6",
                    },
                )

                fig.update_layout(
                    showlegend=False,
                    height=300,
                    margin=dict(l=20, r=20, t=50, b=20),
                )

                col.plotly_chart(
                    fig,
                    use_container_width=True,
                )

        st.divider()

        st.markdown("#### Cloud Statistics")

        cloud_failures = cloud_stats.get("failures", 0)

        average_cloud_latency = (
            cloud_stats.get("total_latency_ms", 0) / cloud_successes
            if cloud_successes
            else None
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Cloud Attempts",
            cloud_requests,
        )

        c2.metric(
            "Successful Requests",
            cloud_successes,
        )

        c3.metric(
            "Failed Requests",
            cloud_failures,
        )

        c4.metric(
            "Mean Cloud Latency",
            format_metric(
                average_cloud_latency,
                suffix=" ms",
            ),
        )

        st.caption(
            "Telemetry resets when the API restarts. "
            "EMA values are smoothed runtime estimates, "
            "not controlled benchmark measurements."
        )

        st.download_button(
            "Download Runtime Telemetry",
            data=runtime_df.to_csv(index=False),
            file_name="inferlite_runtime_telemetry.csv",
            mime="text/csv",
        )

        with st.expander("Raw Telemetry"):
            st.json(telemetry)

        st.button("Refresh telemetry")

    except requests.RequestException as e:
        st.error(str(e))


st.divider()

st.caption(
    "InferLite | ONNX Runtime | INT8 Quantization | Groq | FastAPI | Streamlit | Docker"
)
