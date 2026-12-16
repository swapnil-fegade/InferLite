import time
import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="InferLite", page_icon="⚡", layout="wide")


# -------------------------------
# API Communication
# -------------------------------


def get_api(endpoint):
    response = requests.get(f"{API_URL}{endpoint}", timeout=10)

    response.raise_for_status()

    return response.json()


def predict_api(payload):
    response = requests.post(f"{API_URL}/predict", json=payload, timeout=60)

    if not response.ok:
        raise RuntimeError(response.text)

    return response.json()


# -------------------------------
# Header
# -------------------------------

st.title("⚡ InferLite")

st.caption("Resource-Aware Adaptive AI Inference Engine")

try:
    health = get_api("/health")
    model_data = get_api("/models")

    profiles = pd.DataFrame(model_data["available_models"])

except requests.RequestException:
    st.error("Cannot connect to InferLite API. Ensure the FastAPI server is running.")

    st.stop()


st.sidebar.success("API Online")

st.sidebar.write("Active model:", health["active_model"] or "Not loaded")

st.sidebar.write(f"Uptime: {health['uptime_seconds']:.0f} sec")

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

live_tab, benchmark_tab, system_tab = st.tabs(
    ["Live Inference", "Benchmark Analytics", "System Monitor"]
)


# -------------------------------
# Live Inference
# -------------------------------

with live_tab:
    st.subheader("Adaptive Sentiment Inference")

    text = st.text_area(
        "Enter text", value="This product is absolutely amazing.", height=120
    )

    c1, c2 = st.columns(2)

    mode = c1.selectbox("Inference mode", ["auto", "fast", "accurate", "efficient"])

    min_accuracy = c2.slider(
        "Minimum benchmark accuracy (%)",
        min_value=85.0,
        max_value=95.0,
        value=90.0,
        step=0.5,
        disabled=(mode != "auto"),
    )

    if st.button("Run Inference", type="primary", use_container_width=True):
        if not text.strip():
            st.warning("Please enter some text.")

        else:
            payload = {"text": text, "mode": mode, "min_accuracy": min_accuracy / 100}

            try:
                with st.spinner("Running inference..."):
                    start = time.perf_counter()

                    result = predict_api(payload)

                    result["client_latency_ms"] = (time.perf_counter() - start) * 1000

                    st.session_state["result"] = result

            except (requests.RequestException, RuntimeError) as e:
                st.session_state.pop("result", None)
                st.error(str(e))

    if "result" in st.session_state:
        result = st.session_state["result"]

        st.divider()

        if result["prediction"] == "POSITIVE":
            st.success("Prediction: POSITIVE")

        else:
            st.error("Prediction: NEGATIVE")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Confidence", f"{result['confidence'] * 100:.2f}%")

        c2.metric("Model Used", result["model_used"].upper())

        c3.metric("Inference Latency", f"{result['inference_ms']:.2f} ms")

        c4.metric("Client Latency", f"{result['client_latency_ms']:.2f} ms")

        if result["model_switched"]:
            st.warning(
                "Model loaded or switched. "
                f"Loading time: "
                f"{result['model_load_ms']:.2f} ms"
            )

        else:
            st.success("Warm inference: active session reused.")

        st.subheader("Routing Explanation")

        routing = result["routing"]

        st.info(routing["reason"])

        c1, c2, c3 = st.columns(3)

        c1.metric("Benchmark Accuracy", f"{routing['benchmark_accuracy'] * 100:.2f}%")

        c2.metric("Expected Median Latency", f"{routing['expected_latency_ms']:.2f} ms")

        c3.metric("Available RAM at Routing", f"{routing['available_ram_mib']:.0f} MiB")

        # Latency breakdown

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

        fig = px.bar(
            latency_data,
            x="Stage",
            y="Latency (ms)",
            color="Stage",
            title="Engine Latency Breakdown",
            text_auto=".2f",
        )

        fig.update_layout(
            showlegend=False, height=300, margin=dict(l=20, r=20, t=50, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)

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

        c1, c2, c3 = st.columns(3)

        c1.metric("CPU Utilization", f"{system['cpu_percent']:.1f}%")

        c2.metric("RAM Utilization", f"{system['ram_usage_percent']:.1f}%")

        c3.metric("API Process Memory", f"{system['process_rss_mib']:.2f} MiB")

        st.write("CPU Usage")

        st.progress(min(system["cpu_percent"] / 100, 1.0))

        st.write("RAM Usage")

        st.progress(min(system["ram_usage_percent"] / 100, 1.0))

        c1, c2 = st.columns(2)

        c1.metric("Total System RAM", f"{system['total_ram_mib'] / 1024:.2f} GiB")

        c2.metric(
            "Available System RAM", f"{system['available_ram_mib'] / 1024:.2f} GiB"
        )

        if system["ram_usage_percent"] >= 90:
            st.warning("High system memory pressure detected.")

        st.button("Refresh system metrics")

    except requests.RequestException as e:
        st.error(str(e))


st.divider()

st.caption("InferLite | ONNX Runtime | INT8 Quantization | FastAPI | Streamlit")
