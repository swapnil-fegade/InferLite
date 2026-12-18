import psutil
import time
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal


from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.engine import InferenceEngine

from src.monitor import ResourceMonitor

engine = None
engine_lock = Lock()
start_time = time.time()

monitor = ResourceMonitor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine

    print("Initializing InferLite...")

    engine = InferenceEngine()

    print("InferLite is ready!")

    yield

    engine = None

    print("InferLite stopped.")


app = FastAPI(
    title="InferLite API",
    description=(
        "Resource-aware adaptive AI inference using ONNX Runtime and INT8 quantization."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


# Request schema
class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)

    mode: Literal["auto", "fast", "accurate", "efficient"] = "auto"

    min_accuracy: float = Field(default=0.90, ge=0, le=1)

    allow_cloud: bool = False
    allow_unverified_cloud: bool = False


@app.get("/")
def root():
    return {
        "name": "InferLite",
        "version": "0.1.0",
        "status": "running",
        "documentation": "/docs",
    }


@app.get("/health")
def health():
    with engine_lock:
        active_model = engine.active_model

    return {
        "status": "healthy",
        "active_model": active_model,
        "uptime_seconds": round(time.time() - start_time, 2),
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        with engine_lock:
            result = engine.predict(
                text=request.text,
                mode=request.mode,
                min_accuracy=request.min_accuracy,
                allow_cloud=request.allow_cloud,
                allow_unverified_cloud=request.allow_unverified_cloud,
            )

        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/models")
def models():
    with engine_lock:
        profiles = engine.router.profiles.to_dict(orient="records")
        active_model = engine.active_model

    return {"available_models": profiles, "active_model": active_model}


@app.get("/system")
def system():
    return monitor.snapshot()


@app.get("/telemetry")
def telemetry():
    with engine_lock:
        return {
            "active_model": engine.active_model,
            "runtime_stats": {
                model: stats.copy()
                for model, stats in engine.router.runtime_stats.items()
            },
            "cloud_stats": engine.cloud_stats.copy(),
        }


@app.get("/cloud/status")
def cloud_status():
    return {
        "enabled": engine.cloud.enabled,
        "configured": engine.cloud.available,
        "provider": "groq",
        "model": engine.cloud.model,
        "accuracy_verified": False,
    }
