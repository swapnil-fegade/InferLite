import time
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal

import psutil
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.engine import InferenceEngine


engine = None
engine_lock = Lock()
start_time = time.time()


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
                text=request.text, mode=request.mode, min_accuracy=request.min_accuracy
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
    memory = psutil.virtual_memory()

    process = psutil.Process()

    return {
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "total_ram_mib": round(memory.total / (1024**2), 2),
        "available_ram_mib": round(memory.available / (1024**2), 2),
        "ram_usage_percent": memory.percent,
        "process_rss_mib": round(process.memory_info().rss / (1024**2), 2),
    }
