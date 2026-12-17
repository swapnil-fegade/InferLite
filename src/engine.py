import os
import gc
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from transformers import AutoTokenizer
from src.router import AdaptiveRouter


ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

LABELS = ["NEGATIVE", "POSITIVE"]


class InferenceEngine:
    def __init__(self):
        self.router = AdaptiveRouter()

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(ROOT / "models" / "tokenizer"), local_files_only=True
        )

        self.session = None
        self.active_model = None

    def load_model(self, model_name):
        if self.active_model == model_name:
            return False

        # Release previous model
        self.session = None
        self.active_model = None

        gc.collect()

        options = ort.SessionOptions()

        options.intra_op_num_threads = int(os.getenv("ORT_NUM_THREADS", "4"))
        options.inter_op_num_threads = 1

        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        model_path = ROOT / "models" / f"model_{model_name}.onnx"

        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )

        self.active_model = model_name

        return True

    def predict(self, text, mode="auto", min_accuracy=0.90):
        if not text.strip():
            raise ValueError("Input cannot be empty")

        total_start = time.perf_counter()

        decision = self.router.select_model(
            mode=mode,
            min_accuracy=min_accuracy,
            active_model=self.active_model,
        )

        load_start = time.perf_counter()

        switched = self.load_model(decision["model"])

        load_ms = (time.perf_counter() - load_start) * 1000 if switched else 0

        inputs = self.tokenizer(
            text, return_tensors="np", truncation=True, max_length=128
        )

        start = time.perf_counter()

        logits = self.session.run(
            None,
            {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"],
            },
        )[0]

        inference_ms = (time.perf_counter() - start) * 1000

        self.router.record_execution(
            model=self.active_model,
            inference_ms=inference_ms,
            load_ms=load_ms,
            switched=switched,
        )

        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))

        probs = exp / exp.sum(axis=1, keepdims=True)

        prediction = int(np.argmax(probs[0]))

        total_ms = (time.perf_counter() - total_start) * 1000

        return {
            "prediction": LABELS[prediction],
            "confidence": round(float(probs[0][prediction]), 4),
            "model_used": self.active_model,
            "model_switched": switched,
            "model_load_ms": round(load_ms, 2),
            "inference_ms": round(inference_ms, 2),
            "total_latency_ms": round(total_ms, 2),
            "routing": decision,
        }


if __name__ == "__main__":
    from pprint import pprint

    engine = InferenceEngine()

    while True:
        text = input("\nEnter text (or exit): ")

        if text.lower() == "exit":
            break

        mode = input("Mode [auto/fast/accurate/efficient]: ").strip().lower() or "auto"

        try:
            pprint(engine.predict(text, mode))

        except (ValueError, RuntimeError) as e:
            print(f"Error: {e}")
