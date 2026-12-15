import time

import numpy as np
import onnxruntime as ort

from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

fp32_session = ort.InferenceSession(
    "models/model_fp32.onnx", providers=["CPUExecutionProvider"]
)

int8_session = ort.InferenceSession(
    "models/model_int8.onnx", providers=["CPUExecutionProvider"]
)

LABELS = ["NEGATIVE", "POSITIVE"]


def predict(text, session):
    inputs = tokenizer(text, return_tensors="np", truncation=True, max_length=512)

    start = time.perf_counter()

    logits = session.run(
        None,
        {"input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"]},
    )[0]

    latency = (time.perf_counter() - start) * 1000

    # Numerically stable softmax
    exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))

    probabilities = exp / exp.sum(axis=1, keepdims=True)

    prediction = np.argmax(probabilities[0])

    return {
        "prediction": LABELS[prediction],
        "confidence": round(float(probabilities[0][prediction]), 4),
        "latency_ms": round(latency, 2),
    }


if __name__ == "__main__":
    # Warm up both models
    predict("Warm-up request", fp32_session)
    predict("Warm-up request", int8_session)

    while True:
        text = input("\nEnter text (or 'exit'): ")

        if text.lower() == "exit":
            break

        print("ONNX FP32:", predict(text, fp32_session))
        print("ONNX INT8:", predict(text, int8_session))
