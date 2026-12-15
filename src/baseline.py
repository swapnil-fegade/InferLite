import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

# Load tokenizer and pretrained model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

model.eval()


def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)

    start = time.perf_counter()

    with torch.inference_mode():
        outputs = model(**inputs)

    latency = (time.perf_counter() - start) * 1000

    probabilities = torch.softmax(outputs.logits, dim=1)
    confidence, prediction = torch.max(probabilities, dim=1)

    return {
        "prediction": model.config.id2label[prediction.item()],
        "confidence": round(confidence.item(), 4),
        "latency_ms": round(latency, 2),
    }


if __name__ == "__main__":
    # Warm-up inference
    predict("Warm-up request")

    while True:
        text = input("\nEnter text (or 'exit'): ")

        if text.lower() == "exit":
            break

        print(predict(text))
