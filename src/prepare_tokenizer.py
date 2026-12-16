from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

TOKENIZER_PATH = ROOT / "models" / "tokenizer"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

tokenizer.save_pretrained(TOKENIZER_PATH)

print(f"Tokenizer saved to: {TOKENIZER_PATH}")
