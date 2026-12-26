import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MODELS = ROOT / "models"


def run_module(module):
    print(f"\nRunning {module}...\n")

    subprocess.run(
        [sys.executable, "-m", module],
        cwd=ROOT,
        check=True,
    )


def main():
    MODELS.mkdir(parents=True, exist_ok=True)

    run_module("src.prepare_tokenizer")
    run_module("src.export_onnx")
    run_module("src.quantize")

    required_files = [
        MODELS / "model_fp32.onnx",
        MODELS / "model_int8.onnx",
        MODELS / "tokenizer",
    ]

    for path in required_files:
        if not path.exists():
            raise RuntimeError(f"Missing model artifact: {path}")

    print("\nAll model artifacts prepared successfully.")


if __name__ == "__main__":
    main()
