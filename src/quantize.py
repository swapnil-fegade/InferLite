from pathlib import Path

from onnxruntime.quantization import quantize_dynamic, QuantType

FP32_PATH = "models/model_fp32.onnx"
INT8_PATH = "models/model_int8.onnx"

print("Starting dynamic INT8 quantization...")

quantize_dynamic(
    model_input=FP32_PATH, model_output=INT8_PATH, weight_type=QuantType.QInt8
)

fp32_size = Path(FP32_PATH).stat().st_size / 1e6
int8_size = Path(INT8_PATH).stat().st_size / 1e6

reduction = (1 - int8_size / fp32_size) * 100

print("\nQuantization completed!")
print(f"FP32 size: {fp32_size:.2f} MB")
print(f"INT8 size: {int8_size:.2f} MB")
print(f"Size reduction: {reduction:.2f}%")
print(f"Compression ratio: {fp32_size / int8_size:.2f}x")
