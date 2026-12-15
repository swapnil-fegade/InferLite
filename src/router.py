from pathlib import Path

import pandas as pd
import psutil


ROOT = Path(__file__).resolve().parents[1]


class AdaptiveRouter:
    def __init__(self):
        self.profiles = pd.read_csv(ROOT / "experiments/comparison.csv")

        # Only deploy ONNX models
        self.profiles = self.profiles[
            self.profiles["model"].isin(["fp32", "int8"])
        ].copy()

    def select_model(self, mode="auto", min_accuracy=0.90, available_ram=None):
        valid_modes = {"auto", "fast", "accurate", "efficient"}

        if mode not in valid_modes:
            raise ValueError("Invalid inference mode")

        if not 0 <= min_accuracy <= 1:
            raise ValueError("Accuracy must be between 0 and 1")

        if available_ram is None:
            available_ram = psutil.virtual_memory().available / (1024**2)

        # Provisional memory safety factor
        candidates = self.profiles[
            self.profiles["incremental_rss_mib"] * 2 <= available_ram
        ].copy()

        if mode == "auto":
            candidates = candidates[candidates["accuracy"] >= min_accuracy]

        if candidates.empty:
            raise RuntimeError("No model satisfies the constraints")

        if mode == "accurate":
            selected = candidates.sort_values(
                ["accuracy", "median_latency_ms"], ascending=[False, True]
            ).iloc[0]

            reason = "Highest benchmark accuracy"

        elif mode == "efficient":
            selected = candidates.sort_values("incremental_rss_mib").iloc[0]

            reason = "Lowest benchmark memory usage"

        else:
            selected = candidates.sort_values("median_latency_ms").iloc[0]

            if mode == "auto":
                reason = (
                    "Lowest benchmark latency among models "
                    f"meeting the {min_accuracy:.1%} accuracy "
                    "requirement and memory constraints"
                )
            else:
                reason = "Lowest eligible benchmark latency"

        return {
            "model": str(selected["model"]),
            "mode": mode,
            "reason": reason,
            "available_ram_mib": round(available_ram, 2),
            "expected_latency_ms": round(float(selected["median_latency_ms"]), 2),
            "benchmark_accuracy": float(selected["accuracy"]),
            "incremental_rss_mib": round(float(selected["incremental_rss_mib"]), 2),
        }


if __name__ == "__main__":
    router = AdaptiveRouter()

    for mode in ["auto", "fast", "accurate", "efficient"]:
        print(f"\nMode: {mode}")
        print(router.select_model(mode))
