from pathlib import Path

import pandas as pd

from src.monitor import ResourceMonitor


ROOT = Path(__file__).resolve().parents[1]

MEMORY_SAFETY_FACTOR = 2.0
WARM_MEMORY_RESERVE_MIB = 64.0

# Initial estimates from previous native benchmarks
DEFAULT_LOAD_MS = {
    "fp32": 1050.0,
    "int8": 500.0,
}

EMA_ALPHA = 0.2


class RoutingError(RuntimeError):
    pass


class AdaptiveRouter:
    def __init__(self):
        self.monitor = ResourceMonitor()

        self.profiles = pd.read_csv(ROOT / "experiments/comparison.csv")

        self.profiles = self.profiles[
            self.profiles["model"].isin(["fp32", "int8"])
        ].copy()

        self.runtime_stats = {
            model: {
                "requests": 0,
                "loads": 0,
                "inference_ema_ms": None,
                "load_ema_ms": None,
            }
            for model in ["fp32", "int8"]
        }

    @staticmethod
    def _ema(previous, current):
        if previous is None:
            return current

        return EMA_ALPHA * current + (1 - EMA_ALPHA) * previous

    def record_execution(
        self,
        model,
        inference_ms,
        load_ms,
        switched,
    ):
        stats = self.runtime_stats[model]

        stats["requests"] += 1

        stats["inference_ema_ms"] = self._ema(
            stats["inference_ema_ms"],
            inference_ms,
        )

        if switched:
            stats["loads"] += 1

            stats["load_ema_ms"] = self._ema(
                stats["load_ema_ms"],
                load_ms,
            )

    def select_model(
        self,
        mode="auto",
        min_accuracy=0.90,
        available_ram=None,
        active_model=None,
    ):
        valid_modes = {"auto", "fast", "accurate", "efficient"}

        if mode not in valid_modes:
            raise ValueError("Invalid inference mode")

        if not 0 <= min_accuracy <= 1:
            raise ValueError("Accuracy must be between 0 and 1")

        memory_source = "override"

        if available_ram is None:
            resources = self.monitor.snapshot(include_cpu=False)

            available_ram = resources["available_ram_mib"]
            memory_source = resources["memory_source"]

        candidates = []

        for _, profile in self.profiles.iterrows():
            model = str(profile["model"])
            accuracy = float(profile["accuracy"])
            memory = float(profile["incremental_rss_mib"])

            is_active = model == active_model

            # Active sessions do not need to be loaded again.
            required_ram = (
                WARM_MEMORY_RESERVE_MIB if is_active else memory * MEMORY_SAFETY_FACTOR
            )

            if required_ram > available_ram:
                continue

            if mode == "auto" and accuracy < min_accuracy:
                continue

            stats = self.runtime_stats[model]

            inference_ms = stats["inference_ema_ms"]

            if inference_ms is None:
                inference_ms = float(profile["median_latency_ms"])

            load_ms = stats["load_ema_ms"]

            if load_ms is None:
                load_ms = DEFAULT_LOAD_MS[model]

            switching_cost = 0.0 if is_active else load_ms

            candidates.append(
                {
                    "model": model,
                    "accuracy": accuracy,
                    "memory": memory,
                    "required_ram": required_ram,
                    "inference_ms": inference_ms,
                    "switching_cost": switching_cost,
                    "estimated_total_ms": (inference_ms + switching_cost),
                    "is_active": is_active,
                }
            )

        if not candidates:
            raise RoutingError("No model satisfies the memory and accuracy constraints")

        if mode == "accurate":
            selected = min(
                candidates,
                key=lambda x: (
                    -x["accuracy"],
                    x["inference_ms"],
                ),
            )

            reason = "Highest eligible benchmark accuracy"

        elif mode == "efficient":
            selected = min(
                candidates,
                key=lambda x: x["memory"],
            )

            reason = "Lowest eligible benchmark memory usage"

        elif mode == "fast":
            selected = min(
                candidates,
                key=lambda x: x["inference_ms"],
            )

            reason = "Lowest estimated inference latency"

        else:
            selected = min(
                candidates,
                key=lambda x: x["estimated_total_ms"],
            )

            if selected["is_active"]:
                reason = (
                    "Reusing active model to avoid loading "
                    "overhead while satisfying memory and "
                    f"{min_accuracy:.1%} accuracy constraints"
                )
            else:
                reason = (
                    "Lowest estimated inference and loading cost among eligible models"
                )

        return {
            "model": selected["model"],
            "mode": mode,
            "reason": reason,
            "available_ram_mib": round(available_ram, 2),
            "memory_source": memory_source,
            "expected_latency_ms": round(selected["inference_ms"], 2),
            "expected_switching_cost_ms": round(selected["switching_cost"], 2),
            "expected_total_latency_ms": round(selected["estimated_total_ms"], 2),
            "benchmark_accuracy": selected["accuracy"],
            "incremental_rss_mib": round(selected["memory"], 2),
            "required_ram_mib": round(selected["required_ram"], 2),
            "session_reused": selected["is_active"],
            "eligible_models": [item["model"] for item in candidates],
        }


if __name__ == "__main__":
    router = AdaptiveRouter()

    for mode in ["auto", "fast", "accurate", "efficient"]:
        print(f"\nMode: {mode}")
        print(router.select_model(mode))
