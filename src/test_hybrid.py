import unittest
from unittest.mock import Mock

from src.engine import InferenceEngine
from src.router import RoutingError


class HybridTests(unittest.TestCase):
    def setUp(self):
        # Avoid loading actual models or tokenizers.
        self.engine = InferenceEngine.__new__(InferenceEngine)

        self.engine.cloud = Mock()
        self.engine.cloud.available = True

        self.engine.cloud_stats = {
            "requests": 0,
            "successes": 0,
            "failures": 0,
            "total_latency_ms": 0.0,
        }

        self.engine._predict_local = Mock()

    def test_local_first(self):
        self.engine._predict_local.return_value = {"execution_target": "local"}

        result = self.engine.predict(
            "Good product",
            allow_cloud=True,
            allow_unverified_cloud=True,
        )

        self.assertEqual(result["execution_target"], "local")

        self.engine.cloud.predict.assert_not_called()

    def test_cloud_permission_denied(self):
        self.engine._predict_local.side_effect = RoutingError("No eligible local model")

        with self.assertRaises(RoutingError):
            self.engine.predict(
                "Good product",
                allow_cloud=False,
            )

        self.engine.cloud.predict.assert_not_called()

    def test_unverified_accuracy_denied(self):
        self.engine._predict_local.side_effect = RoutingError("No eligible local model")

        with self.assertRaises(RoutingError):
            self.engine.predict(
                "Good product",
                allow_cloud=True,
                allow_unverified_cloud=False,
            )

        self.engine.cloud.predict.assert_not_called()

    def test_authorized_cloud_fallback(self):
        self.engine._predict_local.side_effect = RoutingError("No eligible local model")

        self.engine.cloud.predict.return_value = {
            "prediction": "POSITIVE",
            "model_used": "test-model",
            "execution_target": "cloud",
            "inference_ms": 500.0,
        }

        result = self.engine.predict(
            "Good product",
            allow_cloud=True,
            allow_unverified_cloud=True,
        )

        self.assertEqual(result["execution_target"], "cloud")

        self.assertEqual(self.engine.cloud_stats["successes"], 1)

        self.engine.cloud.predict.assert_called_once()

    def test_unconfigured_cloud(self):
        self.engine.cloud.available = False

        self.engine._predict_local.side_effect = RoutingError("No eligible local model")

        with self.assertRaises(RoutingError):
            self.engine.predict(
                "Good product",
                allow_cloud=True,
                allow_unverified_cloud=True,
            )

        self.engine.cloud.predict.assert_not_called()

    def test_unexpected_local_error(self):
        self.engine._predict_local.side_effect = RuntimeError(
            "Unexpected internal failure"
        )

        with self.assertRaises(RuntimeError):
            self.engine.predict(
                "Good product",
                allow_cloud=True,
                allow_unverified_cloud=True,
            )

        self.engine.cloud.predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
