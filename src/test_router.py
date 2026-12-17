import unittest

from src.router import AdaptiveRouter


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.router = AdaptiveRouter()

    def test_cold_auto(self):
        result = self.router.select_model(available_ram=800)
        self.assertEqual(result["model"], "int8")

    def test_reuse_fp32(self):
        result = self.router.select_model(
            mode="auto",
            available_ram=800,
            active_model="fp32",
        )
        self.assertEqual(result["model"], "fp32")

    def test_accuracy_constraint(self):
        result = self.router.select_model(
            mode="auto",
            min_accuracy=0.91,
            available_ram=800,
            active_model="int8",
        )
        self.assertEqual(result["model"], "fp32")

    def test_low_memory(self):
        result = self.router.select_model(available_ram=200)
        self.assertEqual(result["model"], "int8")

    def test_warm_low_memory(self):
        result = self.router.select_model(
            available_ram=100,
            active_model="int8",
        )
        self.assertEqual(result["model"], "int8")

    def test_insufficient_memory(self):
        with self.assertRaises(RuntimeError):
            self.router.select_model(available_ram=50)

    def test_impossible_accuracy(self):
        with self.assertRaises(RuntimeError):
            self.router.select_model(
                min_accuracy=0.95,
                available_ram=800,
            )

    def test_fast_overrides_reuse(self):
        result = self.router.select_model(
            mode="fast",
            available_ram=800,
            active_model="fp32",
        )
        self.assertEqual(result["model"], "int8")

    def test_runtime_feedback(self):
        self.router.record_execution("int8", 10, 500, True)

        self.router.record_execution("int8", 20, 0, False)

        stats = self.router.runtime_stats["int8"]

        self.assertEqual(stats["requests"], 2)
        self.assertEqual(stats["loads"], 1)
        self.assertAlmostEqual(stats["inference_ema_ms"], 12)
        self.assertEqual(stats["load_ema_ms"], 500)


if __name__ == "__main__":
    unittest.main()
