"""Weekly soup profiles: a hand-picked weekly z3-mini soup registered as its own d3-mini profile
for the "latest" customer channel. Stable stays on stock d3-mini."""

import unittest

from zils import miner_grading, models, runtime

W49 = "d3-mini-4.5b-2026w49"
W49_REVISION = "018bc1c8c93c4ce56070b927ce13a264f4077c55"
WEIGHTS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


class WeeklyProfileTest(unittest.TestCase):
    def test_w49_is_a_d3_mini_profile_on_the_published_week(self):
        profile = models.spec(W49)
        stock = models.spec(models.D3)
        self.assertEqual(profile["base"], "zils-ai/z3-mini-weekly")
        self.assertEqual(profile["base_revision"], W49_REVISION)
        self.assertEqual(
            profile["parent"], {"id": models.D3, "base_revision": stock["base_revision"]}
        )
        self.assertEqual(models.pool_id(W49), "d3-mini")
        # Same graph, code, prompt, recipe and input cap as stock; only the weights differ.
        for key in (
            "runtime_revision",
            "prompt",
            "max_input_tokens",
            "recipe",
            "calibration",
            "inputs",
        ):
            self.assertEqual(profile[key], stock[key], key)

    def test_w49_takes_adapter_jobs_but_is_not_the_default(self):
        self.assertIn(W49, models.TEXT_ADAPTER_MODELS)
        self.assertIn(W49, models.d3_family())
        self.assertEqual(models.DEFAULT_TRAINING_MODEL, models.D3)

    def test_w49_pins_the_tagged_commit_and_stock_runtime(self):
        pins, stock = models.pins(W49), models.pins(models.D3)
        self.assertEqual(pins["revision"], W49_REVISION)
        # The code and runtime are the vendor's, byte for byte (test below), so the vendor stays stock's.
        for key in ("vendor", "python", "packages", "cuda", "attention", "temperature", "readout_dtype",
                    "backbone_dtype", "fast_path"):  # fmt: skip
            self.assertEqual(pins[key], stock[key], key)

    def test_w49_changes_only_the_weight_shards(self):
        files, stock = models.pins(W49)["files"], models.pins(models.D3)["files"]
        for name in WEIGHTS:
            self.assertNotEqual(files[name], stock[name], name)
        self.assertEqual(
            {n: h for n, h in files.items() if n not in WEIGHTS},
            {n: h for n, h in stock.items() if n in files and n not in WEIGHTS},
        )
        # The published week has no vendor manifest, server or requirements; nothing loads them
        # from a promoted base (code comes from the pool root release, d3.vendor).
        self.assertEqual(
            set(stock) - set(files), {"MODEL_MANIFEST.json", "d3_server.py", "requirements.txt"}
        )

    def test_w49_trains_and_runs_like_stock_d3_mini(self):
        self.assertEqual(runtime.CAPACITY_ENV[W49], runtime.CAPACITY_ENV[models.D3])
        self.assertEqual(models.runtime_python_env(W49), models.runtime_python_env(models.D3))
        self.assertIn("zils/" + models.PINS_FILES[W49], miner_grading.TRAINER_FILES[W49])


if __name__ == "__main__":
    unittest.main()
