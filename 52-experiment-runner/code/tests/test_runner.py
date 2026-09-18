from __future__ import annotations

import unittest
from typing import Any

from code.main import EXPERIMENT_SCRIPT, ExperimentRunner, ExperimentSpec, ProcRssSampler

METRIC_KEYS = ["train_loss", "val_loss", "perplexity", "nonzero_weights"]


def make_spec(
    config: dict[str, Any] | None = None,
    *,
    spec_id: str = "exp_test",
    hypothesis_id: int = 1,
    script_path: str | None = None,
    seed: int = 7,
    wall_timeout_s: float = 5.0,
    memory_cap_mb: int = 1024,
    metric_keys: list[str] | None = None,
) -> ExperimentSpec:
    return ExperimentSpec(
        spec_id=spec_id,
        hypothesis_id=hypothesis_id,
        script_path=str(EXPERIMENT_SCRIPT) if script_path is None else script_path,
        config={
            "steps": 120,
            "learning_rate": 0.08,
            "sparsity": 0.0,
            "log_every": 30,
        }
        if config is None
        else config,
        seed=seed,
        wall_timeout_s=wall_timeout_s,
        memory_cap_mb=memory_cap_mb,
        metric_keys=list(METRIC_KEYS) if metric_keys is None else metric_keys,
    )


class SpecTests(unittest.TestCase):
    def test_spec_validation_rejects_bad_limits_and_metric_keys(self) -> None:
        for timeout in (0.0, float("nan")):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    make_spec(wall_timeout_s=timeout)
        with self.assertRaises(ValueError):
            make_spec(memory_cap_mb=0)

        for keys in ([], ["train_loss", "train_loss"], ["train_loss", "  "]):
            with self.subTest(keys=keys):
                with self.assertRaises(ValueError):
                    make_spec(metric_keys=keys)

    def test_spec_copies_config_and_metric_keys(self) -> None:
        config: dict[str, Any] = {"nested": {"value": 1}}
        keys = ["train_loss"]
        spec = make_spec(config=config, metric_keys=keys)

        config["nested"]["value"] = 2
        keys.append("val_loss")

        self.assertEqual(spec.config, {"nested": {"value": 1}})
        self.assertEqual(spec.metric_keys, ["train_loss"])


class RunnerSuccessTests(unittest.TestCase):
    def test_success_captures_metrics_intermediates_and_tails(self) -> None:
        base = make_spec()
        result = ExperimentRunner(poll_interval_s=0.01).run(base)

        self.assertEqual(result.terminal, "ok")
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.spec_id, "exp_test")
        self.assertEqual(result.hypothesis_id, 1)
        self.assertGreater(result.wall_time_s, 0.0)
        for key in METRIC_KEYS:
            self.assertIn(key, result.metrics)
        self.assertEqual(result.metrics["seed"], 7)
        self.assertEqual(len(result.intermediate_metrics), 4)
        self.assertEqual(
            [item["step"] for item in result.intermediate_metrics],
            [30, 60, 90, 120],
        )
        self.assertIn("nonzero_weights", result.stdout_tail)
        self.assertEqual(result.stderr_tail, "")
        if ProcRssSampler().available():
            self.assertIsNotNone(result.peak_rss_mb)
            self.assertGreater(result.peak_rss_mb or 0.0, 0.0)
        self.assertNotIn("__seed", base.config)
