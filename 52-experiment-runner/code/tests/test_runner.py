from __future__ import annotations

import json
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any

from code.main import (
    EXPERIMENT_SCRIPT,
    AblationRunner,
    ExperimentRunner,
    ExperimentSpec,
    ProcRssSampler,
    ablate,
)

METRIC_KEYS = ["train_loss", "val_loss", "perplexity", "nonzero_weights"]
PARSER_KEYS = ["train_loss", "val_loss"]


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


def write_fixture(directory: str, source: str, name: str = "fixture.py") -> str:
    path = Path(directory) / name
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return str(path)


class _UnavailableRss:
    def available(self) -> bool:
        return False

    def read_mb(self, pid: int) -> float | None:
        raise AssertionError(f"read_mb must not be called (pid={pid})")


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

    def test_seed_is_injected_without_mutating_base(self) -> None:
        base = make_spec(config={"__seed": 999, "steps": 10, "log_every": 5}, seed=7)
        result = ExperimentRunner(poll_interval_s=0.01).run(base)

        self.assertEqual(result.terminal, "ok")
        self.assertEqual(result.metrics["seed"], 7)
        self.assertEqual(base.config["__seed"], 999)


class RunnerLimitTests(unittest.TestCase):
    def test_timeout_kills_process_and_surfaces_terminal(self) -> None:
        base = make_spec(
            config={"steps": 120, "log_every": 30, "sleep_s": 5.0},
            wall_timeout_s=0.3,
        )
        result = ExperimentRunner(poll_interval_s=0.01).run(base)

        self.assertEqual(result.terminal, "timeout")
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(result.metrics, {})
        self.assertGreaterEqual(result.wall_time_s, 0.2)
        self.assertLess(result.wall_time_s, 2.0)

    @unittest.skipUnless(ProcRssSampler().available(), "procfs RSS is unavailable")
    def test_oom_kills_process_and_records_peak(self) -> None:
        base = make_spec(
            config={
                "steps": 120,
                "log_every": 30,
                "allocate_mb": 200.0,
                "hold_s": 5.0,
            },
            wall_timeout_s=5.0,
            memory_cap_mb=64,
        )
        result = ExperimentRunner(poll_interval_s=0.01).run(base)

        self.assertEqual(result.terminal, "oom")
        self.assertNotEqual(result.exit_code, 0)
        self.assertIsNotNone(result.peak_rss_mb)
        self.assertGreater(result.peak_rss_mb or 0.0, 64.0)
        self.assertEqual(result.metrics, {})

    def test_unsupported_rss_probe_warns_once_and_disables_cap(self) -> None:
        base = make_spec(config={"steps": 10, "log_every": 5})
        runner = ExperimentRunner(poll_interval_s=0.01, rss_sampler=_UnavailableRss())

        with self.assertLogs("code.main", level="WARNING") as captured:
            result = runner.run(base)

        self.assertEqual(result.terminal, "ok")
        self.assertIsNone(result.peak_rss_mb)
        self.assertIn("train_loss", result.metrics)
        self.assertEqual(len(captured.records), 1)
        self.assertIn("RSS polling unavailable", captured.records[0].getMessage())


class RunnerFailureTests(unittest.TestCase):
    def test_crash_preserves_metrics_but_labels_crash(self) -> None:
        base = make_spec(
            config={"steps": 10, "log_every": 5, "exit_after_metrics": 3}
        )
        result = ExperimentRunner(poll_interval_s=0.01).run(base)

        self.assertEqual(result.terminal, "crash")
        self.assertEqual(result.exit_code, 3)
        self.assertIn("train_loss", result.metrics)

    def test_missing_script_is_crash_not_exception(self) -> None:
        missing = str(Path(tempfile.gettempdir()) / "missing_experiment_runner_script.py")
        base = make_spec(script_path=missing, config={})
        result = ExperimentRunner(poll_interval_s=0.01).run(base)

        self.assertEqual(result.terminal, "crash")
        self.assertNotEqual(result.exit_code, 0)
        self.assertTrue(
            "No such file" in result.stderr_tail
            or "can't open file" in result.stderr_tail
        )


class ParserTests(unittest.TestCase):
    def test_exit_zero_without_metrics_is_ok_with_empty_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = write_fixture(tmp, 'print("noise")\n')
            result = ExperimentRunner(poll_interval_s=0.01).run(
                make_spec(script_path=script, config={})
            )

        self.assertEqual(result.terminal, "ok")
        self.assertEqual(result.metrics, {})
        self.assertEqual(result.intermediate_metrics, [])

    def test_parser_takes_last_valid_json_and_keeps_earlier_objects(self) -> None:
        source = """
            import json

            print("not json")
            print(json.dumps({"step": 1}))
            print(json.dumps({"train_loss": 2.0, "val_loss": 3.0}))
            print(json.dumps({"train_loss": 1.0, "val_loss": 1.5}))
            print(json.dumps({"step": 9}))
            print("trailing noise")
        """
        with tempfile.TemporaryDirectory() as tmp:
            script = write_fixture(tmp, source)
            result = ExperimentRunner(poll_interval_s=0.01).run(
                make_spec(script_path=script, config={}, metric_keys=PARSER_KEYS)
            )

        self.assertEqual(result.metrics, {"train_loss": 1.0, "val_loss": 1.5})
        self.assertEqual(
            result.intermediate_metrics,
            [
                {"step": 1},
                {"train_loss": 2.0, "val_loss": 3.0},
            ],
        )

    def test_output_tail_is_bounded_but_metrics_still_parse(self) -> None:
        base = make_spec(
            config={"steps": 10, "log_every": 5, "flood_lines": 5000}
        )
        result = ExperimentRunner(
            poll_interval_s=0.01, max_capture_chars=256
        ).run(base)

        self.assertEqual(result.terminal, "ok")
        self.assertLessEqual(len(result.stdout_tail), 256)
        self.assertIn("nonzero_weights", result.stdout_tail)
        self.assertIn("train_loss", result.metrics)

    def test_stderr_is_captured(self) -> None:
        base = make_spec(
            config={"steps": 10, "log_every": 5, "stderr_text": "boom"}
        )
        result = ExperimentRunner(poll_interval_s=0.01).run(base)

        self.assertEqual(result.terminal, "ok")
        self.assertIn("boom", result.stderr_tail)

    def test_intermediate_metrics_are_bounded(self) -> None:
        source = """
            import json

            for step in range(3):
                print(json.dumps({"step": step}))
            print(json.dumps({"train_loss": 1.0, "val_loss": 2.0}))
        """
        with tempfile.TemporaryDirectory() as tmp:
            script = write_fixture(tmp, source)
            result = ExperimentRunner(
                poll_interval_s=0.01, max_intermediate_metrics=2
            ).run(
                make_spec(script_path=script, config={}, metric_keys=PARSER_KEYS)
            )

        self.assertEqual(result.metrics, {"train_loss": 1.0, "val_loss": 2.0})
        self.assertEqual(
            result.intermediate_metrics,
            [{"step": 1}, {"step": 2}],
        )


class AblationTests(unittest.TestCase):
    def test_ablate_derives_ids_overrides_knob_and_deep_copies(self) -> None:
        base = make_spec(config={"nested": {"value": 1}, "sparsity": 0.0})
        specs = ablate(base, "sparsity", [0.0, 0.2])

        self.assertEqual(
            [spec.spec_id for spec in specs],
            ["exp_test_sparsity_0.0", "exp_test_sparsity_0.2"],
        )
        self.assertEqual([spec.config["sparsity"] for spec in specs], [0.0, 0.2])
        specs[0].config["nested"]["value"] = 2
        self.assertEqual(base.config["nested"]["value"], 1)
        with self.assertRaises(ValueError):
            ablate(base, " ", [1])

    def test_ablation_runner_returns_table_keyed_by_value(self) -> None:
        base = make_spec(config={"steps": 5, "log_every": 5, "sparsity": 0.0})
        runner = AblationRunner(ExperimentRunner(poll_interval_s=0.01))
        table = runner.run(base, "sparsity", [0.0, 0.2])

        self.assertEqual(table.knob, "sparsity")
        self.assertEqual(list(table.results.keys()), [0.0, 0.2])
        self.assertEqual(
            [result.spec_id for result in table.results.values()],
            ["exp_test_sparsity_0.0", "exp_test_sparsity_0.2"],
        )
        self.assertTrue(all(result.terminal == "ok" for result in table.results.values()))
        self.assertNotIn("__seed", base.config)

    def test_ablation_rejects_duplicate_and_unhashable_values_before_running(self) -> None:
        base = make_spec(
            script_path=str(Path(tempfile.gettempdir()) / "missing_ablation_script.py"),
            config={},
        )
        runner = AblationRunner(ExperimentRunner(poll_interval_s=0.01))

        with self.assertRaises(ValueError):
            runner.run(base, "sparsity", [1, 1])
        with self.assertRaises(TypeError):
            runner.run(base, "sparsity", [[1], [2]])


class DeterminismTests(unittest.TestCase):
    def test_determinism_same_seed_and_divergence_different_seed(self) -> None:
        runner = ExperimentRunner(poll_interval_s=0.01)
        config = {"steps": 60, "log_every": 20, "sparsity": 0.05}

        first = runner.run(make_spec(config=config, seed=7))
        second = runner.run(make_spec(config=config, seed=7))
        different = runner.run(make_spec(config=config, seed=8))

        self.assertEqual(first.metrics, second.metrics)
        self.assertEqual(first.intermediate_metrics, second.intermediate_metrics)
        self.assertEqual(different.metrics["seed"], 8)
        self.assertNotEqual(
            (different.metrics["train_loss"], different.metrics["val_loss"]),
            (first.metrics["train_loss"], first.metrics["val_loss"]),
        )
