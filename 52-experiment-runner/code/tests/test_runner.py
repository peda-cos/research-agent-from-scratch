from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

from code.main import (
    EXPERIMENT_SCRIPT,
    AblationRunner,
    ExperimentResult,
    ExperimentRunner,
    ExperimentSpec,
    ProcRssSampler,
    ablate,
    main,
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


class _RaisingRss:
    def available(self) -> bool:
        return True

    def read_mb(self, pid: int) -> float | None:
        raise RuntimeError(f"RSS failure for pid={pid}")


def _wait_pid_gone(pid: int, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not Path(f"/proc/{pid}").exists():
            return True
        time.sleep(0.02)
    return not Path(f"/proc/{pid}").exists()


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

    def test_spec_rejects_nonfinite_memory_and_bad_config(self) -> None:
        for value in (float("nan"), float("inf"), 1.5, True):
            with self.subTest(memory_cap_mb=value):
                with self.assertRaises(ValueError):
                    make_spec(memory_cap_mb=cast(Any, value))
        with self.assertRaises(ValueError):
            make_spec(seed=cast(Any, True))
        with self.assertRaises(ValueError):
            make_spec(config=cast(Any, {1: "bad"}))
        with self.assertRaises(ValueError):
            make_spec(config={"value": float("nan")})
        with self.assertRaises(ValueError):
            make_spec(config={"value": object()})
        with self.assertRaises(ValueError):
            make_spec(metric_keys=cast(Any, [1]))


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


class RunnerHardeningTests(unittest.TestCase):
    def test_bad_numeric_json_lines_do_not_kill_stdout_parser(self) -> None:
        source = """
            import json

            print('{"step": ' + "9" * 5000 + '}')
            print('{"train_loss": NaN, "val_loss": 1.0}')
            print('{"train_loss": Infinity, "val_loss": 1.0}')
            print('{"train_loss": 1e999, "val_loss": 1.0}')
            print(json.dumps({"train_loss": 1.0, "val_loss": 2.0}))
        """
        with tempfile.TemporaryDirectory() as tmp:
            script = write_fixture(tmp, source)
            result = ExperimentRunner(poll_interval_s=0.01).run(
                make_spec(script_path=script, config={}, metric_keys=PARSER_KEYS)
            )
        self.assertEqual(result.terminal, "ok")
        self.assertEqual(result.metrics, {"train_loss": 1.0, "val_loss": 2.0})
        self.assertEqual(result.intermediate_metrics, [])

    def test_nonfinite_only_metrics_are_ignored(self) -> None:
        source = """
            print('{"train_loss": NaN, "val_loss": 1.0}')
            print('{"train_loss": Infinity, "val_loss": 1.0}')
            print('{"train_loss": 1e999, "val_loss": 1.0}')
        """
        with tempfile.TemporaryDirectory() as tmp:
            script = write_fixture(tmp, source)
            result = ExperimentRunner(poll_interval_s=0.01).run(
                make_spec(script_path=script, config={}, metric_keys=PARSER_KEYS)
            )
        self.assertEqual(result.terminal, "ok")
        self.assertEqual(result.metrics, {})

    def test_overlong_line_cannot_fabricate_metrics(self) -> None:
        source = """
            print("x" * 1_048_576 + '{"train_loss": 1.0, "val_loss": 2.0}')
        """
        with tempfile.TemporaryDirectory() as tmp:
            script = write_fixture(tmp, source)
            result = ExperimentRunner(poll_interval_s=0.01).run(
                make_spec(script_path=script, config={}, metric_keys=PARSER_KEYS)
            )
        self.assertEqual(result.terminal, "ok")
        self.assertEqual(result.metrics, {})

    def test_descendant_holding_stdout_does_not_hang_runner(self) -> None:
        source = """
            import json, os, subprocess, sys
            cfg = json.loads(open(sys.argv[1], encoding="utf-8").read())
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            open(cfg["pidfile"], "w", encoding="utf-8").write(str(child.pid))
            print(json.dumps({"train_loss": 1.0, "val_loss": 2.0}), flush=True)
        """
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / "descendant.pid"
            script = write_fixture(tmp, source)
            result = ExperimentRunner(poll_interval_s=0.01).run(
                make_spec(
                    script_path=script,
                    config={"pidfile": str(pidfile)},
                    metric_keys=PARSER_KEYS,
                )
            )
            pid = int(pidfile.read_text(encoding="utf-8"))
        self.assertEqual(result.terminal, "ok")
        self.assertLess(result.wall_time_s, 3.0)
        self.assertEqual(result.metrics, {"train_loss": 1.0, "val_loss": 2.0})
        self.assertTrue(_wait_pid_gone(pid))

    def test_rss_sampler_exception_disables_cap_but_not_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = write_fixture(
                tmp,
                'import json\nprint(json.dumps({"train_loss": 1.0, "val_loss": 2.0}))\n',
            )
            runner = ExperimentRunner(
                poll_interval_s=0.01,
                rss_sampler=_RaisingRss(),
            )
            with self.assertLogs("code.main", level="WARNING") as captured:
                result = runner.run(
                    make_spec(
                        script_path=script,
                        config={},
                        metric_keys=PARSER_KEYS,
                    )
                )
            self.assertEqual(result.terminal, "ok")
            self.assertIsNone(result.peak_rss_mb)
            self.assertTrue(
                any("RSS polling failed" in record.getMessage() for record in captured.records)
            )
            timeout = runner.run(
                make_spec(
                    script_path=str(EXPERIMENT_SCRIPT),
                    config={"steps": 120, "log_every": 30, "sleep_s": 5.0},
                    wall_timeout_s=0.3,
                )
            )
        self.assertEqual(timeout.terminal, "timeout")
        self.assertLess(timeout.wall_time_s, 2.0)

    def test_interrupt_kills_child_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / "child.pid"
            script = write_fixture(
                tmp,
                """
                import json, os, sys, time
                cfg = json.loads(open(sys.argv[1], encoding="utf-8").read())
                open(cfg["pidfile"], "w", encoding="utf-8").write(str(os.getpid()))
                time.sleep(60)
                """,
            )

            class _InterruptRss:
                def available(self) -> bool:
                    return True

                def read_mb(self, pid: int) -> float | None:
                    deadline = time.monotonic() + 2.0
                    while not pidfile.exists() and time.monotonic() < deadline:
                        pass
                    raise KeyboardInterrupt

            runner = ExperimentRunner(
                poll_interval_s=0.01,
                rss_sampler=_InterruptRss(),
            )
            with self.assertRaises(KeyboardInterrupt):
                runner.run(
                    make_spec(script_path=script, config={"pidfile": str(pidfile)})
                )
            pid = int(pidfile.read_text(encoding="utf-8"))
        self.assertTrue(_wait_pid_gone(pid))

    def test_intermediate_char_budget_evicts_oldest(self) -> None:
        source = """
            import json

            for step in range(5):
                print(json.dumps({"step": step, "pad": "x" * 80}))
            print(json.dumps({"train_loss": 1.0, "val_loss": 2.0}))
        """
        with tempfile.TemporaryDirectory() as tmp:
            script = write_fixture(tmp, source)
            result = ExperimentRunner(
                poll_interval_s=0.01,
                max_intermediate_metrics=10,
                max_intermediate_chars=250,
            ).run(
                make_spec(script_path=script, config={}, metric_keys=PARSER_KEYS)
            )
        self.assertEqual(
            [item["step"] for item in result.intermediate_metrics],
            [3, 4],
        )


class ScriptConfigTests(unittest.TestCase):
    def _run_config_bytes(self, payload: bytes) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_bytes(payload)
            return subprocess.run(
                [sys.executable, str(EXPERIMENT_SCRIPT), str(path)],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_malformed_configs_return_clean_errors(self) -> None:
        cases = {
            "utf8": b"\xff",
            "huge_int": ('{"steps": ' + "9" * 5000 + "}").encode(),
            "deep": ("[" * 2000 + "]" * 2000).encode(),
            "overflow_float": ('{"learning_rate": 1' + "0" * 400 + "}").encode(),
        }
        for name, payload in cases.items():
            with self.subTest(name=name):
                result = self._run_config_bytes(payload)
                self.assertEqual(result.returncode, 2)
                self.assertIn("config error:", result.stderr)

    def test_perplexity_is_capped_at_50_and_runtime_overflow_is_clean(self) -> None:
        capped = self._run_config_bytes(
            json.dumps({"steps": 1, "log_every": 1, "learning_rate": 1e-6}).encode()
        )
        self.assertEqual(capped.returncode, 0)
        final = json.loads(capped.stdout.strip().splitlines()[-1])
        self.assertGreater(final["val_loss"], 3.912023005428146)
        self.assertEqual(final["perplexity"], 50.0)

        overflow = self._run_config_bytes(
            json.dumps({"steps": 1, "log_every": 1, "learning_rate": 1e308}).encode()
        )
        self.assertEqual(overflow.returncode, 1)
        self.assertIn("experiment error:", overflow.stderr)

    def test_timeout_during_simulation_streams_intermediates(self) -> None:
        result = ExperimentRunner(poll_interval_s=0.01).run(
            make_spec(
                config={"steps": 10_000_000, "log_every": 100, "learning_rate": 0.08},
                wall_timeout_s=1.0,
            )
        )
        self.assertEqual(result.terminal, "timeout")
        self.assertGreater(len(result.intermediate_metrics), 0)


class AblationTests(unittest.TestCase):
    def test_ablate_derives_ids_overrides_knob_and_deep_copies(self) -> None:
        base = make_spec(config={"nested": {"value": 1}, "sparsity": 0.0})
        specs = ablate(base, "sparsity", [0.0, 0.2])

        self.assertEqual(
            [spec.spec_id for spec in specs],
            ["exp_test_sparsity_0.0", "exp_test_sparsity_0.2"],
        )
        self.assertEqual([spec.config["sparsity"] for spec in specs], [0.0, 0.2])
        nested = cast(dict[str, object], specs[0].config["nested"])
        nested["value"] = 2
        base_nested = cast(dict[str, object], base.config["nested"])
        self.assertEqual(base_nested["value"], 1)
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

    def test_ablation_rejects_reserved_seed_collisions_and_nonfinite(self) -> None:
        base = make_spec(
            script_path=str(Path(tempfile.gettempdir()) / "missing_ablation_script.py"),
            config={},
        )
        runner = AblationRunner(ExperimentRunner(poll_interval_s=0.01))
        with self.assertRaises(ValueError):
            runner.run(base, "__seed", [1])
        with self.assertRaises(ValueError):
            runner.run(base, "sparsity", [1, "1"])
        with self.assertRaises(ValueError):
            runner.run(base, "sparsity", [float("nan")])

    def test_ablation_accepts_generator_values(self) -> None:
        base = make_spec(config={"steps": 5, "log_every": 5, "sparsity": 0.0})
        runner = AblationRunner(ExperimentRunner(poll_interval_s=0.01))
        values = cast(Any, (value for value in (0.0, 0.2)))
        table = runner.run(base, "sparsity", values)
        self.assertEqual(list(table.results.keys()), [0.0, 0.2])
        self.assertTrue(all(result.terminal == "ok" for result in table.results.values()))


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


class DemoExitCodeTests(unittest.TestCase):
    @staticmethod
    def _result(
        spec: ExperimentSpec,
        *,
        terminal: str,
        metrics: dict[str, Any],
    ) -> ExperimentResult:
        return ExperimentResult(
            spec_id=spec.spec_id,
            hypothesis_id=spec.hypothesis_id,
            exit_code=0 if terminal == "ok" else 1,
            terminal=cast(Any, terminal),
            wall_time_s=0.01,
            peak_rss_mb=None,
            metrics=metrics,
            intermediate_metrics=[],
            stdout_tail="",
            stderr_tail="",
        )

    def _run_main_with(self, fake_run: Any) -> int:
        with mock.patch.object(ExperimentRunner, "run", fake_run):
            with contextlib.redirect_stdout(io.StringIO()):
                return main(["--seed", "7"])

    def test_missing_base_metrics_returns_one(self) -> None:
        def fake_run(self: ExperimentRunner, spec: ExperimentSpec) -> ExperimentResult:
            if spec.spec_id == "exp_002":
                return self_test._result(spec, terminal="timeout", metrics={})
            if spec.spec_id == "exp_001":
                return self_test._result(
                    spec, terminal="ok", metrics={"train_loss": 1.0}
                )
            metrics = {key: 1.0 for key in spec.metric_keys}
            return self_test._result(spec, terminal="ok", metrics=metrics)

        self_test = self
        self.assertEqual(self._run_main_with(fake_run), 1)

    def test_failed_or_incomplete_ablation_returns_one(self) -> None:
        def fake_run(self: ExperimentRunner, spec: ExperimentSpec) -> ExperimentResult:
            if spec.spec_id == "exp_002":
                return self_test._result(spec, terminal="timeout", metrics={})
            metrics = {key: 1.0 for key in spec.metric_keys}
            if spec.spec_id != "exp_001" and str(spec.config.get("sparsity")) == "0.5":
                metrics.pop("val_loss")
            return self_test._result(spec, terminal="ok", metrics=metrics)

        self_test = self
        self.assertEqual(self._run_main_with(fake_run), 1)
