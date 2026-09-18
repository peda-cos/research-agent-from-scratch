"""Deterministic, resource-bounded experiment execution.

The module treats experiment scripts as untrusted subprocesses: their config is
serialised to a temporary JSON file, their stdout/stderr are drained, and the
parent kills the process group on a wall-clock timeout or a polled soft memory
cap. Results carry one terminal state and the final JSON metrics blob.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol, TextIO, cast

logger = logging.getLogger(__name__)

Terminal = Literal["ok", "timeout", "oom", "crash"]

_DEFAULT_POLL_INTERVAL_S = 0.02
_DEFAULT_MAX_CAPTURE_CHARS = 65_536
_DEFAULT_MAX_INTERMEDIATE_METRICS = 10_000
_MAX_LINE_CHARS = 1_048_576
_READ_CHUNK_CHARS = 8_192
_JOIN_TIMEOUT_S = 2.0
_ESCAPED_JOIN_TIMEOUT_S = 1.0

EXPERIMENT_SCRIPT = Path(__file__).resolve().parent / "experiments" / "sparsity_experiment.py"


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    """A portable description of one experiment process."""

    spec_id: str
    hypothesis_id: int
    script_path: str
    config: dict[str, Any]
    seed: int
    wall_timeout_s: float
    memory_cap_mb: int
    metric_keys: list[str]

    def __post_init__(self) -> None:
        if not self.spec_id.strip():
            raise ValueError("spec_id must be non-empty")
        if not self.script_path.strip():
            raise ValueError("script_path must be non-empty")
        if not math.isfinite(self.wall_timeout_s) or self.wall_timeout_s <= 0:
            raise ValueError("wall_timeout_s must be a positive finite number")
        if self.memory_cap_mb <= 0:
            raise ValueError("memory_cap_mb must be positive")
        if not self.metric_keys:
            raise ValueError("metric_keys must be non-empty")
        if any(not key.strip() for key in self.metric_keys):
            raise ValueError("metric_keys must not contain blank keys")
        if len(set(self.metric_keys)) != len(self.metric_keys):
            raise ValueError("metric_keys must be unique")

        object.__setattr__(self, "config", copy.deepcopy(self.config))
        object.__setattr__(self, "metric_keys", list(self.metric_keys))


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """Everything the evaluator needs to decide what happened in one run."""

    spec_id: str
    hypothesis_id: int
    exit_code: int
    terminal: Terminal
    wall_time_s: float
    peak_rss_mb: float | None
    metrics: dict[str, Any]
    intermediate_metrics: list[dict[str, Any]]
    stdout_tail: str
    stderr_tail: str


class RssSampler(Protocol):
    """Minimal process-memory source used by the monitor thread."""

    def available(self) -> bool:
        ...

    def read_mb(self, pid: int) -> float | None:
        ...


class ProcRssSampler:
    """Read VmRSS from Linux procfs, returning None when unavailable."""

    def available(self) -> bool:
        return self.read_mb(os.getpid()) is not None

    def read_mb(self, pid: int) -> float | None:
        try:
            status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return None
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                fields = line.split()
                if len(fields) < 2:
                    return None
                try:
                    return float(fields[1]) / 1024.0
                except ValueError:
                    return None
        return None


class _StreamCapture:
    """Bounded tail plus a streaming line splitter."""

    def __init__(
        self,
        max_chars: int,
        on_line: Callable[[str], None] | None = None,
    ) -> None:
        self._max_chars = max_chars
        self._on_line = on_line
        self._tail = ""
        self._pending = ""

    @property
    def text(self) -> str:
        return self._tail

    def feed(self, chunk: str) -> None:
        if not chunk:
            return
        self._tail = (self._tail + chunk)[-self._max_chars:] if self._max_chars else ""
        self._pending += chunk
        start = 0
        while True:
            newline = self._pending.find("\n", start)
            if newline < 0:
                break
            if self._on_line is not None:
                self._on_line(self._pending[start:newline])
            start = newline + 1
        if start:
            self._pending = self._pending[start:]
        if len(self._pending) > _MAX_LINE_CHARS:
            self._pending = self._pending[-_MAX_LINE_CHARS:]

    def close(self) -> None:
        if not self._pending:
            return
        line = self._pending
        self._pending = ""
        if self._on_line is not None:
            self._on_line(line)


class _MetricsParser:
    """Find the final metrics object while retaining bounded earlier objects."""

    def __init__(self, required_keys: Sequence[str], max_intermediate: int) -> None:
        self._required = frozenset(required_keys)
        self._intermediate: deque[dict[str, Any]] = deque(maxlen=max_intermediate)
        self._after_final: deque[dict[str, Any]] = deque(maxlen=max_intermediate)
        self._metrics: dict[str, Any] | None = None

    def feed(self, line: str) -> None:
        stripped = line.strip()
        if not stripped:
            return
        try:
            value = json.loads(stripped)
        except (json.JSONDecodeError, RecursionError):
            return
        if not isinstance(value, dict):
            return
        obj = cast(dict[str, Any], value)
        if all(key in obj for key in self._required):
            if self._metrics is not None:
                self._intermediate.append(self._metrics)
            self._intermediate.extend(self._after_final)
            self._after_final.clear()
            self._metrics = obj
        elif self._metrics is not None:
            self._after_final.append(obj)
        else:
            self._intermediate.append(obj)

    def result(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if self._metrics is None:
            return {}, list(self._intermediate)
        return self._metrics, list(self._intermediate)


@dataclass(slots=True)
class _MonitorState:
    terminal: Terminal | None = None
    peak_rss_mb: float | None = None


class ExperimentRunner:
    """Execute one experiment spec in a supervised child process."""

    def __init__(
        self,
        *,
        poll_interval_s: float = _DEFAULT_POLL_INTERVAL_S,
        max_capture_chars: int = _DEFAULT_MAX_CAPTURE_CHARS,
        max_intermediate_metrics: int = _DEFAULT_MAX_INTERMEDIATE_METRICS,
        rss_sampler: RssSampler | None = None,
    ) -> None:
        if not math.isfinite(poll_interval_s) or poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be a positive finite number")
        if max_capture_chars <= 0:
            raise ValueError("max_capture_chars must be positive")
        if max_intermediate_metrics <= 0:
            raise ValueError("max_intermediate_metrics must be positive")

        self._poll_interval_s = poll_interval_s
        self._max_capture_chars = max_capture_chars
        self._max_intermediate_metrics = max_intermediate_metrics
        self._rss_sampler: RssSampler = rss_sampler or ProcRssSampler()

    def run(self, spec: ExperimentSpec) -> ExperimentResult:
        config = copy.deepcopy(spec.config)
        config["__seed"] = spec.seed

        with tempfile.TemporaryDirectory(prefix="experiment_runner_") as tmp:
            config_path = Path(tmp) / "config.json"
            config_path.write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
            return self._run_process(spec, config_path)

    def _run_process(self, spec: ExperimentSpec, config_path: Path) -> ExperimentResult:
        parser = _MetricsParser(spec.metric_keys, self._max_intermediate_metrics)
        stdout_capture = _StreamCapture(self._max_capture_chars, parser.feed)
        stderr_capture = _StreamCapture(self._max_capture_chars)
        state = _MonitorState()
        stop = threading.Event()

        start_time = time.monotonic()
        proc: subprocess.Popen[str] = subprocess.Popen(
            [sys.executable, spec.script_path, str(config_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=(os.name == "posix"),
        )
        assert proc.stdout is not None
        assert proc.stderr is not None
        stdout_stream = cast(TextIO, proc.stdout)
        stderr_stream = cast(TextIO, proc.stderr)

        stdout_thread = threading.Thread(
            target=self._drain_stream,
            args=(stdout_stream, stdout_capture),
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=self._drain_stream,
            args=(stderr_stream, stderr_capture),
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()

        monitor_thread = threading.Thread(
            target=self._monitor,
            args=(proc, spec, state, stop, start_time),
            daemon=True,
        )
        monitor_thread.start()

        exit_code = proc.wait()
        wall_time_s = max(0.0, time.monotonic() - start_time)
        stop.set()

        stdout_thread.join(timeout=_JOIN_TIMEOUT_S)
        stderr_thread.join(timeout=_JOIN_TIMEOUT_S)
        if stdout_thread.is_alive():
            self._close_pipe(stdout_stream)
            stdout_thread.join(timeout=_ESCAPED_JOIN_TIMEOUT_S)
        if stderr_thread.is_alive():
            self._close_pipe(stderr_stream)
            stderr_thread.join(timeout=_ESCAPED_JOIN_TIMEOUT_S)
        monitor_thread.join(timeout=_JOIN_TIMEOUT_S)

        terminal: Terminal
        if state.terminal is not None:
            terminal = state.terminal
        elif exit_code != 0:
            terminal = "crash"
        else:
            terminal = "ok"

        metrics, intermediate_metrics = parser.result()
        return ExperimentResult(
            spec_id=spec.spec_id,
            hypothesis_id=spec.hypothesis_id,
            exit_code=exit_code,
            terminal=terminal,
            wall_time_s=wall_time_s,
            peak_rss_mb=state.peak_rss_mb,
            metrics=metrics,
            intermediate_metrics=intermediate_metrics,
            stdout_tail=stdout_capture.text,
            stderr_tail=stderr_capture.text,
        )

    def _monitor(
        self,
        proc: subprocess.Popen[str],
        spec: ExperimentSpec,
        state: _MonitorState,
        stop: threading.Event,
        start_time: float,
    ) -> None:
        memory_enabled = self._rss_sampler.available()
        if not memory_enabled:
            logger.warning(
                "RSS polling unavailable; soft memory cap disabled; "
                "wall-clock timeout remains active"
            )

        while not stop.is_set():
            if proc.poll() is not None:
                return

            elapsed = time.monotonic() - start_time
            remaining = spec.wall_timeout_s - elapsed
            if remaining <= 0:
                state.terminal = "timeout"
                self._kill_process_group(proc)
                return

            if memory_enabled:
                rss = self._rss_sampler.read_mb(proc.pid)
                if rss is not None:
                    if state.peak_rss_mb is None or rss > state.peak_rss_mb:
                        state.peak_rss_mb = rss
                    if rss > spec.memory_cap_mb:
                        state.terminal = "oom"
                        self._kill_process_group(proc)
                        return

            stop.wait(min(self._poll_interval_s, remaining))

    @staticmethod
    def _drain_stream(stream: TextIO, capture: _StreamCapture) -> None:
        try:
            while True:
                chunk = stream.readline(_READ_CHUNK_CHARS)
                if not chunk:
                    break
                capture.feed(chunk)
        except (OSError, ValueError):
            pass
        finally:
            capture.close()
            ExperimentRunner._close_pipe(stream)

    @staticmethod
    def _close_pipe(stream: TextIO) -> None:
        try:
            stream.close()
        except (OSError, ValueError):
            pass

    @staticmethod
    def _kill_process_group(proc: subprocess.Popen[str]) -> None:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            except PermissionError:
                pass
        try:
            proc.kill()
        except OSError:
            pass


def ablate(base: ExperimentSpec, knob: str, values: list[Any]) -> list[ExperimentSpec]:
    """Return one spec per knob value, changing only that config key."""

    if not knob.strip():
        raise ValueError("knob must be non-empty")

    specs: list[ExperimentSpec] = []
    for value in values:
        config = copy.deepcopy(base.config)
        config[knob] = copy.deepcopy(value)
        specs.append(
            replace(
                base,
                config=config,
                spec_id=f"{base.spec_id}_{knob}_{value}",
            )
        )
    return specs


@dataclass(frozen=True, slots=True)
class AblationTable:
    """Results of a single-knob sweep, keyed by the knob value."""

    knob: str
    results: dict[Any, ExperimentResult]


class AblationRunner:
    """Run one-knob-at-a-time sweeps in input order."""

    def __init__(self, runner: ExperimentRunner | None = None) -> None:
        self._runner = runner if runner is not None else ExperimentRunner()

    def run(
        self,
        base: ExperimentSpec,
        knob: str,
        values: list[Any],
    ) -> AblationTable:
        if not knob.strip():
            raise ValueError("knob must be non-empty")

        seen: set[Any] = set()
        for value in values:
            try:
                hash(value)
            except TypeError as exc:
                raise TypeError("ablation values must be hashable") from exc
            if value in seen:
                raise ValueError("ablation values must be unique")
            seen.add(value)

        specs = ablate(base, knob, values)
        results: dict[Any, ExperimentResult] = {}
        for spec, value in zip(specs, values):
            results[value] = self._runner.run(spec)
        return AblationTable(knob=knob, results=results)


def _format_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic experiment runner demo")
    parser.add_argument("--seed", type=int, default=7, help="experiment seed")
    args = parser.parse_args(argv)

    base = ExperimentSpec(
        spec_id="exp_001",
        hypothesis_id=1,
        script_path=str(EXPERIMENT_SCRIPT),
        config={
            "steps": 120,
            "learning_rate": 0.08,
            "sparsity": 0.0,
            "log_every": 30,
        },
        seed=args.seed,
        wall_timeout_s=5.0,
        memory_cap_mb=1024,
        metric_keys=["train_loss", "val_loss", "perplexity", "nonzero_weights"],
    )
    timeout_spec = replace(
        base,
        spec_id="exp_002",
        config={**base.config, "sleep_s": 5.0},
        wall_timeout_s=1.0,
        memory_cap_mb=512,
    )

    runner = ExperimentRunner()
    base_result = runner.run(base)
    timeout_result = runner.run(timeout_spec)
    table = AblationRunner(runner).run(base, "sparsity", [0.0, 0.05, 0.2, 0.5])

    metric_text = " ".join(
        f"{key}={_format_metric(base_result.metrics.get(key))}"
        for key in base.metric_keys
    )
    lines = [
        "Experiment Runner demo",
        f"base: seed={args.seed} wall_timeout_s=5.00 memory_cap_mb=1024",
        f"exp_001: terminal={base_result.terminal} exit={base_result.exit_code} "
        f"metrics {metric_text} intermediate={len(base_result.intermediate_metrics)}",
        f"exp_002: terminal={timeout_result.terminal}",
        "ablation: knob=sparsity base=exp_001",
    ]
    for value, result in table.results.items():
        lines.append(
            f"  value={value} terminal={result.terminal} "
            f"val_loss={_format_metric(result.metrics.get('val_loss'))} "
            f"nonzero_weights={_format_metric(result.metrics.get('nonzero_weights'))}"
        )

    print("\n".join(lines))
    return 0 if base_result.terminal == "ok" and timeout_result.terminal == "timeout" else 1


if __name__ == "__main__":
    raise SystemExit(main())
