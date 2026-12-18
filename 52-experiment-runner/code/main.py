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
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol, TextIO, TypeAlias, Union, cast

logger = logging.getLogger(__name__)

Terminal = Literal["ok", "timeout", "oom", "crash"]
JsonValue: TypeAlias = Union[
    None,
    bool,
    int,
    float,
    str,
    list["JsonValue"],
    dict[str, "JsonValue"],
]

_DEFAULT_POLL_INTERVAL_S = 0.02
_DEFAULT_MAX_CAPTURE_CHARS = 65_536
_DEFAULT_MAX_INTERMEDIATE_METRICS = 10_000
_DEFAULT_MAX_INTERMEDIATE_CHARS = 8_388_608
_MAX_LINE_CHARS = 1_048_576
_READ_CHUNK_CHARS = 8_192
_JOIN_TIMEOUT_S = 2.0
_KILL_GRACE_S = 2.0

EXPERIMENT_SCRIPT = Path(__file__).resolve().parent / "experiments" / "sparsity_experiment.py"


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    """A portable description of one experiment process."""

    spec_id: str
    hypothesis_id: int
    script_path: str
    config: dict[str, JsonValue]
    seed: int
    wall_timeout_s: float
    memory_cap_mb: int
    metric_keys: list[str]

    def __post_init__(self) -> None:
        if not self.spec_id.strip():
            raise ValueError("spec_id must be non-empty")
        if not self.script_path.strip():
            raise ValueError("script_path must be non-empty")
        if isinstance(self.hypothesis_id, bool) or not isinstance(self.hypothesis_id, int):
            raise ValueError("hypothesis_id must be an integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if not math.isfinite(self.wall_timeout_s) or self.wall_timeout_s <= 0:
            raise ValueError("wall_timeout_s must be a positive finite number")
        if (
            isinstance(self.memory_cap_mb, bool)
            or not isinstance(self.memory_cap_mb, int)
            or self.memory_cap_mb <= 0
        ):
            raise ValueError("memory_cap_mb must be a positive integer")
        if not self.metric_keys:
            raise ValueError("metric_keys must be non-empty")
        if any(not isinstance(key, str) or not key.strip() for key in self.metric_keys):
            raise ValueError("metric_keys must not contain blank keys")
        if len(set(self.metric_keys)) != len(self.metric_keys):
            raise ValueError("metric_keys must be unique")
        if not isinstance(self.config, dict) or any(
            not isinstance(key, str) for key in self.config
        ):
            raise ValueError("config must be a JSON object with string keys")
        try:
            json.dumps(self.config, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "config must be JSON-serializable with finite numbers"
            ) from exc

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
    metrics: dict[str, JsonValue]
    intermediate_metrics: list[dict[str, JsonValue]]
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
            with open(f"/proc/{pid}/status", encoding="utf-8") as stream:
                for line in stream:
                    if line.startswith("VmRSS:"):
                        fields = line.split()
                        if len(fields) < 2:
                            return None
                        try:
                            return float(fields[1]) / 1024.0
                        except ValueError:
                            return None
        except (OSError, UnicodeError):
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
        self._tail_parts: deque[str] = deque()
        self._tail_len = 0
        self._tail_cache: str | None = ""
        self._tail_lock = threading.Lock()
        self._line_parts: list[str] = []
        self._line_len = 0
        self._line_oversized = False

    @property
    def text(self) -> str:
        with self._tail_lock:
            if self._tail_cache is None:
                self._tail_cache = "".join(self._tail_parts)
            return self._tail_cache

    def _append_tail(self, chunk: str) -> None:
        cap = self._max_chars
        if cap == 0:
            return
        with self._tail_lock:
            if len(chunk) >= cap:
                self._tail_parts.clear()
                self._tail_parts.append(chunk[-cap:])
                self._tail_len = cap
            else:
                self._tail_parts.append(chunk)
                self._tail_len += len(chunk)
                excess = self._tail_len - cap
                while excess > 0:
                    first = self._tail_parts[0]
                    if len(first) <= excess:
                        self._tail_parts.popleft()
                        self._tail_len -= len(first)
                        excess -= len(first)
                    else:
                        self._tail_parts[0] = first[excess:]
                        self._tail_len -= excess
                        excess = 0
            self._tail_cache = None

    def _reset_line(self) -> None:
        self._line_parts.clear()
        self._line_len = 0
        self._line_oversized = False

    def _append_piece(self, piece: str) -> None:
        if not piece or self._line_oversized:
            return
        remaining = _MAX_LINE_CHARS - self._line_len
        if len(piece) > remaining:
            self._line_parts.clear()
            self._line_len = 0
            self._line_oversized = True
            return
        self._line_parts.append(piece)
        self._line_len += len(piece)

    def _finish_line(self) -> None:
        if self._line_oversized:
            self._reset_line()
            return
        line = "".join(self._line_parts)
        self._reset_line()
        if self._on_line is not None and line:
            self._on_line(line)

    def feed(self, chunk: str) -> None:
        if not chunk:
            return
        self._append_tail(chunk)
        if self._on_line is None:
            return
        start = 0
        while start < len(chunk):
            newline = chunk.find("\n", start)
            if newline < 0:
                self._append_piece(chunk[start:])
                break
            self._append_piece(chunk[start:newline])
            self._finish_line()
            start = newline + 1

    def close(self) -> None:
        if self._on_line is None:
            return
        self._finish_line()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _contains_nonfinite(value: object) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_contains_nonfinite(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_nonfinite(item) for item in value)
    return False


class _MetricsParser:
    """Find the final metrics object while retaining bounded earlier objects."""

    def __init__(
        self,
        required_keys: Sequence[str],
        max_intermediate: int,
        max_intermediate_chars: int,
    ) -> None:
        self._required = frozenset(required_keys)
        self._max_intermediate = max_intermediate
        self._max_chars = max_intermediate_chars
        # (serialized character length, sequence, object)
        self._intermediate: deque[tuple[int, int, dict[str, JsonValue]]] = deque()
        self._after_final: deque[tuple[int, int, dict[str, JsonValue]]] = deque()
        self._total_chars = 0
        self._sequence = 0
        self._metrics: dict[str, JsonValue] | None = None
        self._metrics_size = 0
        self._metrics_seq = 0
        self._lock = threading.Lock()
        self._frozen = False

    def _next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def _evict_oldest(self) -> bool:
        intermediate = self._intermediate[0] if self._intermediate else None
        after_final = self._after_final[0] if self._after_final else None
        if intermediate is None and after_final is None:
            return False
        if intermediate is not None and (
            after_final is None or intermediate[1] < after_final[1]
        ):
            entry = self._intermediate.popleft()
        else:
            assert after_final is not None
            entry = self._after_final.popleft()
        self._total_chars -= entry[0]
        return True

    def _trim(self) -> None:
        while self._total_chars > self._max_chars:
            if not self._evict_oldest():
                return

    def _push(
        self,
        queue: deque[tuple[int, int, dict[str, JsonValue]]],
        size: int,
        obj: dict[str, JsonValue],
    ) -> None:
        queue.append((size, self._next_sequence(), obj))
        self._total_chars += size
        while len(self._intermediate) + len(self._after_final) > self._max_intermediate:
            if not self._evict_oldest():
                break
        self._trim()

    def feed(self, line: str) -> None:
        with self._lock:
            if self._frozen:
                return
            stripped = line.strip()
            if not stripped:
                return
            if stripped[0] != "{" or stripped[-1] != "}":
                return
            try:
                value = json.loads(stripped, parse_constant=_reject_json_constant)
            except (ValueError, RecursionError):
                return
            if not isinstance(value, dict) or _contains_nonfinite(value):
                return
            obj = cast(dict[str, JsonValue], value)
            size = len(stripped)
            if self._required.issubset(obj):
                if self._metrics is not None:
                    self._intermediate.append(
                        (self._metrics_size, self._metrics_seq, self._metrics)
                    )
                    self._total_chars += self._metrics_size
                self._intermediate.extend(self._after_final)
                self._after_final.clear()
                self._metrics = obj
                self._metrics_size = size
                self._metrics_seq = self._next_sequence()
                self._trim()
            elif self._metrics is not None:
                self._push(self._after_final, size, obj)
            else:
                self._push(self._intermediate, size, obj)

    def freeze(self) -> tuple[dict[str, JsonValue], list[dict[str, JsonValue]]]:
        with self._lock:
            self._frozen = True
            intermediate = [entry[2] for entry in self._intermediate]
            if self._metrics is None:
                return {}, intermediate
            return self._metrics, intermediate


class ExperimentRunner:
    """Execute one experiment spec in a supervised child process."""

    def __init__(
        self,
        *,
        poll_interval_s: float = _DEFAULT_POLL_INTERVAL_S,
        max_capture_chars: int = _DEFAULT_MAX_CAPTURE_CHARS,
        max_intermediate_metrics: int = _DEFAULT_MAX_INTERMEDIATE_METRICS,
        max_intermediate_chars: int = _DEFAULT_MAX_INTERMEDIATE_CHARS,
        rss_sampler: RssSampler | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(poll_interval_s) or poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be a positive finite number")
        if max_capture_chars <= 0:
            raise ValueError("max_capture_chars must be positive")
        if max_intermediate_metrics <= 0:
            raise ValueError("max_intermediate_metrics must be positive")
        if max_intermediate_chars <= 0:
            raise ValueError("max_intermediate_chars must be positive")

        self._poll_interval_s = poll_interval_s
        self._max_capture_chars = max_capture_chars
        self._max_intermediate_metrics = max_intermediate_metrics
        self._max_intermediate_chars = max_intermediate_chars
        self._rss_sampler: RssSampler = (
            rss_sampler if rss_sampler is not None else ProcRssSampler()
        )
        self._clock = clock
        self._sleep = sleep

    def run(self, spec: ExperimentSpec) -> ExperimentResult:
        config: dict[str, JsonValue] = {**spec.config, "__seed": spec.seed}

        with tempfile.TemporaryDirectory(prefix="experiment_runner_") as tmp:
            config_path = Path(tmp) / "config.json"
            config_path.write_text(
                json.dumps(config, sort_keys=True, allow_nan=False),
                encoding="utf-8",
            )
            return self._run_process(spec, config_path)

    def _spawn_process(
        self, spec: ExperimentSpec, config_path: Path
    ) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [sys.executable, "--", spec.script_path, str(config_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=(os.name == "posix"),
        )

    def _supervise_process(
        self,
        proc: subprocess.Popen[str],
        spec: ExperimentSpec,
        start_time: float,
    ) -> tuple[int, Terminal | None, float | None]:
        try:
            memory_enabled = self._rss_sampler.available()
        except Exception:
            memory_enabled = False
        if not memory_enabled:
            logger.warning(
                "RSS polling unavailable; soft memory cap disabled; "
                "wall-clock timeout remains active"
            )

        peak_rss_mb: float | None = None
        while True:
            elapsed = self._clock() - start_time
            if elapsed >= spec.wall_timeout_s:
                return self._terminate_process(proc), "timeout", peak_rss_mb

            code = proc.poll()
            if code is not None:
                return code, None, peak_rss_mb

            if memory_enabled:
                try:
                    rss = self._rss_sampler.read_mb(proc.pid)
                except Exception:
                    logger.warning(
                        "RSS polling failed; soft memory cap disabled for "
                        "the rest of the run"
                    )
                    memory_enabled = False
                    rss = None
                if rss is not None:
                    if peak_rss_mb is None or rss > peak_rss_mb:
                        peak_rss_mb = rss
                    if rss > spec.memory_cap_mb:
                        return self._terminate_process(proc), "oom", peak_rss_mb

            remaining = spec.wall_timeout_s - (self._clock() - start_time)
            if remaining <= 0:
                continue
            self._sleep(min(self._poll_interval_s, remaining))

    def _run_process(self, spec: ExperimentSpec, config_path: Path) -> ExperimentResult:
        parser = _MetricsParser(
            spec.metric_keys,
            self._max_intermediate_metrics,
            self._max_intermediate_chars,
        )
        stdout_capture = _StreamCapture(self._max_capture_chars, parser.feed)
        stderr_capture = _StreamCapture(self._max_capture_chars)

        start_time = self._clock()
        proc = self._spawn_process(spec, config_path)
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
        threaded_streams = (
            (stdout_thread, stdout_stream),
            (stderr_thread, stderr_stream),
        )
        started: list[tuple[threading.Thread, TextIO]] = []
        exit_code: int | None = None
        terminal: Terminal | None = None
        peak_rss_mb: float | None = None
        wall_time_s = 0.0
        metrics: dict[str, JsonValue] = {}
        intermediate_metrics: list[dict[str, JsonValue]] = []

        try:
            for thread, stream in threaded_streams:
                thread.start()
                started.append((thread, stream))

            exit_code, terminal, peak_rss_mb = self._supervise_process(
                proc, spec, start_time
            )
        finally:
            wall_time_s = max(0.0, self._clock() - start_time)
            if proc.poll() is None:
                exit_code = self._terminate_process(proc)
            else:
                self._kill_process_group(proc)
            join_deadline = time.monotonic() + _JOIN_TIMEOUT_S
            for thread, _ in started:
                thread.join(timeout=max(0.0, join_deadline - time.monotonic()))
            for thread, stream in threaded_streams:
                if all(thread is not running for running, _ in started):
                    self._close_pipe(stream)
            metrics, intermediate_metrics = parser.freeze()

        assert exit_code is not None
        if terminal is None:
            terminal = "crash" if exit_code != 0 else "ok"
        return ExperimentResult(
            spec_id=spec.spec_id,
            hypothesis_id=spec.hypothesis_id,
            exit_code=exit_code,
            terminal=terminal,
            wall_time_s=wall_time_s,
            peak_rss_mb=peak_rss_mb,
            metrics=metrics,
            intermediate_metrics=intermediate_metrics,
            stdout_tail=stdout_capture.text,
            stderr_tail=stderr_capture.text,
        )

    @staticmethod
    def _drain_stream(stream: TextIO, capture: _StreamCapture) -> None:
        try:
            while True:
                chunk = stream.readline(_READ_CHUNK_CHARS)
                if not chunk:
                    break
                capture.feed(chunk)
        except (OSError, ValueError) as exc:
            logger.warning("failed to drain experiment stream: %s", exc)
        finally:
            try:
                capture.close()
            finally:
                ExperimentRunner._close_pipe(stream)

    @staticmethod
    def _close_pipe(stream: TextIO) -> None:
        try:
            stream.close()
        except (OSError, ValueError) as exc:
            logger.warning("failed to close experiment pipe: %s", exc)

    @classmethod
    def _terminate_process(cls, proc: subprocess.Popen[str]) -> int:
        cls._kill_process_group(proc)
        try:
            return proc.wait(timeout=_KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            pass
        try:
            proc.kill()
        except OSError as exc:
            logger.warning("failed to kill experiment process: %s", exc)
        try:
            return proc.wait(timeout=_KILL_GRACE_S)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("experiment child did not exit after SIGKILL") from exc

    @staticmethod
    def _kill_process_group(proc: subprocess.Popen[str]) -> None:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError as exc:
                logger.warning("failed to kill experiment process group: %s", exc)
        try:
            proc.kill()
        except OSError as exc:
            logger.warning("failed to kill experiment process: %s", exc)


def _validate_knob(knob: str) -> None:
    if not knob.strip():
        raise ValueError("knob must be non-empty")
    if knob == "__seed":
        raise ValueError("__seed is reserved for ExperimentSpec.seed")


def ablate(
    base: ExperimentSpec, knob: str, values: Iterable[JsonValue]
) -> list[ExperimentSpec]:
    """Return one spec per knob value, changing only that config key."""

    _validate_knob(knob)
    materialized = list(values)
    specs: list[ExperimentSpec] = []
    seen_ids: set[str] = set()
    for value in materialized:
        spec_id = f"{base.spec_id}_{knob}_{value}"
        if spec_id in seen_ids:
            raise ValueError(f"ablation produces duplicate spec_id: {spec_id!r}")
        seen_ids.add(spec_id)
        config = {**base.config, knob: value}
        specs.append(
            replace(
                base,
                config=config,
                spec_id=spec_id,
            )
        )
    return specs


@dataclass(frozen=True, slots=True)
class AblationTable:
    """Results of a single-knob sweep, keyed by the knob value."""

    knob: str
    results: dict[JsonValue, ExperimentResult]


class AblationRunner:
    """Run one-knob-at-a-time sweeps in input order."""

    def __init__(self, runner: ExperimentRunner | None = None) -> None:
        self._runner = runner if runner is not None else ExperimentRunner()

    def run(
        self,
        base: ExperimentSpec,
        knob: str,
        values: Iterable[JsonValue],
    ) -> AblationTable:
        _validate_knob(knob)
        materialized = list(values)
        seen: set[JsonValue] = set()
        for value in materialized:
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("ablation values must be finite")
            try:
                hash(value)
            except TypeError as exc:
                raise TypeError("ablation values must be hashable") from exc
            if value in seen:
                raise ValueError("ablation values must be unique")
            seen.add(value)

        specs = ablate(base, knob, materialized)
        results: dict[JsonValue, ExperimentResult] = {}
        for spec, value in zip(specs, materialized):
            results[value] = self._runner.run(spec)
        return AblationTable(knob=knob, results=results)


def _format_metric(value: JsonValue | None) -> str:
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
    base_ok = base_result.terminal == "ok" and all(
        key in base_result.metrics for key in base.metric_keys
    )
    timeout_ok = timeout_result.terminal == "timeout"
    ablations_ok = all(
        result.terminal == "ok"
        and all(key in result.metrics for key in base.metric_keys)
        for result in table.results.values()
    )
    return 0 if base_ok and timeout_ok and ablations_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
