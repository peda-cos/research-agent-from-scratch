"""Deterministic, resource-bounded experiment execution.

The module treats experiment scripts as untrusted subprocesses: their config is
serialised to a temporary JSON file, their stdout/stderr are drained, and the
parent kills the process group on a wall-clock timeout or a polled soft memory
cap. Results carry one terminal state and the final JSON metrics blob.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Literal

Terminal = Literal["ok", "timeout", "oom", "crash"]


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
