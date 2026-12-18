"""Deterministic synthetic sparsity experiment.

This is a real standalone experiment script: it reads a JSON config path from
argv, runs a seeded NumPy regression loop with an L1 penalty, prints a JSON
learning curve, and prints a final metrics blob. It is not training a real
model; the runner, not the simulation, is the subject of this module.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

# Keep tiny matrix operations reproducible and cheap before NumPy loads BLAS.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from numpy.typing import NDArray


class ConfigError(ValueError):
    """Raised when the experiment config does not match the script contract."""


class ExperimentError(RuntimeError):
    """Raised when the experiment cannot emit valid deterministic output."""


@dataclass(frozen=True, slots=True)
class Settings:
    seed: int
    steps: int
    learning_rate: float
    sparsity: float
    weight_decay: float
    log_every: int
    sleep_s: float
    allocate_mb: float
    hold_s: float
    exit_after_metrics: int
    stderr_text: str
    flood_lines: int


def _load_config(path: str) -> dict[str, Any]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot read config {path!r}: {exc}") from exc

    try:
        value = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ConfigError(f"config {path!r} is not valid JSON: {exc}") from exc

    if not isinstance(value, dict):
        raise ConfigError("config must be a JSON object")
    return cast(dict[str, Any], value)


def _as_int(config: dict[str, Any], key: str, default: int) -> int:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{key} must be an integer")
    return value


def _as_float(config: dict[str, Any], key: str, default: float) -> float:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{key} must be a number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ConfigError(f"{key} must be finite") from exc
    if not math.isfinite(result):
        raise ConfigError(f"{key} must be finite")
    return result


def _as_str(config: dict[str, Any], key: str, default: str) -> str:
    value = config.get(key, default)
    if not isinstance(value, str):
        raise ConfigError(f"{key} must be a string")
    return value


def _parse_settings(config: dict[str, Any]) -> Settings:
    settings = Settings(
        seed=_as_int(config, "__seed", 0),
        steps=_as_int(config, "steps", 120),
        learning_rate=_as_float(config, "learning_rate", 0.08),
        sparsity=_as_float(config, "sparsity", 0.0),
        weight_decay=_as_float(config, "weight_decay", 0.01),
        log_every=_as_int(config, "log_every", 30),
        sleep_s=_as_float(config, "sleep_s", 0.0),
        allocate_mb=_as_float(config, "allocate_mb", 0.0),
        hold_s=_as_float(config, "hold_s", 2.0),
        exit_after_metrics=_as_int(config, "exit_after_metrics", 0),
        stderr_text=_as_str(config, "stderr_text", ""),
        flood_lines=_as_int(config, "flood_lines", 0),
    )
    if settings.seed < 0:
        raise ConfigError("__seed must be non-negative")
    if settings.steps < 1:
        raise ConfigError("steps must be at least 1")
    if settings.learning_rate <= 0:
        raise ConfigError("learning_rate must be positive")
    if settings.sparsity < 0:
        raise ConfigError("sparsity must be non-negative")
    if settings.weight_decay < 0:
        raise ConfigError("weight_decay must be non-negative")
    if settings.log_every < 1:
        raise ConfigError("log_every must be at least 1")
    if settings.sleep_s < 0:
        raise ConfigError("sleep_s must be non-negative")
    if settings.allocate_mb < 0:
        raise ConfigError("allocate_mb must be non-negative")
    if settings.hold_s < 0:
        raise ConfigError("hold_s must be non-negative")
    if settings.exit_after_metrics < 0 or settings.exit_after_metrics > 255:
        raise ConfigError("exit_after_metrics must be between 0 and 255")
    if settings.flood_lines < 0:
        raise ConfigError("flood_lines must be non-negative")
    return settings


def _simulate(
    settings: Settings,
    emit: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    rng = np.random.default_rng(settings.seed)
    features: NDArray[np.float64] = rng.normal(size=(192, 16))
    true_weights: NDArray[np.float64] = rng.normal(size=16)
    noise: NDArray[np.float64] = rng.normal(scale=0.1, size=192)
    targets = features @ true_weights + noise

    x_train = features[:128]
    y_train = targets[:128]
    x_val = features[128:]
    y_val = targets[128:]
    weights: NDArray[np.float64] = np.zeros(16, dtype=np.float64)

    for step in range(1, settings.steps + 1):
        train_error = x_train @ weights - y_train
        train_loss = float(np.mean(train_error**2))
        gradient = (2.0 / 128.0) * (x_train.T @ train_error) + settings.weight_decay * weights
        weights = weights - settings.learning_rate * gradient
        if settings.sparsity > 0:
            threshold = settings.learning_rate * settings.sparsity
            weights = np.sign(weights) * np.maximum(np.abs(weights) - threshold, 0.0)
        val_loss = float(np.mean((x_val @ weights - y_val) ** 2))
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise ExperimentError(f"non-finite loss at step {step}")
        if step % settings.log_every == 0:
            emit(
                {
                    "step": step,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                }
            )

    final_train = float(np.mean((x_train @ weights - y_train) ** 2))
    final_val = float(np.mean((x_val @ weights - y_val) ** 2))
    if (
        not math.isfinite(final_train)
        or not math.isfinite(final_val)
        or final_train < 0.0
        or final_val < 0.0
    ):
        raise ExperimentError("non-finite final loss")
    perplexity = 50.0 if final_val >= math.log(50.0) else math.exp(final_val)
    metrics: dict[str, Any] = {
        "train_loss": final_train,
        "val_loss": final_val,
        "perplexity": perplexity,
        "nonzero_weights": int(np.count_nonzero(weights)),
        "seed": settings.seed,
    }
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: sparsity_experiment.py <config.json>", file=sys.stderr, flush=True)
        return 2

    try:
        settings = _parse_settings(_load_config(args[0]))

        def emit(record: dict[str, Any]) -> None:
            try:
                encoded = json.dumps(record, sort_keys=True, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ExperimentError(
                    "learning-curve record is not finite JSON"
                ) from exc
            print(encoded, flush=True)

        metrics = _simulate(settings, emit)

        if settings.stderr_text:
            print(settings.stderr_text, file=sys.stderr, flush=True)
        for index in range(settings.flood_lines):
            print(f"noise-{index}", flush=True)

        if settings.sleep_s > 0:
            time.sleep(settings.sleep_s)

        if settings.allocate_mb > 0:
            try:
                ballast = bytearray(int(settings.allocate_mb * 1024 * 1024))
                for index in range(0, len(ballast), 4096):
                    ballast[index] = 1
            except (OverflowError, MemoryError, ValueError) as exc:
                raise ExperimentError("cannot allocate requested memory") from exc
            time.sleep(settings.hold_s)

        print(json.dumps(metrics, sort_keys=True, allow_nan=False), flush=True)
        return settings.exit_after_metrics
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr, flush=True)
        return 2
    except ExperimentError as exc:
        print(f"experiment error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
