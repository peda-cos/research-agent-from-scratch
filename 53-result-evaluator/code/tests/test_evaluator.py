from __future__ import annotations

import math
import unittest
from collections.abc import Sequence

from code.main import (
    HIGHER,
    LINEAR,
    LOG,
    LOWER,
    Evaluator,
    MetricSpec,
    PairingError,
    RunResult,
    paired_t_test,
    regularized_incomplete_beta,
    two_sided_p,
)


def run_values(
    values: Sequence[float],
    *,
    prefix: str,
    metric: str = "perplexity",
    terminal: str = "ok",
    seed_offset: int = 0,
) -> list[RunResult]:
    """Build one RunResult per value with seeds 1..n."""

    return [
        RunResult(
            spec_id=f"{prefix}{index}",
            terminal=terminal,
            metrics={"seed": index + seed_offset, metric: value},
        )
        for index, value in enumerate(values, start=1)
    ]


def assert_relative_close(
    test: unittest.TestCase,
    actual: float,
    expected: float,
    rel: float = 1e-12,
) -> None:
    test.assertLessEqual(abs(actual - expected), abs(expected) * rel)


class StatisticalTests(unittest.TestCase):
    def test_paired_t_test_closed_form(self) -> None:
        t_stat, p_value = paired_t_test([11.0, 12.0, 13.0], [10.0, 10.0, 10.0])

        self.assertIsNotNone(t_stat)
        self.assertIsNotNone(p_value)
        assert t_stat is not None
        assert p_value is not None
        self.assertAlmostEqual(t_stat, 3.464101615137755, places=12)
        self.assertAlmostEqual(p_value, 0.07417990022744858, places=12)

    def test_two_sided_p_matches_published_reference(self) -> None:
        references = (
            (0.4549717054410304, 0.6493274702088672),
            (-5.879467544540889, 7.540777129099917e-09),
        )
        for t_stat, expected in references:
            with self.subTest(t_stat=t_stat):
                assert_relative_close(self, two_sided_p(t_stat, 499.0), expected)

        self.assertAlmostEqual(two_sided_p(0.0, 10.0), 1.0, places=12)

    def test_regularized_incomplete_beta_known_values(self) -> None:
        self.assertAlmostEqual(
            regularized_incomplete_beta(2.0, 3.0, 0.5), 0.6875, places=12
        )
        self.assertAlmostEqual(
            regularized_incomplete_beta(0.5, 0.5, 0.5), 0.5, places=12
        )
        self.assertAlmostEqual(
            regularized_incomplete_beta(2.0, 3.0, 0.25)
            + regularized_incomplete_beta(3.0, 2.0, 0.75),
            1.0,
            places=12,
        )
        self.assertEqual(regularized_incomplete_beta(2.0, 3.0, 0.0), 0.0)
        self.assertEqual(regularized_incomplete_beta(2.0, 3.0, 1.0), 1.0)
        with self.assertRaises(ValueError):
            regularized_incomplete_beta(0.0, 3.0, 0.5)
        with self.assertRaises(ValueError):
            regularized_incomplete_beta(2.0, 3.0, 1.5)

    def test_constant_differences_are_degenerate(self) -> None:
        self.assertEqual(paired_t_test([2.0, 2.0, 2.0], [1.0, 1.0, 1.0]), (math.inf, 0.0))
        self.assertEqual(paired_t_test([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]), (0.0, 1.0))
        self.assertEqual(paired_t_test([7.0], [3.0]), (None, None))
        with self.assertRaises(ValueError):
            paired_t_test([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            paired_t_test([math.nan], [1.0])


class PairingAndNormalisationTests(unittest.TestCase):
    def test_log_normalised_path(self) -> None:
        candidates = run_values([28.0, 28.0, 28.0], prefix="candidate")
        baselines = run_values([32.0, 32.0, 32.0], prefix="baseline")
        spec = MetricSpec("perplexity", direction=LOWER, scale=LOG)

        verdict = Evaluator().evaluate(7, spec, candidates, baselines)

        self.assertEqual(verdict.verdict, "improved")
        self.assertAlmostEqual(verdict.candidate_mean, math.log(28.0), places=12)
        self.assertAlmostEqual(verdict.baseline_mean, math.log(32.0), places=12)
        expected = (math.log(32.0) - math.log(28.0)) / math.log(32.0)
        self.assertAlmostEqual(verdict.improvement, expected, places=12)
        self.assertEqual(verdict.p_value, 0.0)

    def test_pairing_error_on_seed_mismatch(self) -> None:
        candidates = run_values([1.0, 2.0], prefix="candidate")
        baselines = [
            RunResult("baseline1", "ok", {"seed": 1, "perplexity": 1.0}),
            RunResult("baseline2", "ok", {"seed": 3, "perplexity": 2.0}),
        ]
        spec = MetricSpec("perplexity", direction=LOWER)

        with self.assertRaises(PairingError):
            Evaluator().evaluate(1, spec, candidates, baselines)

    def test_pairing_is_order_independent(self) -> None:
        candidates = run_values(
            [0.90, 0.91, 0.89], prefix="candidate", metric="accuracy"
        )
        baselines = run_values(
            [0.80, 0.81, 0.79], prefix="baseline", metric="accuracy"
        )
        spec = MetricSpec("accuracy", direction=HIGHER)

        first = Evaluator().evaluate(2, spec, candidates, baselines)
        second = Evaluator().evaluate(2, spec, candidates, list(reversed(baselines)))

        self.assertEqual(first, second)

    def test_duplicate_seed_and_empty_lists_raise_pairing_error(self) -> None:
        spec = MetricSpec("perplexity", direction=LOWER)
        duplicate_candidates = [
            RunResult("candidate1", "ok", {"seed": 1, "perplexity": 1.0}),
            RunResult("candidate2", "ok", {"seed": 1, "perplexity": 2.0}),
        ]
        baselines = run_values([1.0], prefix="baseline")

        with self.assertRaises(PairingError):
            Evaluator().evaluate(3, spec, duplicate_candidates, baselines)
        with self.assertRaises(PairingError):
            Evaluator().evaluate(3, spec, [], [])

    def test_missing_or_invalid_metric_returns_failed(self) -> None:
        spec = MetricSpec("perplexity", direction=LOWER)
        baselines = run_values([32.0], prefix="baseline")

        missing = Evaluator().evaluate(
            4,
            spec,
            [RunResult("candidate_missing", "ok", {"seed": 1})],
            baselines,
        )
        self.assertEqual(missing.verdict, "failed")
        self.assertIn("has no 'perplexity' metric", missing.rationale)

        non_finite = Evaluator().evaluate(
            5,
            spec,
            run_values([math.nan], prefix="candidate"),
            baselines,
        )
        self.assertEqual(non_finite.verdict, "failed")
        self.assertIn("non-finite", non_finite.rationale)

        log_spec = MetricSpec("perplexity", direction=LOWER, scale=LOG)
        non_positive = Evaluator().evaluate(
            6,
            log_spec,
            run_values([0.0], prefix="candidate"),
            baselines,
        )
        self.assertEqual(non_positive.verdict, "failed")
        self.assertIn("non-positive", non_positive.rationale)


if __name__ == "__main__":
    unittest.main()
