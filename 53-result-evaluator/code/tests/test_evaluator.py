from __future__ import annotations

import io
import math
import unittest
from collections.abc import Sequence
from contextlib import redirect_stdout
from typing import cast
from unittest import mock

from code.main import (
    HIGHER,
    LINEAR,
    LOG,
    LOWER,
    Direction,
    Evaluator,
    MetricSpec,
    PairingError,
    RunResult,
    Scale,
    Terminal,
    main,
    paired_t_test,
    regularized_incomplete_beta,
    relative_improvement,
    two_sided_p,
)


def run_values(
    values: Sequence[float],
    *,
    prefix: str,
    metric: str = "perplexity",
    terminal: Terminal = "ok",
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

    def test_relative_improvement_is_direction_aware(self) -> None:
        self.assertAlmostEqual(
            relative_improvement(1.1, 1.0, HIGHER), 0.1, places=12
        )
        self.assertAlmostEqual(
            relative_improvement(0.9, 1.0, LOWER), 0.1, places=12
        )
        self.assertAlmostEqual(
            relative_improvement(0.9, 1.0, HIGHER), -0.1, places=12
        )
        self.assertAlmostEqual(
            relative_improvement(1.1, 1.0, LOWER), -0.1, places=12
        )
        with self.assertRaises(ValueError):
            relative_improvement(1.0, 0.0, LOWER)
        with self.assertRaises(ValueError):
            relative_improvement(math.nan, 1.0, LOWER)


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
        with self.assertRaises(PairingError):
            Evaluator().evaluate(
                3,
                spec,
                [RunResult("candidate_no_seed", "ok", {})],
                baselines,
            )
        with self.assertRaises(PairingError):
            Evaluator().evaluate(
                3,
                spec,
                [RunResult("candidate_bad_seed", "ok", {"seed": "1"})],
                baselines,
            )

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


class VerdictPathTests(unittest.TestCase):
    def test_improved_path(self) -> None:
        candidates = run_values(
            [0.875, 0.9375, 0.8125, 0.90625],
            prefix="candidate",
            metric="accuracy",
        )
        baselines = run_values(
            [0.75, 0.8125, 0.6875, 0.78125],
            prefix="baseline",
            metric="accuracy",
        )
        verdict = Evaluator().evaluate(
            11,
            MetricSpec("accuracy", direction=HIGHER, scale=LINEAR),
            candidates,
            baselines,
        )

        self.assertEqual(verdict.verdict, "improved")
        self.assertGreater(verdict.improvement, 0.0)
        self.assertEqual(verdict.p_value, 0.0)
        self.assertEqual(verdict.hypothesis_id, 11)
        self.assertEqual(verdict.metric, "accuracy")
        self.assertEqual(verdict.direction, HIGHER)
        self.assertEqual(verdict.scale, LINEAR)
        self.assertEqual(verdict.significance_threshold, 0.05)
        self.assertEqual(verdict.improvement_threshold, 0.02)
        self.assertIn("improved by", verdict.rationale)

    def test_regressed_path(self) -> None:
        candidates = run_values(
            [0.80, 0.82, 0.79, 0.81],
            prefix="candidate",
            metric="accuracy",
        )
        baselines = run_values(
            [0.90, 0.92, 0.89, 0.91],
            prefix="baseline",
            metric="accuracy",
        )
        verdict = Evaluator().evaluate(
            12,
            MetricSpec("accuracy", direction=HIGHER),
            candidates,
            baselines,
        )

        self.assertEqual(verdict.verdict, "regressed")
        self.assertLess(verdict.improvement, 0.0)
        self.assertIn("regressed", verdict.rationale)

    def test_noise_below_improvement_threshold(self) -> None:
        verdict = Evaluator().evaluate(
            13,
            MetricSpec("perplexity", direction=LOWER),
            run_values([99.0, 99.0, 99.0], prefix="candidate"),
            run_values([100.0, 100.0, 100.0], prefix="baseline"),
        )

        self.assertEqual(verdict.verdict, "noise")
        self.assertEqual(verdict.p_value, 0.0)
        self.assertIn("2.00% improvement threshold", verdict.rationale)

    def test_noise_not_significant(self) -> None:
        verdict = Evaluator().evaluate(
            14,
            MetricSpec("latency", direction=LOWER),
            run_values(
                [96.0, 118.0, 80.0, 112.0, 94.0],
                prefix="candidate",
                metric="latency",
            ),
            run_values(
                [100.0, 120.0, 90.0, 110.0, 100.0],
                prefix="baseline",
                metric="latency",
            ),
        )

        self.assertEqual(verdict.verdict, "noise")
        self.assertGreater(verdict.improvement, 0.02)
        self.assertIsNotNone(verdict.p_value)
        assert verdict.p_value is not None
        self.assertGreater(verdict.p_value, 0.05)
        self.assertIn("5.00% significance threshold", verdict.rationale)

    def test_noise_with_single_pair(self) -> None:
        verdict = Evaluator().evaluate(
            15,
            MetricSpec("perplexity", direction=LOWER),
            run_values([90.0], prefix="candidate"),
            run_values([100.0], prefix="baseline"),
        )

        self.assertEqual(verdict.verdict, "noise")
        self.assertGreater(verdict.improvement, 0.02)
        self.assertIsNone(verdict.p_value)
        self.assertIn("at least 2", verdict.rationale)

    def test_failed_terminal_path(self) -> None:
        spec = MetricSpec("perplexity", direction=LOWER, scale=LOG)
        failed_candidate = Evaluator().evaluate(
            16,
            spec,
            [RunResult("exp_failed", "timeout", {"seed": 1})],
            run_values([32.0], prefix="baseline"),
        )

        self.assertEqual(failed_candidate.verdict, "failed")
        self.assertIsNone(failed_candidate.p_value)
        self.assertTrue(math.isnan(failed_candidate.candidate_mean))
        self.assertTrue(math.isnan(failed_candidate.baseline_mean))
        self.assertIn("exp_failed", failed_candidate.rationale)
        self.assertIn("timeout", failed_candidate.rationale)

        failed_baseline = Evaluator().evaluate(
            17,
            spec,
            run_values([28.0], prefix="candidate"),
            [RunResult("baseline_failed", "crash", {"seed": 1})],
        )
        self.assertEqual(failed_baseline.verdict, "failed")
        self.assertIn("baseline_failed", failed_baseline.rationale)
        self.assertIn("crash", failed_baseline.rationale)

    def test_zero_baseline_mean_returns_failed(self) -> None:
        verdict = Evaluator().evaluate(
            18,
            MetricSpec("loss", direction=LOWER),
            run_values([1.0], prefix="candidate", metric="loss"),
            run_values([0.0], prefix="baseline", metric="loss"),
        )

        self.assertEqual(verdict.verdict, "failed")
        self.assertIsNone(verdict.p_value)
        self.assertIn("baseline mean is zero", verdict.rationale)

    def test_improvement_threshold_boundary(self) -> None:
        verdict = Evaluator().evaluate(
            18,
            MetricSpec("perplexity", direction=LOWER),
            run_values([98.0, 98.0, 98.0], prefix="candidate"),
            run_values([100.0, 100.0, 100.0], prefix="baseline"),
        )

        self.assertAlmostEqual(verdict.improvement, 0.02, places=15)
        self.assertEqual(verdict.p_value, 0.0)
        self.assertEqual(verdict.verdict, "improved")

    def test_contract_validation(self) -> None:
        with self.assertRaises(ValueError):
            MetricSpec(" ", HIGHER)
        with self.assertRaises(ValueError):
            MetricSpec("accuracy", cast(Direction, "sideways"))
        with self.assertRaises(ValueError):
            MetricSpec("accuracy", HIGHER, cast(Scale, "sqrt"))
        with self.assertRaises(ValueError):
            Evaluator(significance_threshold=-0.1)
        with self.assertRaises(ValueError):
            Evaluator(significance_threshold=1.1)
        with self.assertRaises(ValueError):
            Evaluator(significance_threshold=math.nan)
        with self.assertRaises(ValueError):
            Evaluator(improvement_threshold=-0.1)
        with self.assertRaises(ValueError):
            Evaluator(improvement_threshold=math.nan)

    def test_evaluation_is_deterministic_and_pure(self) -> None:
        candidates = run_values(
            [0.90, 0.92, 0.89],
            prefix="candidate",
            metric="accuracy",
        )
        baselines = run_values(
            [0.80, 0.82, 0.79],
            prefix="baseline",
            metric="accuracy",
        )
        candidate_ids = [result.spec_id for result in candidates]
        baseline_ids = [result.spec_id for result in baselines]
        candidate_metrics = [dict(result.metrics) for result in candidates]
        baseline_metrics = [dict(result.metrics) for result in baselines]
        spec = MetricSpec("accuracy", direction=HIGHER)

        first = Evaluator().evaluate(19, spec, candidates, baselines)
        second = Evaluator().evaluate(19, spec, candidates, baselines)

        self.assertEqual(first, second)
        self.assertEqual([result.spec_id for result in candidates], candidate_ids)
        self.assertEqual([result.spec_id for result in baselines], baseline_ids)
        self.assertEqual([result.metrics for result in candidates], candidate_metrics)
        self.assertEqual([result.metrics for result in baselines], baseline_metrics)


class HardeningTests(unittest.TestCase):
    def test_large_means_do_not_overflow(self) -> None:
        spec = MetricSpec("accuracy", direction=HIGHER)
        baseline = run_values([1e308, 1e308], prefix="baseline", metric="accuracy")
        candidate = run_values(
            [1e308, 1e308], prefix="candidate", metric="accuracy"
        )
        verdict = Evaluator().evaluate(1, spec, candidate, baseline)
        self.assertEqual(verdict.verdict, "noise")
        self.assertEqual(verdict.candidate_mean, 1e308)
        self.assertEqual(verdict.baseline_mean, 1e308)

        extreme = run_values(
            [1e308, 1e308], prefix="candidate-extreme", metric="accuracy"
        )
        opposite = run_values(
            [-1e308, -1e308], prefix="baseline-extreme", metric="accuracy"
        )
        extreme_verdict = Evaluator().evaluate(2, spec, extreme, opposite)
        self.assertEqual(extreme_verdict.verdict, "failed")

    def test_tiny_differences_keep_finite_t_and_nonzero_p(self) -> None:
        t_stat, p_value = paired_t_test(
            [2e-200, 4e-200], [0.0, 0.0]
        )
        self.assertIsNotNone(t_stat)
        self.assertIsNotNone(p_value)
        assert t_stat is not None
        assert p_value is not None
        self.assertTrue(math.isfinite(t_stat))
        self.assertTrue(math.isfinite(p_value))
        self.assertGreater(p_value, 0.0)
        self.assertAlmostEqual(t_stat, 3.0, places=12)
        self.assertAlmostEqual(p_value, 0.2048327646991332, places=10)

    def test_equal_non_dyadic_differences_are_degenerate(self) -> None:
        t_stat, p_value = paired_t_test([0.2, 0.2, 0.2], [0.1, 0.1, 0.1])
        self.assertEqual(t_stat, math.inf)
        self.assertEqual(p_value, 0.0)

    def test_zero_improvement_is_noise_at_zero_thresholds(self) -> None:
        spec = MetricSpec("accuracy", direction=HIGHER)
        candidates = run_values([1.0, 1.0], prefix="candidate", metric="accuracy")
        baselines = run_values([1.0, 1.0], prefix="baseline", metric="accuracy")
        verdict = Evaluator(
            significance_threshold=1.0,
            improvement_threshold=0.0,
        ).evaluate(1, spec, candidates, baselines)
        self.assertEqual(verdict.verdict, "noise")
        self.assertEqual(verdict.improvement, 0.0)
        self.assertNotIn("exceeds", verdict.rationale)

    def test_relative_improvement_rejects_unknown_direction(self) -> None:
        with self.assertRaises(ValueError):
            relative_improvement(
                2.0,
                1.0,
                cast(Direction, cast(object, "sideways")),
            )

    def test_huge_df_p_value_is_accurate_and_nonzero(self) -> None:
        p_value = two_sided_p(1.0, 1e16)
        self.assertTrue(math.isfinite(p_value))
        self.assertGreater(p_value, 0.0)
        self.assertLess(p_value, 1.0)
        self.assertAlmostEqual(p_value, 0.31731050786291415, places=8)

    def test_non_finite_beta_evaluation_raises_instead_of_clamping(self) -> None:
        with mock.patch(
            "code.main._beta_continued_fraction", return_value=float("nan")
        ):
            with self.assertRaises(RuntimeError):
                regularized_incomplete_beta(2.0, 3.0, 0.5)


class DemoTests(unittest.TestCase):
    def test_demo_is_deterministic(self) -> None:
        first = io.StringIO()
        second = io.StringIO()
        with redirect_stdout(first):
            first_code = main()
        with redirect_stdout(second):
            second_code = main()

        output = first.getvalue()
        self.assertEqual(first_code, 0)
        self.assertEqual(second_code, 0)
        self.assertEqual(output, second.getvalue())
        self.assertTrue(output.startswith("Result Evaluator demo\n"))
        for label in ("improved", "regressed", "noise", "failed"):
            self.assertIn(f"verdict={label}", output)
        self.assertEqual(output.count("  rationale: "), 5)


if __name__ == "__main__":
    unittest.main()
