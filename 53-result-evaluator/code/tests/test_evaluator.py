from __future__ import annotations

import math
import unittest
from collections.abc import Sequence

from code.main import (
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


if __name__ == "__main__":
    unittest.main()
