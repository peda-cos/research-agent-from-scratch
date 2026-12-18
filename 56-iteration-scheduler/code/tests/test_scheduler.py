"""Contract and behavior tests for the UCB1 iteration scheduler."""

from __future__ import annotations

import asyncio
import gc
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

from code.main import (
    BranchStats,
    Hypothesis,
    IterationScheduler,
    Result,
    SchedulerError,
    make_deterministic_expander,
    make_deterministic_runner,
    report_to_dict,
    ucb_score,
    write_json,
)


def _payload_reward(hypothesis: Hypothesis) -> float:
    value = hypothesis.payload.get("reward", 0.5)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AssertionError("test reward payload must be numeric")
    return float(value)


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AssertionError("test value must be numeric")
    return float(value)


class ValidationTests(unittest.TestCase):
    def test_huge_integer_config_raises_scheduler_error(self) -> None:
        async def runner(hypothesis: Hypothesis) -> Result:
            return Result(hypothesis.id, hypothesis.branch, 0.5)

        with self.assertRaises(SchedulerError):
            make_deterministic_runner(default_delay_ms=10**400)
        with self.assertRaises(SchedulerError):
            IterationScheduler(
                [Hypothesis("h", "a")],
                runner,
                exploration_c=cast(Any, 10**400),
            )
    def test_contract_and_configuration_validation(self) -> None:
        with self.assertRaises(SchedulerError):
            Hypothesis("", "branch")
        with self.assertRaises(SchedulerError):
            Hypothesis("id", "   ")
        with self.assertRaises(SchedulerError):
            Result("id", "branch", float("nan"))
        with self.assertRaises(SchedulerError):
            Result("id", "branch", 1.1)
        with self.assertRaises(SchedulerError):
            BranchStats("branch", runs=-1)
        with self.assertRaises(SchedulerError):
            BranchStats("branch", reward_sum=-0.1)

        async def runner(hypothesis: Hypothesis) -> Result:
            return Result(hypothesis.id, hypothesis.branch, 0.5)

        hypothesis = Hypothesis("same", "a")
        with self.assertRaises(SchedulerError):
            IterationScheduler([hypothesis, hypothesis], runner)
        with self.assertRaises(SchedulerError):
            IterationScheduler([hypothesis], runner, slots=0)
        with self.assertRaises(SchedulerError):
            IterationScheduler([hypothesis], runner, exploration_c=-1.0)
        with self.assertRaises(SchedulerError):
            IterationScheduler([hypothesis], runner, paper_threshold=1.5)
        with self.assertRaises(SchedulerError):
            IterationScheduler([hypothesis], runner, prune_after_runs=0)
        with self.assertRaises(SchedulerError):
            IterationScheduler([hypothesis], runner, max_experiments=-1)
        with self.assertRaises(SchedulerError):
            IterationScheduler([hypothesis], runner, max_seconds=-0.1)


class ScoringTests(unittest.TestCase):
    def test_ucb_formula_untried_branch_and_invalid_totals(self) -> None:
        stats = BranchStats("branch", runs=4, reward_sum=2.4)
        expected = 0.6 + math.sqrt(2.0 * math.log(10) / 4)
        self.assertAlmostEqual(
            ucb_score(stats, total_runs=10, exploration_c=math.sqrt(2.0)),
            expected,
        )
        self.assertTrue(
            math.isinf(
                ucb_score(
                    BranchStats("untried"),
                    total_runs=0,
                    exploration_c=math.sqrt(2.0),
                )
            )
        )
        with self.assertRaises(SchedulerError):
            ucb_score(stats, total_runs=3, exploration_c=math.sqrt(2.0))
        with self.assertRaises(SchedulerError):
            ucb_score(stats, total_runs=10, exploration_c=-1.0)


class HardeningTests(unittest.IsolatedAsyncioTestCase):
    async def test_follow_up_lineage_reaches_generation_two(self) -> None:
        base = make_deterministic_runner(default_delay_ms=0.0, default_reward=0.95)
        seen: list[tuple[str, object]] = []

        async def recording_runner(hypothesis: Hypothesis) -> Result:
            seen.append((hypothesis.id, hypothesis.payload.get("generation", 0)))
            return await base(hypothesis)

        scheduler = IterationScheduler(
            [
                Hypothesis(
                    "root",
                    "branch",
                    payload={"reward": 0.95, "delay_ms": 0.0},
                )
            ],
            recording_runner,
            expander=make_deterministic_expander(reward_step=0.1),
            slots=1,
            max_experiments=5,
            max_seconds=2.0,
        )
        await scheduler.run()
        self.assertIn(("root", 0), seen)
        self.assertTrue(any(generation == 2 for _, generation in seen), seen)

    async def test_protocol_error_does_not_orphan_sibling_task(self) -> None:
        loop = asyncio.get_running_loop()
        context: dict[str, Any] = {}
        previous_handler = loop.get_exception_handler()
        loop.set_exception_handler(
            lambda _loop, ctx: context.setdefault("messages", []).append(ctx)
        )
        try:
            async def runner(hypothesis: Hypothesis) -> Result:
                await asyncio.sleep(0)
                if hypothesis.id == "bad":
                    return Result(hypothesis.id, "wrong-branch", 0.5)
                raise RuntimeError("sibling boom")

            hypotheses = [
                Hypothesis("bad", "a"),
                Hypothesis("sibling", "b"),
            ]
            scheduler = IterationScheduler(
                hypotheses,
                runner,
                slots=2,
                max_experiments=2,
                max_seconds=2.0,
            )
            with self.assertRaisesRegex(SchedulerError, "branch"):
                await scheduler.run()
            await asyncio.sleep(0)
            gc.collect()
        finally:
            loop.set_exception_handler(previous_handler)
        self.assertNotIn("messages", context)

    async def test_sibling_is_cancelled_when_first_result_breaks_protocol(self) -> None:
        cancelled = asyncio.Event()
        ready = asyncio.Event()

        async def runner(hypothesis: Hypothesis) -> Result:
            if hypothesis.id == "bad":
                ready.set()
                return Result(hypothesis.id, "wrong-branch", 0.5)
            ready.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return Result(hypothesis.id, hypothesis.branch, 0.5)

        scheduler = IterationScheduler(
            [Hypothesis("bad", "a"), Hypothesis("slow", "b")],
            runner,
            slots=2,
            max_experiments=2,
            max_seconds=5.0,
        )
        with self.assertRaisesRegex(SchedulerError, "branch"):
            await scheduler.run()
        self.assertTrue(cancelled.is_set())


class AtomicWriteTests(unittest.TestCase):
    def test_failed_atomic_write_preserves_target(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "report.json"
            target.write_text("previous\n", encoding="utf-8")
            with mock.patch(
                "code.main.os.replace", side_effect=OSError("swap failed")
            ):
                with self.assertRaisesRegex(OSError, "swap failed"):
                    write_json(target, {"verdict": "new"})
            self.assertEqual(target.read_text(encoding="utf-8"), "previous\n")
            self.assertEqual([entry.name for entry in root.iterdir()], ["report.json"])


class SelectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_untried_branch_is_scheduled_before_tried_branch(self) -> None:
        dispatched: list[str] = []

        async def runner(hypothesis: Hypothesis) -> Result:
            dispatched.append(hypothesis.id)
            await asyncio.sleep(0)
            return Result(hypothesis.id, hypothesis.branch, 0.9)

        scheduler = IterationScheduler(
            [Hypothesis("a1", "a"), Hypothesis("b1", "b")],
            runner,
            slots=1,
            max_experiments=2,
            max_seconds=5.0,
        )
        report = await scheduler.run()
        self.assertEqual(dispatched, ["a1", "b1"])
        self.assertEqual(
            [event.branch for event in report.events if event.kind == "pick"],
            ["a", "b"],
        )

    async def test_initial_dispatch_spreads_across_untried_branches(self) -> None:
        async def runner(hypothesis: Hypothesis) -> Result:
            await asyncio.sleep(0.001)
            return Result(hypothesis.id, hypothesis.branch, 0.5)

        scheduler = IterationScheduler(
            [
                Hypothesis("a1", "a"),
                Hypothesis("a2", "a"),
                Hypothesis("b1", "b"),
                Hypothesis("c1", "c"),
            ],
            runner,
            slots=3,
            max_experiments=3,
            max_seconds=5.0,
        )
        report = await scheduler.run()
        dispatched_branches = [
            event.branch for event in report.events if event.kind == "dispatch"
        ]
        self.assertEqual(dispatched_branches, ["a", "b", "c"])

    async def test_three_slots_run_concurrently(self) -> None:
        active = 0
        max_active = 0
        release = asyncio.Event()

        async def runner(hypothesis: Hypothesis) -> Result:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            if active == 3:
                release.set()
            await asyncio.wait_for(release.wait(), timeout=1.0)
            active -= 1
            return Result(hypothesis.id, hypothesis.branch, 0.5)

        scheduler = IterationScheduler(
            [
                Hypothesis("a1", "a"),
                Hypothesis("b1", "b"),
                Hypothesis("c1", "c"),
            ],
            runner,
            slots=3,
            max_experiments=3,
            max_seconds=5.0,
        )
        report = await asyncio.wait_for(scheduler.run(), timeout=2.0)
        self.assertEqual(max_active, 3)
        self.assertEqual(report.experiments_run, 3)
        self.assertEqual(
            len([event for event in report.events if event.kind == "result"]), 3
        )


class FeedbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_paper_trigger_fires_once_at_threshold(self) -> None:
        async def runner(hypothesis: Hypothesis) -> Result:
            reward = 0.7 if hypothesis.id == "h1" else 0.9
            await asyncio.sleep(0)
            return Result(hypothesis.id, hypothesis.branch, reward)

        scheduler = IterationScheduler(
            [Hypothesis("h1", "a"), Hypothesis("h2", "a")],
            runner,
            slots=1,
            max_experiments=2,
            max_seconds=5.0,
        )
        report = await scheduler.run()
        self.assertEqual(len(report.paper_triggers), 1)
        trigger = report.paper_triggers[0]
        self.assertEqual(trigger.hypothesis_id, "h1")
        self.assertAlmostEqual(trigger.mean_reward, 0.7)
        self.assertEqual(trigger.runs, 1)
        fan_out_events = [
            event for event in report.events if event.kind == "fan-out"
        ]
        self.assertEqual(len(fan_out_events), 1)
        self.assertIs(fan_out_events[0].detail["paper_trigger"], True)

    async def test_pruning_drops_queued_hypotheses(self) -> None:
        dispatched: list[str] = []

        async def runner(hypothesis: Hypothesis) -> Result:
            dispatched.append(hypothesis.id)
            await asyncio.sleep(0)
            return Result(hypothesis.id, hypothesis.branch, _payload_reward(hypothesis))

        scheduler = IterationScheduler(
            [
                Hypothesis("h1", "low", {"reward": 0.10}),
                Hypothesis("h2", "low", {"reward": 0.15}),
                Hypothesis("h3", "low", {"reward": 0.05}),
                Hypothesis("h4", "low", {"reward": 0.90}),
            ],
            runner,
            slots=1,
            max_experiments=10,
            max_seconds=5.0,
        )
        report = await scheduler.run()
        self.assertEqual(dispatched, ["h1", "h2", "h3"])
        self.assertTrue(report.branches["low"].pruned)
        self.assertEqual(report.branches["low"].runs, 3)
        self.assertAlmostEqual(report.branches["low"].mean_reward, 0.1)
        self.assertEqual(report.stop_reason, "queue_empty")
        prune_events = [event for event in report.events if event.kind == "prune"]
        self.assertEqual(len(prune_events), 1)
        self.assertEqual(prune_events[0].detail["dropped_hypotheses"], 1)

    async def test_high_yield_result_enqueues_follow_ups(self) -> None:
        expanded: list[str] = []

        def expander(result: Result) -> list[Hypothesis]:
            expanded.append(result.hypothesis_id)
            return [
                Hypothesis("follow-1", "a", {"reward": 0.1}),
                Hypothesis("follow-2", "a", {"reward": 0.1}),
            ]

        async def runner(hypothesis: Hypothesis) -> Result:
            await asyncio.sleep(0)
            return Result(hypothesis.id, hypothesis.branch, _payload_reward(hypothesis))

        scheduler = IterationScheduler(
            [Hypothesis("high", "a", {"reward": 0.9})],
            runner,
            slots=2,
            max_experiments=3,
            max_seconds=5.0,
            expander=expander,
        )
        report = await scheduler.run()
        self.assertEqual(expanded, ["high"])
        self.assertEqual(report.follow_ups_enqueued, 2)
        self.assertEqual(report.branches["a"].runs, 3)
        self.assertEqual(len(report.paper_triggers), 1)
        self.assertEqual(
            [
                event.hypothesis_id
                for event in report.events
                if event.kind == "dispatch"
            ],
            ["high", "follow-1", "follow-2"],
        )
        fan_out_events = [
            event for event in report.events if event.kind == "fan-out"
        ]
        self.assertEqual(fan_out_events[-1].detail["follow_ups"], 2)

    def test_deterministic_expander_shape_and_decay(self) -> None:
        expander = make_deterministic_expander()
        follow_ups = expander(Result("parent", "branch", 0.9, {"generation": 2}))
        self.assertEqual(len(follow_ups), 2)
        self.assertEqual([item.id for item in follow_ups], ["parent.f1", "parent.f2"])
        self.assertEqual([item.branch for item in follow_ups], ["branch", "branch"])
        self.assertAlmostEqual(_number(follow_ups[0].payload["reward"]), 0.8)
        self.assertAlmostEqual(_number(follow_ups[1].payload["reward"]), 0.7)
        self.assertEqual(follow_ups[0].payload["generation"], 3)
        self.assertEqual(follow_ups[0].payload["parent"], "parent")

    async def test_low_yield_result_does_not_call_expander(self) -> None:
        calls: list[Result] = []

        def expander(result: Result) -> list[Hypothesis]:
            calls.append(result)
            return []

        async def runner(hypothesis: Hypothesis) -> Result:
            await asyncio.sleep(0)
            return Result(hypothesis.id, hypothesis.branch, 0.5)

        scheduler = IterationScheduler(
            [Hypothesis("h", "a")],
            runner,
            slots=1,
            max_experiments=1,
            max_seconds=5.0,
            expander=expander,
        )
        report = await scheduler.run()
        self.assertEqual(calls, [])
        self.assertEqual(report.paper_triggers, ())
        self.assertEqual(
            [event for event in report.events if event.kind == "fan-out"], []
        )


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_max_experiments_stops_dispatch_and_drains(self) -> None:
        dispatched: list[str] = []

        async def runner(hypothesis: Hypothesis) -> Result:
            dispatched.append(hypothesis.id)
            await asyncio.sleep(0.005)
            return Result(hypothesis.id, hypothesis.branch, 0.5)

        hypotheses = [Hypothesis(f"h{index}", "a") for index in range(10)]
        scheduler = IterationScheduler(
            hypotheses,
            runner,
            slots=2,
            max_experiments=4,
            max_seconds=5.0,
        )
        report = await scheduler.run()
        self.assertEqual(dispatched, ["h0", "h1", "h2", "h3"])
        self.assertEqual(report.experiments_started, 4)
        self.assertEqual(report.experiments_run, 4)
        self.assertEqual(report.hypotheses_remaining, 6)
        self.assertEqual(report.stop_reason, "max_experiments")
        self.assertEqual(
            len([event for event in report.events if event.kind == "result"]), 4
        )

    async def test_max_seconds_stops_dispatch_and_drains(self) -> None:
        dispatched: list[str] = []

        async def runner(hypothesis: Hypothesis) -> Result:
            dispatched.append(hypothesis.id)
            await asyncio.sleep(0.06)
            return Result(hypothesis.id, hypothesis.branch, 0.5)

        hypotheses = [Hypothesis(f"h{index}", "a") for index in range(6)]
        scheduler = IterationScheduler(
            hypotheses,
            runner,
            slots=2,
            max_experiments=10,
            max_seconds=0.025,
        )
        report = await asyncio.wait_for(scheduler.run(), timeout=2.0)
        self.assertEqual(report.stop_reason, "max_seconds")
        self.assertEqual(report.experiments_started, 2)
        self.assertEqual(report.experiments_run, 2)
        self.assertEqual(dispatched, ["h0", "h1"])
        self.assertGreaterEqual(report.elapsed_s, 0.04)

    async def test_zero_budgets_dispatch_nothing(self) -> None:
        calls: list[str] = []

        async def runner(hypothesis: Hypothesis) -> Result:
            calls.append(hypothesis.id)
            return Result(hypothesis.id, hypothesis.branch, 0.5)

        no_experiments = await IterationScheduler(
            [Hypothesis("h", "a")],
            runner,
            max_experiments=0,
            max_seconds=5.0,
        ).run()
        self.assertEqual(no_experiments.stop_reason, "max_experiments")
        self.assertEqual(no_experiments.events, ())
        self.assertEqual(no_experiments.experiments_run, 0)

        no_seconds = await IterationScheduler(
            [Hypothesis("h", "a")],
            runner,
            max_experiments=5,
            max_seconds=0.0,
        ).run()
        self.assertEqual(no_seconds.stop_reason, "max_seconds")
        self.assertEqual(no_seconds.events, ())
        self.assertEqual(no_seconds.experiments_run, 0)
        self.assertEqual(calls, [])


class ReportTests(unittest.IsolatedAsyncioTestCase):
    async def test_serialization_is_strict_and_single_slot_is_deterministic(self) -> None:
        async def runner(hypothesis: Hypothesis) -> Result:
            await asyncio.sleep(0)
            reward = 0.8 if hypothesis.branch == "a" else 0.5
            return Result(hypothesis.id, hypothesis.branch, reward)

        def build() -> IterationScheduler:
            return IterationScheduler(
                [
                    Hypothesis("a1", "a", {"reward": 0.8}),
                    Hypothesis("b1", "b", {"reward": 0.5}),
                ],
                runner,
                slots=1,
                max_experiments=1,
                max_seconds=5.0,
            )

        first = report_to_dict(await build().run())
        second = report_to_dict(await build().run())
        first_elapsed = first.pop("elapsed_s")
        second_elapsed = second.pop("elapsed_s")
        self.assertEqual(first, second)

        text = json.dumps(first, allow_nan=False)
        self.assertNotIn("Infinity", text)
        parsed = json.loads(text)
        self.assertGreaterEqual(_number(first_elapsed), 0.0)
        self.assertGreaterEqual(_number(second_elapsed), 0.0)
        self.assertIsNone(parsed["branches"][1]["ucb"])
        self.assertEqual(parsed["paper_triggers"][0]["event"], "paper.trigger")
        self.assertEqual(parsed["stop_reason"], "max_experiments")


class FailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_runner_failure_is_traced_and_protocol_errors_raise(self) -> None:
        async def failing(hypothesis: Hypothesis) -> Result:
            raise RuntimeError("boom")

        report = await IterationScheduler(
            [Hypothesis("h", "a")],
            failing,
            slots=1,
            max_experiments=1,
            max_seconds=5.0,
        ).run()
        self.assertEqual(report.stop_reason, "max_experiments")
        self.assertEqual(report.experiments_run, 1)
        self.assertEqual(report.branches["a"].runs, 1)
        self.assertAlmostEqual(report.branches["a"].mean_reward, 0.0)
        result_events = [
            event for event in report.events if event.kind == "result"
        ]
        self.assertEqual(len(result_events), 1)
        self.assertIs(result_events[0].detail["failed"], True)
        self.assertIn("RuntimeError: boom", str(result_events[0].detail["error"]))

        async def wrong_identity(hypothesis: Hypothesis) -> Result:
            return Result("different", hypothesis.branch, 0.5)

        with self.assertRaises(SchedulerError):
            await IterationScheduler(
                [Hypothesis("h", "a")],
                wrong_identity,
                slots=1,
                max_experiments=1,
                max_seconds=5.0,
            ).run()

        async def high_yield(hypothesis: Hypothesis) -> Result:
            return Result(hypothesis.id, hypothesis.branch, 0.9)

        def wrong_branch_expander(result: Result) -> list[Hypothesis]:
            return [Hypothesis("follow", "other", {"reward": 0.1})]

        with self.assertRaises(SchedulerError):
            await IterationScheduler(
                [Hypothesis("h", "a")],
                high_yield,
                slots=1,
                max_experiments=2,
                max_seconds=5.0,
                expander=wrong_branch_expander,
            ).run()


if __name__ == "__main__":
    unittest.main()
