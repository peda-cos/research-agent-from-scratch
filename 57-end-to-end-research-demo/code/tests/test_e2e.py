"""End-to-end contract tests for the research demo."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import Any

from code.main import (
    BestResultError,
    BranchReport,
    DemoReport,
    Hypothesis,
    NoTriggerError,
    PaperTrigger,
    PaperValidationError,
    PaperWriter,
    ScheduleReport,
    SchedulerError,
    STOP_REASONS,
    build_mini_paper,
    main,
    mini_to_full_paper,
    pick_best_branch,
    report_digest,
    run_critic_loop,
    run_demo,
    validate_paper,
)


def _trigger(branch: str, mean_reward: float) -> Any:
    return PaperTrigger(
        branch=branch,
        mean_reward=mean_reward,
        runs=1,
        hypothesis_id=f"{branch}-1",
    )


def _branch(branch: str, mean_reward: float) -> Any:
    return BranchReport(
        branch=branch,
        runs=1,
        reward_sum=mean_reward,
        mean_reward=mean_reward,
        ucb=mean_reward,
        pruned=False,
    )


def _report_with(
    triggers: tuple[Any, ...] = (),
    branches: dict[str, Any] | None = None,
) -> Any:
    branch_map = {} if branches is None else dict(branches)
    return ScheduleReport(
        events=(),
        paper_triggers=triggers,
        branches=branch_map,
        experiments_started=1 if branch_map else 0,
        experiments_run=1 if branch_map else 0,
        follow_ups_enqueued=0,
        hypotheses_remaining=0,
        stop_reason="queue_empty",
        elapsed_s=0.0,
    )


def _low_reward_seeds() -> tuple[Any, ...]:
    return tuple(
        Hypothesis(
            f"low-{index}",
            "low",
            {"reward": 0.1, "delay_ms": 0.0, "generation": 0},
        )
        for index in range(1, 4)
    )


def _converged_draft() -> Any:
    report = _report_with(
        (_trigger("distill", 0.81),),
        {"distill": _branch("distill", 0.81)},
    )
    trigger = pick_best_branch(report)
    return run_critic_loop(build_mini_paper(trigger)).draft


class _ExplodingWriter:
    """Fails loudly if the no-trigger path reaches the writer."""

    def __init__(self) -> None:
        self.calls = 0

    def write(self, paper: Any, output_dir: Any) -> None:
        self.calls += 1
        raise AssertionError("writer must not be invoked without a trigger")


class _RejectingWriter:
    """Simulates a paper-writer contract break."""

    def write(self, paper: Any, output_dir: Any) -> None:
        raise PaperValidationError("forced contract break")


class DemoEndToEndTests(unittest.TestCase):
    def test_demo_end_to_end_populates_all_report_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_demo(tmp)
            self.assertIsInstance(report, DemoReport)
            self.assertEqual(report.best_branch, "distill")
            self.assertAlmostEqual(report.best_reward, 0.81)
            self.assertEqual(report.stop_reason, "queue_empty")
            self.assertEqual(report.scheduler_report.experiments_run, 6)
            self.assertTrue(report.critic_result.converged)
            self.assertEqual(
                report.paper_manifest["title"],
                "Scheduled Research Branch distill: An End-to-End Demo",
            )

            output = Path(tmp)
            for relative in (
                "paper/paper.tex",
                "paper/references.bib",
                "paper/manifest.json",
                "demo-report.json",
                "demo-digest.json",
                "reward-chart.png",
            ):
                self.assertTrue((output / relative).is_file(), relative)
            figures = list((output / "paper" / "figures").glob("*.png"))
            self.assertEqual(len(figures), 1)

            payload = json.loads(
                (output / "demo-report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                set(payload),
                {
                    "best_branch",
                    "best_reward",
                    "critic_result",
                    "paper_manifest",
                    "scheduler_report",
                    "stop_reason",
                },
            )

    def test_demo_is_deterministic_across_runs(self) -> None:
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            first_report = run_demo(first)
            second_report = run_demo(second)
            self.assertEqual(
                report_digest(first_report), report_digest(second_report)
            )
            for relative in (
                "demo-digest.json",
                "paper/manifest.json",
                "paper/paper.tex",
                "paper/references.bib",
                "reward-chart.png",
            ):
                self.assertEqual(
                    (Path(first) / relative).read_bytes(),
                    (Path(second) / relative).read_bytes(),
                    relative,
                )

    def test_best_picker_raises_when_no_triggers(self) -> None:
        report = _report_with()
        with self.assertRaises(NoTriggerError):
            pick_best_branch(report)
        with self.assertRaises(BestResultError):
            pick_best_branch(report)

    def test_no_triggers_raises_typed_error(self) -> None:
        writer = _ExplodingWriter()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NoTriggerError):
                run_demo(tmp, seed=_low_reward_seeds(), writer=writer)
            self.assertEqual(writer.calls, 0)
            self.assertFalse((Path(tmp) / "paper").exists())
            self.assertFalse((Path(tmp) / "demo-report.json").exists())

    def test_paper_validation_error_propagates_from_writer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(
                PaperValidationError, "forced contract break"
            ):
                run_demo(tmp, writer=_RejectingWriter())
            self.assertFalse((Path(tmp) / "demo-report.json").exists())

    def test_full_paper_with_missing_figure_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full_paper = mini_to_full_paper(
                _converged_draft(),
                branch="distill",
                mean_reward=0.81,
                figure_path=root / "missing.png",
                figure_caption="Missing figure probe.",
            )
            with self.assertRaisesRegex(PaperValidationError, "not found"):
                PaperWriter().write(full_paper, root / "paper")

    def test_manifest_contains_picked_branch_figure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            report = run_demo(output)
            figures = report.paper_manifest["figures"]
            self.assertIsInstance(figures, list)
            assert isinstance(figures, list)
            self.assertEqual(len(figures), 1)
            figure = figures[0]
            self.assertEqual(figure["id"], "branch-distill")
            self.assertIn("distill=0.810", figure["caption"])
            self.assertEqual(figure["referenced_by"], ["results"])
            copied = output / "paper" / str(figure["path"])
            self.assertTrue(copied.is_file())

            tex = (output / "paper" / "paper.tex").read_text(encoding="utf-8")
            self.assertIn(r"\includegraphics", tex)
            self.assertIn(r"\label{fig:branch-distill}", tex)
            citations = report.paper_manifest["citations"]
            self.assertIsInstance(citations, list)
            assert isinstance(citations, list)
            bib = (output / "paper" / "references.bib").read_text(
                encoding="utf-8"
            )
            for key in citations:
                self.assertIn(f"{{{key},", bib)

            chart = (output / "reward-chart.png").read_bytes()
            self.assertTrue(chart.startswith(b"\x89PNG\r\n\x1a\n"))
            width, height = struct.unpack(">II", chart[16:24])
            self.assertEqual((width, height), (480, 240))
            position = 8
            idat = bytearray()
            while position < len(chart):
                length = struct.unpack(">I", chart[position : position + 4])[0]
                tag = chart[position + 4 : position + 8]
                if tag == b"IDAT":
                    idat.extend(chart[position + 8 : position + 8 + length])
                position += 12 + length
            raw = zlib.decompress(bytes(idat))
            self.assertIn(bytes((31, 79, 140)), raw)

    def test_scheduler_stop_reason_is_declared(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_demo(tmp)
            scheduler = report.scheduler_report
            self.assertIn(scheduler.stop_reason, STOP_REASONS)
            self.assertEqual(scheduler.stop_reason, "queue_empty")
            self.assertEqual(scheduler.experiments_started, 6)
            self.assertEqual(scheduler.experiments_run, 6)
            self.assertEqual(scheduler.hypotheses_remaining, 0)
            self.assertEqual(len(scheduler.branches), 3)
            for branch in scheduler.branches.values():
                self.assertEqual(branch.runs, 2)
            self.assertEqual(len(scheduler.paper_triggers), 3)
            for trigger in scheduler.paper_triggers:
                self.assertGreaterEqual(trigger.mean_reward, 0.0)
                self.assertLessEqual(trigger.mean_reward, 1.0)

    def test_picker_uses_trigger_means_and_breaks_ties_alphabetically(self) -> None:
        branches = {
            "alpha": _branch("alpha", 0.70),
            "beta": _branch("beta", 0.70),
            "gamma": _branch("gamma", 0.95),
        }
        triggers = (
            _trigger("beta", 0.70),
            _trigger("gamma", 0.60),
            _trigger("alpha", 0.70),
        )
        winner = pick_best_branch(_report_with(triggers, branches))
        self.assertEqual(winner.branch, "alpha")

        higher = pick_best_branch(
            _report_with(
                (_trigger("alpha", 0.70), _trigger("beta", 0.74)),
                {"alpha": _branch("alpha", 0.70), "beta": _branch("beta", 0.74)},
            )
        )
        self.assertEqual(higher.branch, "beta")

    def test_build_mini_paper_maps_reward_to_originality_tag(self) -> None:
        for mean_reward, tag in (
            (0.81, "high"),
            (0.80, "high"),
            (0.60, "medium"),
            (0.59, "low"),
        ):
            trigger = _trigger("branch", mean_reward)
            paper = build_mini_paper(trigger)
            self.assertEqual(paper.originality_tag, tag)
            self.assertEqual(
                [section.id for section in paper.sections],
                ["introduction", "results"],
            )
            self.assertIn("branch", paper.abstract)
            self.assertIn(f"{mean_reward:.3f}", paper.abstract)
            self.assertTrue(paper.title)

    def test_mini_to_full_paper_declares_every_citation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            draft = _converged_draft()
            full_paper = mini_to_full_paper(
                draft,
                branch="distill",
                mean_reward=0.81,
                figure_path=Path(tmp) / "chart.png",
                figure_caption="Synthetic evidence chart.",
            )
            expected = sorted(
                {
                    reference.removeprefix("cite:")
                    for section in draft.sections
                    for reference in section.citation_refs
                }
            )
            self.assertEqual(
                sorted(entry.key for entry in full_paper.bibliography), expected
            )
            for section in full_paper.sections:
                self.assertTrue(set(section.cites) <= set(expected))
                for key in section.cites:
                    self.assertIn(f"[[cite:{key}]]", section.body)

            self.assertEqual(len(full_paper.figures), 1)
            results = next(
                section for section in full_paper.sections if section.id == "results"
            )
            self.assertEqual(results.figures, ("branch-distill",))
            for section in full_paper.sections:
                if section.id != "results":
                    self.assertEqual(section.figures, ())
            validate_paper(full_paper)

    def test_cli_prints_stable_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = io.StringIO()
            with contextlib.redirect_stdout(first):
                code = main(["--output", tmp])
            self.assertEqual(code, 0)
            text = first.getvalue()
            for expected in (
                "stop: queue_empty",
                "experiments: 6 run / 6 started",
                "best: distill (0.810)",
                "critic: target after 3 rounds",
                "paper: 4 sections / 1 figures / 4 citations",
            ):
                self.assertIn(expected, text)

            second = io.StringIO()
            with contextlib.redirect_stdout(second):
                code = main(["--output", tmp])
            self.assertEqual(code, 0)
            self.assertEqual(text, second.getvalue())

    def test_scheduler_contract_error_propagates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            duplicate = (
                Hypothesis("dup", "a", {"reward": 0.5}),
                Hypothesis("dup", "b", {"reward": 0.5}),
            )
            with self.assertRaises(SchedulerError):
                run_demo(tmp, seed=duplicate)
            self.assertFalse((Path(tmp) / "demo-report.json").exists())


if __name__ == "__main__":
    unittest.main()
