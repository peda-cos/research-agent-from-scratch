"""End-to-end contract tests for the research demo."""

from __future__ import annotations

import contextlib
import io
import json
import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import Any, cast
from unittest import mock

from code.main import (
    BestResultError,
    BranchReport,
    CriticLoopError,
    DemoError,
    DemoReport,
    Hypothesis,
    NoTriggerError,
    PaperTrigger,
    PaperValidationError,
    PaperWriter,
    ScheduleReport,
    SchedulerError,
    STOP_REASONS,
    _safe_identifier,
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


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


class HardeningTests(unittest.TestCase):
    def test_invalid_payloads_raise_before_creating_output(self) -> None:
        cases = [
            {"reward": -0.1, "delay_ms": 0.0, "generation": 0},
            {"reward": 1.1, "delay_ms": 0.0, "generation": 0},
            {"reward": 0.5, "delay_ms": -1.0, "generation": 0},
            {"reward": 0.5, "delay_ms": 0.0, "generation": -1},
            {"reward": 0.5, "delay_ms": 0.0, "generation": True},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                with tempfile.TemporaryDirectory() as tmp:
                    output = Path(tmp) / "out"
                    with self.assertRaises(DemoError):
                        run_demo(output, seed=(Hypothesis("h", "b", payload),))
                    self.assertFalse(output.exists())

    def test_failed_experiment_trace_aborts_before_output(self) -> None:
        async def failing_runner(hypothesis: Any) -> Any:
            raise RuntimeError("boom")

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            with mock.patch("code.main.run_hypothesis", failing_runner):
                with self.assertRaisesRegex(DemoError, "failed"):
                    run_demo(output)
            self.assertFalse(output.exists())

    def test_main_handles_critic_loop_error_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            stderr = io.StringIO()
            with mock.patch(
                "code.main.run_critic_loop",
                side_effect=CriticLoopError("critic returned round 2, expected 1"),
            ):
                with contextlib.redirect_stderr(stderr):
                    code = main(["--output", str(output)])
            self.assertEqual(code, 1)
            self.assertIn("error:", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_output_path_validation(self) -> None:
        for value in ("", "   "):
            with self.subTest(value=value):
                with self.assertRaises(DemoError):
                    run_demo(value)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing_file = root / "file"
            existing_file.write_text("x", encoding="utf-8")
            with self.assertRaises(DemoError):
                run_demo(existing_file)
            real = root / "real"
            real.mkdir()
            link = root / "link"
            link.symlink_to(real)
            with self.assertRaisesRegex(DemoError, "symlink"):
                run_demo(link)
            unrelated = root / "unrelated"
            unrelated.mkdir()
            (unrelated / "junk.txt").write_text("x", encoding="utf-8")
            with self.assertRaisesRegex(DemoError, "unexpected entries"):
                run_demo(unrelated)
            home = root / "home"
            home.mkdir()
            (home / "junk.txt").write_text("x", encoding="utf-8")
            with mock.patch.dict(os.environ, {"HOME": str(home)}):
                with self.assertRaisesRegex(DemoError, "unexpected entries"):
                    run_demo("~")
            for argument in ("", str(existing_file), str(link), str(unrelated)):
                with self.subTest(argument=argument):
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        code = main(["--output", argument])
                    self.assertEqual(code, 1)
                    self.assertIn("error:", stderr.getvalue())
            with mock.patch.dict(os.environ, {"HOME": str(home)}):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = main(["--output", "~"])
                self.assertEqual(code, 1)
                self.assertIn("error:", stderr.getvalue())

    def test_failed_rerun_preserves_previous_complete_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "out"
            run_demo(output)
            before = _snapshot(output)

            with self.assertRaises(PaperValidationError):
                run_demo(output, writer=_RejectingWriter())
            self.assertEqual(_snapshot(output), before)
            self.assertEqual([entry.name for entry in root.iterdir()], ["out"])

            real_replace = os.replace

            def fail_install(
                source: str | os.PathLike[str],
                destination: str | os.PathLike[str],
            ) -> None:
                if (
                    Path(destination) == output
                    and Path(source).name.startswith(f".{output.name}.stage-")
                ):
                    raise OSError("install failed")
                real_replace(source, destination)

            with mock.patch("code.main.os.replace", side_effect=fail_install):
                with self.assertRaisesRegex(DemoError, "cannot publish"):
                    run_demo(output)
            self.assertEqual(_snapshot(output), before)
            self.assertEqual([entry.name for entry in root.iterdir()], ["out"])

    def test_writer_and_manifest_seams_raise_demo_error(self) -> None:
        class NoneWriter:
            def write(self, paper: Any, output_dir: Any) -> None:
                return None

        class ElsewhereWriter:
            def write(self, paper: Any, output_dir: Any) -> Any:
                elsewhere = Path(output_dir).parent / "elsewhere"
                elsewhere.mkdir(parents=True, exist_ok=True)
                return elsewhere

        class ManifestWriter:
            def __init__(self, payload: dict[str, object]) -> None:
                self._payload = payload

            def write(self, paper: Any, output_dir: Any) -> Any:
                target = Path(output_dir)
                target.mkdir(parents=True, exist_ok=True)
                (target / "manifest.json").write_text(
                    json.dumps(self._payload), encoding="utf-8"
                )
                return target

        class InvalidUtf8Writer:
            def write(self, paper: Any, output_dir: Any) -> Any:
                target = Path(output_dir)
                target.mkdir(parents=True, exist_ok=True)
                (target / "manifest.json").write_bytes(b"\xff")
                return target

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index, writer in enumerate((NoneWriter(), ElsewhereWriter())):
                with self.subTest(writer=type(writer).__name__):
                    with self.assertRaises(DemoError):
                        run_demo(
                            root / f"out-{index}",
                            writer=cast(Any, writer),
                        )
            with self.assertRaises(DemoError):
                run_demo(root / "out-utf8", writer=InvalidUtf8Writer())

        bad_manifests: list[dict[str, object]] = [
            {"sections": None, "figures": [{"path": "fig.png"}], "citations": []},
            {"sections": [{"id": "s"}], "figures": [], "citations": []},
            {"sections": [{"id": "s"}], "figures": [{"path": "missing.png"}], "citations": []},
        ]
        for index, payload in enumerate(bad_manifests):
            with self.subTest(payload=payload):
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises(DemoError):
                        run_demo(
                            Path(tmp) / f"out-{index}",
                            writer=ManifestWriter(payload),
                        )

        class EscapingWriter:
            def write(self, paper: Any, output_dir: Any) -> Any:
                target = Path(output_dir)
                target.mkdir(parents=True, exist_ok=True)
                (target.parent / "outside.png").write_bytes(b"png")
                (target / "manifest.json").write_text(
                    json.dumps(
                        {
                            "sections": [{"id": "s"}],
                            "figures": [{"path": "../outside.png"}],
                            "citations": [],
                        }
                    ),
                    encoding="utf-8",
                )
                return target

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(DemoError, "escapes"):
                run_demo(Path(tmp) / "out", writer=EscapingWriter())

    def test_non_ascii_and_punctuation_branch_names_produce_valid_ids(self) -> None:
        self.assertRegex(_safe_identifier("branch-distill"), r"^branch-distill$")
        self.assertNotEqual(
            _safe_identifier("!!!"),
            _safe_identifier("???"),
        )
        self.assertRegex(_safe_identifier("!!!"), r"^branch-[0-9a-f]{8}$")
        with tempfile.TemporaryDirectory() as tmp:
            report = run_demo(
                Path(tmp) / "out",
                seed=(
                    Hypothesis(
                        "unicode-1",
                        "pesquisa ação !!!",
                        {"reward": 0.85, "delay_ms": 0.0, "generation": 0},
                    ),
                ),
            )
            figures = report.paper_manifest["figures"]
            self.assertIsInstance(figures, list)
            assert isinstance(figures, list)
            figure_id = figures[0]["id"]
            self.assertRegex(figure_id, r"^branch-[A-Za-z0-9.-]+$")
            self.assertNotIn(" ", figure_id)

    def test_demo_report_strips_best_branch_before_membership_check(self) -> None:
        scheduler_report = _report_with(
            (_trigger("distill", 0.81),),
            {"distill": _branch("distill", 0.81)},
        )
        critic_result = run_critic_loop(build_mini_paper(_trigger("distill", 0.81)))
        report = DemoReport(
            scheduler_report=scheduler_report,
            best_branch=" distill ",
            best_reward=0.81,
            critic_result=critic_result,
            paper_manifest={},
            stop_reason="queue_empty",
        )
        self.assertEqual(report.best_branch, "distill")


if __name__ == "__main__":
    unittest.main()
