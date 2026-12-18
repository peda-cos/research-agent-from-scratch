"""Contract tests for structured critique, revision, and convergence."""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast
from unittest import mock

from code.main import (
    CLARITY_EDIT,
    DIMENSIONS,
    EVIDENCE_EDIT,
    FINAL_VERDICTS,
    METHOD_EDIT,
    RELATED_EDIT,
    TRACE_VERDICTS,
    CriticLoop,
    CriticLoopError,
    Critique,
    CritiqueError,
    DeterministicCritic,
    DeterministicReviser,
    Paper,
    RevisionError,
    Section,
    Suggestion,
    build_demo_paper,
    main,
    make_deterministic_critic_pair,
    write_json,
)


def _scores(value: float) -> dict[str, float]:
    return {dimension: value for dimension in DIMENSIONS}


class ConstantCritic:
    """Returns one score vector every round and proposes nothing."""

    def __init__(self, scores: Mapping[str, float]) -> None:
        self._scores = dict(scores)

    def critique(self, draft: Paper, round: int) -> Critique:
        return Critique(self._scores, (), round, "constant")


class ScriptedCritic:
    """Returns one score vector per round from a fixed script."""

    def __init__(
        self,
        score_vectors: Sequence[Mapping[str, float]],
        suggestions: tuple[Suggestion, ...] = (),
    ) -> None:
        self._vectors = tuple(dict(vector) for vector in score_vectors)
        self._suggestions = suggestions

    def critique(self, draft: Paper, round: int) -> Critique:
        if round < 1 or round > len(self._vectors):
            raise AssertionError(f"no scripted critique for round {round}")
        return Critique(
            self._vectors[round - 1],
            self._suggestions,
            round,
            "scripted",
        )


class WrongRoundCritic:
    """Deliberately echoes the wrong round to test harness validation."""

    def critique(self, draft: Paper, round: int) -> Critique:
        return Critique(_scores(5.0), (), round + 1, "wrong round")


class NoOpReviser:
    """Leaves the draft untouched so termination rules can be isolated."""

    def revise(self, draft: Paper, suggestions: Sequence[Suggestion]) -> Paper:
        return draft


class ValidationTests(unittest.TestCase):
    def test_suggestion_validation_rejects_bad_dimension_and_empty_fields(self) -> None:
        with self.assertRaisesRegex(CritiqueError, "unknown dimension"):
            Suggestion(cast(Any, "style"), "introduction", "Improve it.")
        with self.assertRaisesRegex(CritiqueError, "target must be non-empty"):
            Suggestion("clarity", "   ", "Improve it.")
        with self.assertRaisesRegex(CritiqueError, "edit must be non-empty"):
            Suggestion("clarity", "introduction", "   ")

    def test_critique_requires_exact_dimensions_and_bounded_scores(self) -> None:
        missing = _scores(5.0)
        del missing["clarity"]
        extra = _scores(5.0)
        extra["style"] = 5.0
        cases: list[tuple[str, object]] = [
            ("missing dimensions", missing),
            ("unexpected dimensions", extra),
            ("finite number", _scores(11.0)),
            ("finite number", _scores(-0.1)),
            ("finite number", _scores(math.nan)),
        ]
        for pattern, scores in cases:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(CritiqueError, pattern):
                    Critique(scores, (), 1, "reason")  # type: ignore[arg-type]

        with self.assertRaisesRegex(CritiqueError, "round must be an integer >= 1"):
            Critique(_scores(5.0), (), 0, "reason")
        with self.assertRaisesRegex(CritiqueError, "reason must be non-empty"):
            Critique(_scores(5.0), (), 1, "   ")

    def test_loop_rejects_invalid_configuration(self) -> None:
        critic = ConstantCritic(_scores(5.0))
        reviser = NoOpReviser()
        with self.assertRaisesRegex(CriticLoopError, "target_score"):
            CriticLoop(critic, reviser, target_score=-1.0)
        with self.assertRaisesRegex(CriticLoopError, "target_score"):
            CriticLoop(critic, reviser, target_score=10.1)
        with self.assertRaisesRegex(CriticLoopError, "plateau_epsilon"):
            CriticLoop(critic, reviser, plateau_epsilon=-0.1)
        with self.assertRaisesRegex(CriticLoopError, "plateau_epsilon"):
            CriticLoop(critic, reviser, plateau_epsilon=10.1)
        with self.assertRaisesRegex(CriticLoopError, "max_rounds"):
            CriticLoop(critic, reviser, max_rounds=0)

    def test_loop_rejects_critic_round_mismatch(self) -> None:
        with self.assertRaisesRegex(
            CriticLoopError,
            "critic returned round 2, expected 1",
        ):
            CriticLoop(WrongRoundCritic(), NoOpReviser()).run(build_demo_paper())


class ReviserTests(unittest.TestCase):
    def test_reviser_appends_creates_sections_and_sets_metadata(self) -> None:
        paper = Paper(
            "A Paper",
            "An abstract.",
            (Section("introduction", "Introduction", body="Original body."),),
        )
        suggestions = (
            Suggestion("clarity", "introduction", CLARITY_EDIT),
            Suggestion("evidence", "introduction", EVIDENCE_EDIT),
            Suggestion("evidence", "introduction", EVIDENCE_EDIT),
            Suggestion("novelty", "metadata:originality_tag", "high"),
            Suggestion("methodology", "Method", METHOD_EDIT),
            Suggestion("related_work", "Related Work", RELATED_EDIT),
        )

        revised = DeterministicReviser().revise(paper, suggestions)

        introduction = revised.sections[0]
        self.assertTrue(introduction.body.startswith("Original body."))
        self.assertIn(CLARITY_EDIT, introduction.body)
        self.assertEqual(introduction.body.count(EVIDENCE_EDIT), 2)
        self.assertEqual(introduction.figure_refs, ("fig:introduction-1",))
        self.assertEqual(introduction.citation_refs, ("cite:introduction-1",))
        self.assertEqual(revised.originality_tag, "high")

        by_id = {section.id: section for section in revised.sections}
        self.assertEqual(by_id["method"].title, "Method")
        self.assertEqual(by_id["method"].body, METHOD_EDIT)
        self.assertEqual(by_id["related-work"].title, "Related Work")
        self.assertEqual(by_id["related-work"].body, RELATED_EDIT)
        self.assertEqual(len(revised.sections), 3)

        self.assertEqual(paper.sections[0].body, "Original body.")
        self.assertEqual(paper.sections[0].figure_refs, ())
        self.assertEqual(paper.originality_tag, "medium")

    def test_reviser_rejects_unknown_section_and_invalid_novelty(self) -> None:
        paper = Paper(
            "A Paper",
            "An abstract.",
            (Section("introduction", "Introduction", body="Body."),),
        )
        reviser = DeterministicReviser()
        with self.assertRaisesRegex(RevisionError, "unknown section"):
            reviser.revise(
                paper,
                (Suggestion("clarity", "Ghost", CLARITY_EDIT),),
            )
        with self.assertRaisesRegex(RevisionError, "metadata:originality_tag"):
            reviser.revise(
                paper,
                (Suggestion("novelty", "metadata:title", "high"),),
            )
        with self.assertRaisesRegex(RevisionError, "unknown originality tag"):
            reviser.revise(
                paper,
                (Suggestion("novelty", "metadata:originality_tag", "genius"),),
            )


class ScoringTests(unittest.TestCase):
    def test_deterministic_scores_track_structural_signals(self) -> None:
        short_body = " ".join(["word"] * 24)
        sparse = Paper(
            "Sparse",
            "Abstract.",
            (
                Section("introduction", "Introduction", body=short_body),
                Section("results", "Results", body=short_body),
                Section("discussion", "Discussion", body=short_body),
            ),
        )
        sparse_scores = DeterministicCritic().critique(sparse, 1).scores
        self.assertEqual(
            dict(sparse_scores),
            {
                "clarity": 2.0,
                "novelty": 5.0,
                "evidence": 0.0,
                "methodology": 0.0,
                "related_work": 0.0,
            },
        )

        long_body = " ".join(["evidence"] * 120)
        refs = (("fig:one",), ("cite:one",))
        complete = Paper(
            "Complete",
            "Abstract.",
            (
                Section(
                    "introduction",
                    "Introduction",
                    body=long_body,
                    figure_refs=refs[0],
                    citation_refs=refs[1],
                ),
                Section(
                    "method",
                    "Method",
                    body=long_body,
                    figure_refs=refs[0],
                    citation_refs=refs[1],
                ),
                Section(
                    "related-work",
                    "Related Work",
                    body=long_body,
                    figure_refs=refs[0],
                    citation_refs=refs[1],
                ),
            ),
            originality_tag="high",
        )
        complete_scores = DeterministicCritic().critique(complete, 1).scores
        for dimension in DIMENSIONS:
            self.assertEqual(complete_scores[dimension], 10.0)


class LoopTests(unittest.TestCase):
    def test_round_one_improves_every_dimension(self) -> None:
        critic, reviser = make_deterministic_critic_pair()
        result = CriticLoop(
            critic,
            reviser,
            target_score=10.0,
            max_rounds=2,
        ).run(build_demo_paper())

        self.assertEqual(result.verdict, "budget")
        self.assertEqual(result.rounds, 2)
        first, second = result.trace
        for dimension in DIMENSIONS:
            self.assertGreaterEqual(
                second.scores[dimension],
                first.scores[dimension],
                dimension,
            )
        self.assertGreater(second.mean_score, first.mean_score)

    def test_demo_converges_to_target_and_creates_missing_sections(self) -> None:
        critic, reviser = make_deterministic_critic_pair()
        result = CriticLoop(critic, reviser).run(build_demo_paper())

        self.assertEqual(result.verdict, "target")
        self.assertEqual(result.rounds, 3)
        self.assertEqual(
            [event.verdict for event in result.trace],
            ["continue", "continue", "target"],
        )
        self.assertTrue(
            all(result.final_scores[dimension] == 10.0 for dimension in DIMENSIONS)
        )
        self.assertEqual(result.trace[-1].suggestion_count, 0)
        self.assertEqual(len(result.draft.sections), 5)
        self.assertEqual(result.draft.originality_tag, "high")
        for section in result.draft.sections:
            self.assertEqual(len(section.figure_refs), 1)
            self.assertEqual(len(section.citation_refs), 1)

    def test_plateau_after_two_flat_rounds(self) -> None:
        result = CriticLoop(
            ConstantCritic(_scores(5.0)),
            NoOpReviser(),
            max_rounds=5,
        ).run(build_demo_paper())

        self.assertEqual(result.verdict, "plateau")
        self.assertEqual(result.rounds, 3)
        self.assertEqual(
            [event.verdict for event in result.trace],
            ["continue", "continue", "plateau"],
        )
        self.assertEqual(
            [event.improvement for event in result.trace],
            [None, 0.0, 0.0],
        )
        for event in result.trace:
            self.assertEqual(event.mean_score, 5.0)

    def test_budget_when_flat_scores_and_plateau_disabled(self) -> None:
        result = CriticLoop(
            ConstantCritic(_scores(5.0)),
            NoOpReviser(),
            plateau_epsilon=0.0,
            max_rounds=5,
        ).run(build_demo_paper())

        self.assertEqual(result.verdict, "budget")
        self.assertEqual(result.rounds, 5)
        self.assertEqual(
            [event.verdict for event in result.trace],
            ["continue", "continue", "continue", "continue", "budget"],
        )
        for event in result.trace:
            self.assertEqual(event.mean_score, 5.0)

    def test_target_beats_plateau_when_both_fire(self) -> None:
        critic = ScriptedCritic([_scores(4.0), _scores(4.05), _scores(8.0)])
        result = CriticLoop(
            critic,
            NoOpReviser(),
            target_score=8.0,
            plateau_epsilon=9.0,
            max_rounds=3,
        ).run(build_demo_paper())

        self.assertEqual(result.verdict, "target")
        self.assertEqual(result.rounds, 3)
        round_two = result.trace[1].improvement
        round_three = result.trace[2].improvement
        assert round_two is not None
        assert round_three is not None
        self.assertLess(round_two, 9.0)
        self.assertLess(round_three, 9.0)

    def test_target_beats_budget_on_final_round(self) -> None:
        critic = ScriptedCritic([_scores(4.0), _scores(8.0)])
        result = CriticLoop(
            critic,
            NoOpReviser(),
            target_score=8.0,
            max_rounds=2,
        ).run(build_demo_paper())

        self.assertEqual(result.verdict, "target")
        self.assertEqual(result.rounds, 2)

    def test_trace_preserves_dimension_regressions(self) -> None:
        second_scores = _scores(6.0)
        second_scores["clarity"] = 9.0
        second_scores["evidence"] = 5.0
        critic = ScriptedCritic([_scores(6.0), second_scores])
        result = CriticLoop(
            critic,
            NoOpReviser(),
            max_rounds=2,
        ).run(build_demo_paper())

        self.assertEqual(result.verdict, "budget")
        self.assertGreater(
            result.trace[1].mean_score,
            result.trace[0].mean_score,
        )
        self.assertLess(
            result.trace[1].scores["evidence"],
            result.trace[0].scores["evidence"],
        )
        self.assertEqual(result.trace[1].scores["clarity"], 9.0)

    def test_trace_shape_and_result_properties(self) -> None:
        critic, reviser = make_deterministic_critic_pair()
        result = CriticLoop(critic, reviser).run(build_demo_paper())

        for index, event in enumerate(result.trace, start=1):
            self.assertEqual(event.round, index)
            self.assertEqual(set(event.scores), set(DIMENSIONS))
            for dimension in DIMENSIONS:
                self.assertGreaterEqual(event.scores[dimension], 0.0)
                self.assertLessEqual(event.scores[dimension], 10.0)
            self.assertGreaterEqual(event.suggestion_count, 0)
            self.assertIn(event.verdict, TRACE_VERDICTS)
        self.assertEqual(result.rounds, len(result.trace))
        self.assertEqual(dict(result.final_scores), dict(result.trace[-1].scores))
        self.assertIn(result.verdict, FINAL_VERDICTS)
        self.assertTrue(result.converged)


class HardeningTests(unittest.TestCase):
    def test_config_rejects_non_numeric_and_bool_values(self) -> None:
        critic = ConstantCritic(_scores(5.0))
        reviser = NoOpReviser()
        bad_specs: list[dict[str, Any]] = [
            {"target_score": "8"},
            {"target_score": None},
            {"target_score": True},
            {"target_score": float("nan")},
            {"plateau_epsilon": "0.1"},
            {"plateau_epsilon": False},
            {"plateau_epsilon": float("inf")},
            {"max_rounds": 1.5},
            {"max_rounds": True},
            {"max_rounds": 0},
        ]
        for spec in bad_specs:
            with self.subTest(**{k: repr(v) for k, v in spec.items()}):
                with self.assertRaises(CriticLoopError):
                    CriticLoop(critic, reviser, **cast(Any, spec))

    def test_critique_round_rejects_nan_float_and_bool(self) -> None:
        for value in (float("nan"), 1.5, True, 0):
            with self.subTest(round=value):
                with self.assertRaises(CritiqueError):
                    Critique(_scores(5.0), (), cast(Any, value), "bad round")

    def test_duplicate_or_empty_section_ids_raise_typed_errors(self) -> None:
        duplicate = Paper(
            "Title",
            "Abstract",
            (
                Section("same", "First", body="One."),
                Section("same", "Second", body="Two."),
            ),
        )
        with self.assertRaisesRegex(CritiqueError, "duplicate section id"):
            DeterministicCritic().critique(duplicate, 1)
        with self.assertRaisesRegex(CriticLoopError, "duplicate section id"):
            CriticLoop(DeterministicCritic(), DeterministicReviser()).run(duplicate)
        with self.assertRaisesRegex(RevisionError, "duplicate section id"):
            DeterministicReviser().revise(
                duplicate,
                (Suggestion("clarity", "same", CLARITY_EDIT),),
            )
        empty = Paper("Title", "Abstract", (Section("  ", "Blank", body="Text."),))
        with self.assertRaisesRegex(CritiqueError, "section id"):
            DeterministicCritic().critique(empty, 1)

    def test_critic_and_reviser_resolve_section_id_before_title(self) -> None:
        paper = Paper(
            "Title",
            "Abstract",
            (Section("Related Work", "Background", body="Short."),),
        )
        critique = DeterministicCritic().critique(paper, 1)
        self.assertGreater(critique.scores["related_work"], 0.0)
        related = [
            suggestion
            for suggestion in critique.suggestions
            if suggestion.dimension == "related_work"
        ]
        self.assertTrue(related)
        self.assertEqual(related[0].target, "Related Work")
        revised = DeterministicReviser().revise(paper, related)
        self.assertEqual(len(revised.sections), 1)
        self.assertEqual(revised.sections[0].id, "Related Work")
        self.assertIn(RELATED_EDIT, revised.sections[0].body)

    def test_empty_draft_raises_critique_error(self) -> None:
        with self.assertRaisesRegex(CritiqueError, "at least one section"):
            DeterministicCritic().critique(Paper("Title", "Abstract", ()), 1)

    def test_raw_improvement_drives_plateau_and_trace_json(self) -> None:
        critic = ScriptedCritic(
            [_scores(5.0), _scores(5.0996), _scores(5.1992)]
        )
        loop = CriticLoop(
            critic,
            NoOpReviser(),
            plateau_epsilon=0.1,
            max_rounds=3,
        )
        result = loop.run(build_demo_paper())
        expected = 5.0996 - 5.0
        self.assertEqual(result.verdict, "plateau")
        self.assertEqual(result.trace[1].improvement, expected)
        self.assertNotEqual(result.trace[1].improvement, round(expected, 3))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.json"
            payload: dict[str, object] = {
                "trace": [
                    {
                        "round": event.round,
                        "improvement": event.improvement,
                    }
                    for event in result.trace
                ]
            }
            write_json(path, payload)
            loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["trace"][1]["improvement"], expected)

    def test_interrupted_atomic_write_leaves_previous_target(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "trace.json"
            target.write_text("previous\n", encoding="utf-8")
            with mock.patch(
                "code.main.os.replace", side_effect=OSError("swap failed")
            ):
                with self.assertRaisesRegex(OSError, "swap failed"):
                    write_json(target, {"verdict": "new"})
            self.assertEqual(target.read_text(encoding="utf-8"), "previous\n")
            self.assertEqual([entry.name for entry in root.iterdir()], ["trace.json"])


class CliTests(unittest.TestCase):
    def test_cli_payload_is_deterministic_and_round_trips(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_output = root / "one"
            second_output = root / "two"
            first_stdout = io.StringIO()
            second_stdout = io.StringIO()

            with contextlib.redirect_stdout(first_stdout):
                self.assertEqual(main(["--output", str(first_output)]), 0)
            with contextlib.redirect_stdout(second_stdout):
                self.assertEqual(main(["--output", str(second_output)]), 0)

            self.assertEqual(first_stdout.getvalue(), second_stdout.getvalue())
            for name in ("trace.json", "final-draft.json"):
                self.assertEqual(
                    (first_output / name).read_bytes(),
                    (second_output / name).read_bytes(),
                )

            trace_payload = json.loads(
                (first_output / "trace.json").read_text(encoding="utf-8")
            )
            draft_payload = json.loads(
                (first_output / "final-draft.json").read_text(encoding="utf-8")
            )
            self.assertIsInstance(trace_payload, dict)
            self.assertIsInstance(draft_payload, dict)
            assert isinstance(trace_payload, dict)
            assert isinstance(draft_payload, dict)
            self.assertEqual(trace_payload["verdict"], "target")
            self.assertEqual(trace_payload["rounds"], 3)
            self.assertEqual(len(draft_payload["sections"]), 5)


if __name__ == "__main__":
    unittest.main()
