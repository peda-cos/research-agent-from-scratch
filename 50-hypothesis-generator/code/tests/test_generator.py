"""Behaviour tests for the deterministic hypothesis generator."""

from __future__ import annotations

import unittest
from typing import Any, cast

from code.main import (
    DEMO_PROMPT,
    MOCK_FALLBACK,
    GeneratorConfig,
    Hypothesis,
    HypothesisGenerator,
    HypothesisParseError,
    MockLLM,
    cosine_distance,
    demo,
    embed,
    nearest_novelty,
    parse_response,
    passes_novelty,
    rank_score,
    sort_queue,
    specificity_score,
    testability_score,
)


def make_response(
    claim: str,
    variables: str = "alpha, beta, gamma",
    metric: str = "outcome_rate",
    baseline: str | None = "baseline-2024",
) -> str:
    lines = [f"CLAIM: {claim}", f"VARIABLES: {variables}", f"METRIC: {metric}"]
    if baseline is not None:
        lines.append(f"BASELINE: {baseline}")
    return "\n".join(lines)


def make_hypothesis(identifier: int, score: float) -> Hypothesis:
    return Hypothesis(
        id=identifier,
        text=f"Claim number {identifier}.",
        variables=["alpha", "beta"],
        metric="outcome_rate",
        baseline_ref="baseline-2024",
        draft_pass=identifier,
        temperature=0.2,
        novelty_score=0.5,
        rank_score=score,
    )


class RecordingLLM:
    """Test sampler that records calls and returns distinct valid drafts."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, float, int]] = []

    def sample(self, prompt: str, temperature: float, seed: int) -> str:
        self.calls.append((prompt, temperature, seed))
        number = len(self.calls)
        return make_response(
            f"Observation {number} isolates marker{number} under condition{number}.",
            f"factor{number}a, factor{number}b, factor{number}c",
            f"metric{number}",
            f"baseline{number}",
        )


class GeneratorConfigTests(unittest.TestCase):
    def test_schedule_spans_endpoints_evenly(self) -> None:
        schedule = GeneratorConfig().schedule()
        self.assertEqual(len(schedule), 6)
        self.assertAlmostEqual(schedule[0], 0.2, places=12)
        self.assertAlmostEqual(schedule[-1], 1.2, places=12)
        for left, right in zip(schedule, schedule[1:]):
            self.assertAlmostEqual(right - left, 0.2, places=12)

        self.assertEqual(GeneratorConfig(n_passes=1).schedule(), (0.2,))

    def test_invalid_config_rejected(self) -> None:
        invalid_settings = [
            {"n_passes": 0},
            {"t_min": -0.1},
            {"t_max": 0.1},
            {"t_max": float("inf")},
            {"novelty_threshold": 1.1},
            {"w_novelty": -0.1},
            {"w_novelty": 0.0, "w_specificity": 0.0, "w_testability": 0.0},
            {"specificity_target": 0},
            {"embedding_dimensions": 0},
        ]
        for settings in invalid_settings:
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    GeneratorConfig(**settings)


class ParserTests(unittest.TestCase):
    def test_parse_all_fields(self) -> None:
        draft = parse_response(
            "free text before the tags is ignored\n"
            "claim: Retrieval lowers unsupported claims.\n"
            "variables: retriever_type, corpus_size; retriever_type\n"
            "metric: unsupported_claim_rate\n"
            "baseline: paper-2024\n"
            "note: this line is ignored"
        )
        self.assertEqual(draft.text, "Retrieval lowers unsupported claims.")
        self.assertEqual(draft.variables, ["retriever_type", "corpus_size"])
        self.assertEqual(draft.metric, "unsupported_claim_rate")
        self.assertEqual(draft.baseline_ref, "paper-2024")

    def test_parse_optional_baseline(self) -> None:
        missing = parse_response(
            "CLAIM: A claim.\nVARIABLES: alpha, beta\nMETRIC: error_rate"
        )
        empty = parse_response(
            "CLAIM: A claim.\nVARIABLES: alpha, beta\nMETRIC: error_rate\nBASELINE:   "
        )
        self.assertIsNone(missing.baseline_ref)
        self.assertIsNone(empty.baseline_ref)

    def test_parse_missing_or_duplicate_tags(self) -> None:
        malformed = [
            "VARIABLES: alpha\nMETRIC: error_rate",
            "CLAIM:   \nVARIABLES: alpha\nMETRIC: error_rate",
            "CLAIM: A claim.\nMETRIC: error_rate",
            "CLAIM: A claim.\nVARIABLES: , ;\nMETRIC: error_rate",
            "CLAIM: A claim.\nVARIABLES: alpha",
            "CLAIM: A claim.\nVARIABLES: alpha\nMETRIC:   ",
            "CLAIM: A claim.\nVARIABLES: alpha\nMETRIC: error_rate\nMETRIC: other",
        ]
        for response in malformed:
            with self.subTest(response=response):
                with self.assertRaises(HypothesisParseError):
                    parse_response(response)


class EmbeddingTests(unittest.TestCase):
    def test_embedding_deterministic_and_unit_length(self) -> None:
        text = "Retrieval augmentation lowers unsupported claims."
        first = embed(text)
        second = embed(text)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 256)
        self.assertAlmostEqual(sum(value * value for value in first), 1.0, places=12)
        self.assertEqual(embed(""), tuple(0.0 for _ in range(256)))

    def test_cosine_distance_bounds(self) -> None:
        left = embed("zebra quantum volcano telescope")
        right = embed("pastry violin glacier compass")
        self.assertAlmostEqual(cosine_distance(left, left), 0.0, places=12)
        self.assertGreater(cosine_distance(left, right), 0.75)
        self.assertGreaterEqual(cosine_distance(left, right), 0.0)
        self.assertLessEqual(cosine_distance(left, right), 1.0)
        self.assertEqual(cosine_distance(left, embed("")), 1.0)
        with self.assertRaises(ValueError):
            cosine_distance((1.0, 0.0), (1.0,))

    def test_novelty_filter_is_strict(self) -> None:
        vector = embed("zebra quantum volcano telescope")
        self.assertFalse(passes_novelty(0.25, 0.25))
        self.assertTrue(passes_novelty(0.2501, 0.25))
        self.assertEqual(nearest_novelty(vector, []), 1.0)
        self.assertEqual(nearest_novelty(vector, [vector]), 0.0)


class MockLLMTests(unittest.TestCase):
    def test_mock_llm_bucket_seed_and_fallback(self) -> None:
        signature = MockLLM.prompt_signature("Prompt one")
        table = {
            (signature, 0): ("alpha response", "beta response"),
            (signature, 1): "gamma response",
        }
        llm = MockLLM(table)

        self.assertEqual(llm.sample("Prompt one", 0.2, 0), "alpha response")
        self.assertEqual(llm.sample("Prompt one", 0.2, 1), "beta response")
        self.assertEqual(llm.sample("Prompt one", 0.2, 0), "alpha response")
        self.assertEqual(llm.sample("  PROMPT   ONE ", 0.2, 0), "alpha response")
        self.assertEqual(llm.sample("Prompt one", 0.4, 0), "gamma response")

        self.assertEqual(llm.sample("unknown prompt", 0.2, 0), MOCK_FALLBACK)
        self.assertEqual(llm.sample("Prompt one", 0.19, 0), "Prompt one")
        self.assertIn("OFF-TOPIC", llm.sample("Prompt one", 1.21, 0))

        with self.assertRaises(HypothesisParseError):
            parse_response(llm.sample("unknown prompt", 0.2, 0))
        with self.assertRaises(HypothesisParseError):
            parse_response(llm.sample("Prompt one", 1.21, 0))


class GeneratorTests(unittest.TestCase):
    def test_duplicate_draft_rejected(self) -> None:
        prompt = "Does retrieval lower unsupported claims?"
        response = make_response("Retrieval lowers unsupported claims.")
        signature = MockLLM.prompt_signature(prompt)
        llm = MockLLM({(signature, 0): (response,), (signature, 5): (response,)})
        generator = HypothesisGenerator(
            config=GeneratorConfig(n_passes=2),
            llm=llm,
            seed=0,
        )

        queue = generator.run(prompt)
        report = generator.last_report

        self.assertEqual(len(queue), 1)
        self.assertIsNotNone(report)
        assert report is not None
        self.assertEqual(report.drafts, 2)
        self.assertEqual(report.parsed, 2)
        self.assertEqual(report.parse_failures, 0)
        self.assertEqual(report.duplicates_rejected, 1)
        self.assertEqual(report.accepted, 1)
        self.assertEqual(queue[0].novelty_score, 1.0)
        self.assertEqual(report.parsed, report.accepted + report.duplicates_rejected)
        self.assertEqual(report.drafts, report.parsed + report.parse_failures)

    def test_parse_failure_is_skipped(self) -> None:
        generator = HypothesisGenerator(
            config=GeneratorConfig(n_passes=2),
            llm=MockLLM({}),
            seed=0,
        )
        queue = generator.run("unscripted prompt")
        report = generator.last_report

        self.assertEqual(queue, [])
        self.assertIsNotNone(report)
        assert report is not None
        self.assertEqual(report.drafts, 2)
        self.assertEqual(report.parsed, 0)
        self.assertEqual(report.parse_failures, 2)
        self.assertEqual(report.duplicates_rejected, 0)
        self.assertEqual(report.accepted, 0)

    def test_temperature_ramp_and_metadata(self) -> None:
        llm = RecordingLLM()
        config = GeneratorConfig(n_passes=3, novelty_threshold=0.0)
        generator = HypothesisGenerator(config=config, llm=llm, seed=11)
        queue = generator.run("A deterministic prompt")

        self.assertEqual([call[1] for call in llm.calls], list(config.schedule()))
        self.assertTrue(all(call[2] == 11 for call in llm.calls))
        self.assertTrue(all(call[0] == "A deterministic prompt" for call in llm.calls))

        by_pass = {hypothesis.draft_pass: hypothesis for hypothesis in queue}
        self.assertEqual(set(by_pass), {1, 2, 3})
        self.assertEqual({hypothesis.id for hypothesis in queue}, {1, 2, 3})
        self.assertEqual(by_pass[1].novelty_score, 1.0)
        for pass_index, hypothesis in by_pass.items():
            self.assertEqual(hypothesis.temperature, config.schedule()[pass_index - 1])

    def test_rank_score_components(self) -> None:
        self.assertEqual(specificity_score([], 3), 0.0)
        self.assertAlmostEqual(specificity_score(["alpha", "beta"], 3), 2 / 3)
        self.assertEqual(specificity_score(["alpha", "beta", "gamma", "delta"], 3), 1.0)
        self.assertAlmostEqual(specificity_score(["alpha", "alpha", "beta"], 3), 2 / 3)
        with self.assertRaises(ValueError):
            specificity_score(["alpha"], 0)

        self.assertEqual(testability_score("error_rate", "paper-2024"), 1.0)
        self.assertEqual(testability_score("error_rate", None), 0.5)
        self.assertEqual(testability_score("", "paper-2024"), 0.0)

        config = GeneratorConfig()
        expected = 0.4 * 0.8 + 0.3 * (2 / 3) + 0.3 * 1.0
        self.assertAlmostEqual(rank_score(0.8, 2 / 3, 1.0, config), expected)

        novelty_only = GeneratorConfig(
            w_novelty=1.0,
            w_specificity=0.0,
            w_testability=0.0,
        )
        self.assertAlmostEqual(rank_score(0.8, 0.0, 0.0, novelty_only), 0.8)

    def test_sort_queue_tie_break(self) -> None:
        tied = [make_hypothesis(2, 0.8), make_hypothesis(1, 0.8)]
        self.assertEqual([item.id for item in sort_queue(tied)], [1, 2])

        ranked = [make_hypothesis(1, 0.5), make_hypothesis(2, 0.9)]
        self.assertEqual([item.id for item in sort_queue(ranked)], [2, 1])

        queue, _ = demo(seed=7)
        scores = [hypothesis.rank_score for hypothesis in queue]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_same_seed_reproduces_queue_and_new_seed_changes_it(self) -> None:
        first_queue, first_report = demo(seed=7)
        second_queue, second_report = demo(seed=7)
        self.assertEqual(first_queue, second_queue)
        self.assertEqual(first_report, second_report)
        self.assertEqual(first_report.accepted, 5)
        self.assertEqual(first_report.duplicates_rejected, 1)
        self.assertEqual(first_report.parse_failures, 0)

        third_queue, third_report = demo(seed=8)
        self.assertTrue(third_queue)
        self.assertNotEqual(
            [hypothesis.text for hypothesis in first_queue],
            [hypothesis.text for hypothesis in third_queue],
        )
        for report in (first_report, third_report):
            self.assertEqual(report.parsed, report.accepted + report.duplicates_rejected)
            self.assertEqual(report.drafts, report.parsed + report.parse_failures)

    def test_empty_seed_prompt_rejected(self) -> None:
        with self.assertRaises(ValueError):
            HypothesisGenerator().run("   \n")


class HardeningTests(unittest.TestCase):
    def test_identical_non_ascii_claims_are_deduplicated(self) -> None:
        response = make_response("Ação reduz erros em modelos pequenos.")

        class Scripted:
            def __init__(self) -> None:
                self.calls = 0

            def sample(self, prompt: str, temperature: float, seed: int) -> str:
                self.calls += 1
                return response

        llm = Scripted()
        config = GeneratorConfig(
            n_passes=2,
            t_min=0.2,
            t_max=0.4,
            novelty_threshold=0.25,
        )
        generator = HypothesisGenerator(config=config, llm=llm)
        queue = generator.run("prompt")
        report = generator.last_report
        assert report is not None
        self.assertEqual(len(queue), 1)
        self.assertEqual(report.parsed, 2)
        self.assertEqual(report.duplicates_rejected, 1)
        self.assertEqual(report.accepted, 1)

    def test_punctuation_only_claim_and_non_string_response_are_parse_failures(self) -> None:
        with self.assertRaises(HypothesisParseError):
            parse_response(make_response("!!! --- ..."))

        class NonStringLLM:
            def sample(self, prompt: str, temperature: float, seed: int) -> Any:
                return None

        generator = HypothesisGenerator(
            config=GeneratorConfig(n_passes=2),
            llm=cast(Any, NonStringLLM()),
        )
        queue = generator.run("prompt")
        report = generator.last_report
        assert report is not None
        self.assertEqual(queue, [])
        self.assertEqual(report.parse_failures, 2)
        self.assertEqual(report.parsed, 0)

    def test_provider_exception_propagates(self) -> None:
        class RaisingLLM:
            def sample(self, prompt: str, temperature: float, seed: int) -> str:
                raise RuntimeError("provider down")

        generator = HypothesisGenerator(llm=RaisingLLM())
        with self.assertRaisesRegex(RuntimeError, "provider down"):
            generator.run("prompt")
        self.assertIsNone(generator.last_report)

    def test_bool_config_values_are_rejected(self) -> None:
        bad_settings: list[dict[str, Any]] = [
            {"n_passes": True},
            {"t_min": True},
            {"specificity_target": True},
            {"embedding_dimensions": True},
        ]
        for settings in bad_settings:
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    GeneratorConfig(**cast(Any, settings))
        with self.assertRaises(ValueError):
            embed("text", cast(Any, True))
        with self.assertRaises(ValueError):
            specificity_score(["a"], cast(Any, True))

    def test_failed_run_clears_previous_report(self) -> None:
        generator = HypothesisGenerator()
        queue = generator.run(DEMO_PROMPT)
        self.assertTrue(queue)
        self.assertIsNotNone(generator.last_report)
        with self.assertRaises(ValueError):
            generator.run("   ")
        self.assertIsNone(generator.last_report)

    def test_mock_llm_rejects_empty_or_whitespace_variants(self) -> None:
        for value in ("", "   ", ("valid", ""), ["   "], 42):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    MockLLM({("prompt", 0): cast(Any, value)})

    def test_falsy_config_and_llm_are_retained(self) -> None:
        class FalsyConfig:
            embedding_dimensions = 16
            novelty_threshold = 0.25
            specificity_target = 3
            w_novelty = 0.4
            w_specificity = 0.3
            w_testability = 0.3

            def __bool__(self) -> bool:
                return False

            def schedule(self) -> tuple[float, ...]:
                return (0.2,)

        class FalsyLLM:
            def __bool__(self) -> bool:
                return False

            def sample(self, prompt: str, temperature: float, seed: int) -> str:
                return make_response("Falsy sampler still produces a valid claim.")

        config = FalsyConfig()
        llm = FalsyLLM()
        generator = HypothesisGenerator(
            config=cast(Any, config),
            llm=cast(Any, llm),
        )
        self.assertIs(generator.config, config)
        self.assertIs(generator.llm, llm)
        queue = generator.run("prompt")
        self.assertEqual(len(queue), 1)

    def test_whitespace_only_testability_inputs_score_as_absent(self) -> None:
        self.assertEqual(testability_score("   ", "baseline-2024"), 0.0)
        self.assertEqual(testability_score("metric", "   "), 0.5)
        self.assertEqual(testability_score("   ", "   "), 0.0)


if __name__ == "__main__":
    unittest.main()
