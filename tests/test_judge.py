"""Tests of property results, cache, consensus and registry. No provider is asked."""

import asyncio
import threading
from dataclasses import replace

import pytest

from llm_judge import (
    CategoryDefinition,
    CategoryRegistry,
    CharacteristicProperty,
    ConsensusJudge,
    ConsensusMode,
    EvaluationError,
    EvaluationRubric,
    Example,
    Judge,
    JudgeProvider,
    MockConfig,
    Placeholder,
    PropertyType,
    ProviderResult,
    Range,
)
from llm_judge.providers.base import call_in_thread
from llm_judge.utils.cost_tracker import CostTracker


class Fixed(JudgeProvider):
    """Gives the same verdict every time, and counts how often it was asked."""

    def __init__(self, match=True, scores=None, cost=None, error=None):
        super().__init__(f"fixed-{match}")
        self.match, self.scores, self.cost, self.error = match, scores or {}, cost, error
        self.asked = 0

    async def evaluate(self, content, category, examples=None):
        self.asked += 1
        if self.error:
            raise self.error
        await asyncio.sleep(0.01)
        usage = {"input_tokens": 90, "output_tokens": 10, "total_cost": self.cost}
        return ProviderResult(
            self.match,
            0.9,
            self.scores,
            "",
            "",
            self.model,
            cost=self.cost or 0.0,
            metadata={"usage": usage} if self.cost else {},
            provider="fixed",
        )

    async def batch_evaluate(self, contents, category):
        raise NotImplementedError


def make_property(name, function, threshold, definition="A definition"):
    return CharacteristicProperty(
        name=name,
        property_type=PropertyType.NECESSARY,
        formal_definition=definition,
        measurement_function=function,
        threshold=threshold,
        weight=2.0,
    )


def make_category(**changes):
    settings = {
        "name": "short_text",
        "description": "A short text",
        "characteristic_properties": [
            make_property("words", lambda c: len(c.split()), Range(min=2, max=4)),
            make_property("polite", Placeholder(0.5), 0.7),
            make_property("ratio", lambda c: 1 / c.count("!"), 0.1),
        ],
    }
    return CategoryDefinition(**{**settings, **changes})


def judges(scores):
    """A single judge, and two judges whose average scores are the same."""
    pair = [
        Fixed(scores={name: value + 0.05 for name, value in scores.items()}),
        Fixed(scores={name: value - 0.05 for name, value in scores.items()}),
    ]
    return [Judge(provider=Fixed(scores=scores)), Judge(provider=pair)]


@pytest.mark.parametrize("kind", [0, 1], ids=["single", "consensus"])
async def test_a_measured_property_is_decided_by_its_own_threshold(kind):
    judge = judges({"words": 0.9})[kind]
    result = await judge.evaluate("One two three four five", make_category())
    words = result.property_scores["words"]
    assert "words" in result.failed_properties
    assert (words.value, words.raw_score, words.weight) == (5, 0.0, 2.0)
    assert words.model_score == pytest.approx(0.9)

    judge = judges({"words": 0.1})[kind]
    result = await judge.evaluate("One two three", make_category())
    assert "words" in result.passed_properties
    assert result.property_scores["words"].model_score == pytest.approx(0.1)


@pytest.mark.parametrize("kind", [0, 1], ids=["single", "consensus"])
@pytest.mark.parametrize("name", ["polite", "ratio"])
async def test_the_model_decides_where_nothing_was_measured(name, kind):
    # "polite" has a placeholder. "ratio" divides by zero for a text without "!".
    for score, expected in [(0.8, True), (0.2, False)]:
        result = await judges({name: score})[kind].evaluate("One two", make_category())
        assert (name in result.passed_properties) is expected
        assert (name in result.failed_properties) is not expected


@pytest.mark.parametrize("cache_enabled", [True, False])
async def test_a_property_without_a_function_is_left_to_the_model(cache_enabled):
    category = make_category(
        characteristic_properties=[make_property("tone", None, 0.7)]
    )
    for score, expected in [(0.8, ["tone"]), (0.2, [])]:
        judge = Judge(Fixed(scores={"tone": score}), cache_enabled=cache_enabled)
        assert (await judge.evaluate("Hi", category)).passed_properties == expected


@pytest.mark.parametrize(
    "category,names",
    [
        ("academic_writing", ["formality_score"]),
        ("technical_documentation", ["technical_terms"]),
        ("safe_content", ["toxicity_score", "pii_present"]),
    ],
)
async def test_the_model_decides_the_built_in_placeholders(category, names):
    for score in (0.8, 0.2):
        judge = Judge(provider=Fixed(scores=dict.fromkeys(names, score)))
        result = await judge.evaluate("One two", CategoryRegistry().get(category))
        assert set(names) <= set(
            result.passed_properties if score > 0.5 else result.failed_properties
        )


async def test_a_property_without_a_model_score_says_so():
    result = await Judge(provider=Fixed()).evaluate("One two", make_category())
    assert result.property_scores["words"].model_score is None
    assert "words" in result.passed_properties


async def test_loaded_category_is_decided_by_the_model(tmp_path):
    path = tmp_path / "categories.yaml"
    path.write_text(
        "legal:\n  properties:\n    - {name: terms, definition: x, threshold: 5}\n"
    )
    legal = CategoryRegistry.load(str(path)).get("legal")
    result = await Judge(provider=Fixed(scores={"terms": 0.9})).evaluate("Text", legal)
    assert result.passed_properties == ["terms"]


def test_saved_registry_can_be_loaded(tmp_path):
    path = tmp_path / "categories.yaml"
    saved = CategoryRegistry()
    saved.register(
        make_category(positive_examples=[Example("Hi there", "short_text")])
    )
    saved.save_to_yaml(path)
    loaded = CategoryRegistry.load(str(path))

    assert set(loaded.list_categories()) == set(saved.list_categories())
    for name in saved.list_categories():
        assert loaded._category_to_dict(loaded.get(name)) == saved._category_to_dict(
            saved.get(name)
        )
    assert loaded.get("safe_content").evaluation_rubric is None
    assert loaded.get("academic_writing").evaluation_rubric is not None


CHANGES = {
    "description": {"description": "A text of a few words"},
    "definition": {
        "characteristic_properties": [
            make_property("words", lambda c: 3, 1, definition="Another definition")
        ]
    },
    "threshold": {
        "characteristic_properties": [
            replace(prop, threshold=0.6) if prop.name == "polite" else prop
            for prop in make_category().characteristic_properties
        ]
    },
    "measurement": {
        "characteristic_properties": [
            replace(prop, measurement_function=lambda c: 99)
            if prop.name == "words"
            else prop
            for prop in make_category().characteristic_properties
        ]
    },
    "example": {"negative_examples": [Example("Hi", "short_text")]},
    "rubric": {"evaluation_rubric": EvaluationRubric("r", "", {"clarity": 1.0})},
}


@pytest.mark.parametrize("change", CHANGES)
async def test_a_changed_category_is_judged_again(change):
    judge = Judge(provider=Fixed())
    await judge.evaluate("One two", make_category())
    changed = make_category(**CHANGES[change])
    result = await judge.evaluate("One two", changed)
    assert judge.providers.asked == 2
    assert await judge.evaluate("One two", changed) is result


async def test_a_category_changed_in_place_is_judged_again():
    judge, category = Judge(provider=Fixed()), make_category()
    await judge.evaluate("One two", category)
    category.add_positive_example(Example("Hi there", "short_text"))
    await judge.evaluate("One two", category)
    assert judge.providers.asked == 2


async def test_deterministic_mock_provider_sees_a_changed_category():
    judge = Judge(provider="mock", config=MockConfig(0.0, deterministic=True))
    for threshold, expected in [(1, True), (99, False)]:
        words = make_property("words", lambda c: len(c.split()), threshold)
        category = make_category(characteristic_properties=[words])
        result = await judge.evaluate("One two", category)
        assert result.matches_category is expected


async def test_the_same_category_built_again_is_not_judged_again():
    judge = Judge(provider=Fixed())
    for _ in range(3):
        await judge.evaluate("One two", make_category())
        await judge.evaluate("One two", CategoryRegistry().get("academic_writing"))
    assert judge.providers.asked == 2


async def test_measurement_functions_that_differ_only_in_what_they_hold():
    def at_least(number):
        return lambda c: len(c.split()) >= number

    def with_default(number):
        return lambda c, least=number: len(c.split()) >= least

    def with_keyword(number):
        return lambda c, *, least=number: len(c.split()) >= least

    class Counter:  # Equal to every other, and without a hash
        def __init__(self, result):
            self.result = result

        def __eq__(self, other):
            return True

        def __call__(self, content):
            return self.result

        def count(self, content):
            return self.result

    judge = Judge(provider=Fixed())
    functions = [at_least(1), at_least(9), Counter(True), Counter(False)]
    functions += [with_default(1), with_default(9), with_keyword(1), with_keyword(9)]
    functions += [Counter(True).count, Counter(False).count]
    for function in functions:
        properties = [make_property("words", function, True)]
        category = make_category(characteristic_properties=properties)
        result = await judge.evaluate("One two", category)
        assert result.passed_properties == (["words"] if function("One two") else [])
    assert judge.providers.asked == 10


@pytest.mark.parametrize("consensus", [False, True])
async def test_equal_texts_at_the_same_time_are_judged_once(consensus):
    providers = [Fixed(cost=0.5), Fixed(cost=0.5)]
    judge = Judge(provider=providers if consensus else providers[0])
    texts = ["same", "same", "other", "same"]
    results = await asyncio.gather(
        *[judge.evaluate(text, make_category()) for text in texts]
    )
    assert results[0] is results[1] is results[3] is not results[2]
    assert providers[0].asked == 2
    assert judge.get_cost_summary()["total_cost"] == (2.0 if consensus else 1.0)
    assert judge.get_cache_stats() == {"size": 2, "hits": 2, "misses": 2}


async def test_equal_texts_are_each_judged_when_the_cache_is_not_used():
    judge = Judge(provider=Fixed())
    await asyncio.gather(
        *[judge.evaluate("same", make_category(), use_cache=False) for _ in range(3)]
    )
    assert judge.providers.asked == 3


async def test_an_equal_text_is_judged_after_the_first_one_failed():
    judge = Judge(provider=Fixed(error=EvaluationError("no verdict", "fixed", "x")))
    calls = [judge.evaluate("same", make_category()) for _ in range(3)]
    results = await asyncio.gather(*calls, return_exceptions=True)
    assert [type(result) for result in results] == [EvaluationError] * 3
    assert judge.providers.asked == 3


async def test_an_equal_text_is_judged_after_the_first_one_was_cancelled():
    judge = Judge(provider=Fixed())
    first, second, third = [
        asyncio.ensure_future(judge.evaluate("same", make_category())) for _ in range(3)
    ]
    await asyncio.sleep(0)  # The first asks, the others wait for it
    first.cancel()
    assert await second is await third
    assert first.cancelled() and judge.providers.asked == 2


def test_threads_with_their_own_event_loops_can_share_a_judge():
    start = threading.Barrier(2, timeout=5)

    class Meeting(Fixed):
        async def evaluate(self, content, category, examples=None):
            start.wait()  # Both threads judge the same text at the same time
            return await super().evaluate(content, category, examples)

    judge, results = Judge(provider=Meeting()), []

    def run():
        results.append(asyncio.run(judge.evaluate("same", make_category())))

    threads = [threading.Thread(target=run, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert [result.matches_category for result in results] == [True, True]


async def test_a_cancelled_call_ends_without_an_error_in_its_thread(monkeypatch):
    errors, answer, before = [], threading.Event(), set(threading.enumerate())
    monkeypatch.setattr(threading, "excepthook", errors.append)
    call = asyncio.ensure_future(call_in_thread(answer.wait, timeout=5))
    await asyncio.sleep(0)
    [thread] = set(threading.enumerate()) - before
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    answer.set()
    thread.join()
    assert errors == []


async def test_consensus_costs_are_recorded():
    judge = Judge(provider=[Fixed(True, cost=0.5), Fixed(False, cost=0.25)])
    result = await judge.evaluate("One two", make_category())
    await judge.evaluate("One two", make_category())  # From the cache

    summary = judge.get_cost_summary()
    assert summary["total_cost"] == result.evaluation_cost == 0.75
    assert summary["total_evaluations"] == 2
    assert summary["by_model"]["fixed-True"]["cost"] == 0.5
    assert summary["by_model"]["fixed-False"]["cost"] == 0.25


async def test_consensus_records_the_judges_that_were_paid_before_it_raises():
    failure = EvaluationError("no verdict", "fixed", "x")
    judge = Judge(provider=[Fixed(error=failure), Fixed(cost=0.25)])
    with pytest.raises(EvaluationError, match="no verdict"):
        await judge.evaluate("One two", make_category())
    assert judge.get_cost_summary()["total_cost"] == 0.25


async def test_consensus_judge_can_track_costs_itself():
    tracker = CostTracker()
    judge = ConsensusJudge([Fixed(cost=0.5)], cost_tracker=tracker)
    await judge.evaluate("One two", make_category())
    assert tracker.get_session_summary()["total_cost"] == 0.5


async def test_weights_reach_the_consensus():
    weighted = {"consensus_mode": ConsensusMode.WEIGHTED, "weights": [3.0, 1.0]}
    scores = {"polite": 0.8}, {"polite": 0.4}
    judge = Judge(provider=[Fixed(True, scores[0]), Fixed(False, scores[1])], **weighted)
    result = await judge.evaluate("One two", make_category())
    assert result.membership_score == 0.75
    assert result.property_scores["polite"].model_score == pytest.approx(0.7)
    assert result.metadata["provider_scores"] == {"polite": pytest.approx(0.7)}


@pytest.mark.parametrize("weights", [[1.0], [], [1.0, 0.0], [1.0, -1.0]])
def test_unusable_weights_raise(weights):
    with pytest.raises(ValueError, match="(?i)weights"):
        Judge(
            provider=[Fixed(), Fixed()],
            consensus_mode=ConsensusMode.WEIGHTED,
            weights=weights,
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"weights": [1.0, 2.0]},
        {"weights": [1.0, 2.0], "consensus_mode": ConsensusMode.MAJORITY},
        {"weight": [1.0, 2.0]},
        {"model": "gpt-6-luna"},
        {"temperature": 0.2},
    ],
)
def test_settings_that_would_have_no_effect_raise(settings):
    name = list(settings)[0]
    with pytest.raises(TypeError, match=name):
        Judge(provider=[Fixed(), Fixed()], **settings)
    with pytest.raises(TypeError, match=name):
        Judge(provider=Fixed(), **settings)


async def test_consensus_asks_all_judges_at_the_same_time(fake_api):
    pytest.importorskip("google.genai")
    from llm_judge.providers.anthropic import AnthropicProvider
    from llm_judge.providers.gemini import GeminiProvider
    from llm_judge.providers.openai import OpenAIProvider

    fake_api.gate = threading.Barrier(3, timeout=5)
    judge = Judge(provider=[AnthropicProvider(), GeminiProvider(), OpenAIProvider()])
    result = await judge.evaluate("One two", make_category())
    assert result.metadata["positive_votes"] == 3
    summary = judge.get_cost_summary()
    assert set(summary["by_provider"]) == {"anthropic", "gemini", "openai"}
    assert summary["total_cost"] == pytest.approx(result.evaluation_cost)
    judge.close()
