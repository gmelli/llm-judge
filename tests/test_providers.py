"""Provider tests: real SDKs, local stand-in API."""

import asyncio
import inspect
import json
import pickle
import signal
import subprocess
import sys
import threading
import time
import warnings
from types import SimpleNamespace

import pytest

from llm_judge import (
    CategoryRegistry,
    ConsensusMode,
    EvaluationError,
    Judge,
    MockConfig,
    ProviderResult,
)
from llm_judge.providers.anthropic import AnthropicProvider
from llm_judge.providers.gemini import GeminiProvider
from llm_judge.providers.mock import MockProvider
from llm_judge.providers.openai import OpenAIProvider

pytest.importorskip("anthropic")
pytest.importorskip("openai")
pytest.importorskip("google.genai")

HOSTED = ["anthropic", "openai", "gemini"]


@pytest.fixture
def category():
    return CategoryRegistry().get("academic_writing")


@pytest.mark.parametrize("name", HOSTED)
async def test_default_settings_reach_a_verdict(name, fake_api, category):
    result = await Judge(provider=name).evaluate("Some text [1].", category)

    assert result.matches_category is True
    assert result.confidence == 0.9
    assert "Cites sources." in result.feedback
    assert result.evaluation_cost > 0


async def test_claude_is_never_sent_a_temperature(fake_api, category):
    with pytest.warns(UserWarning, match="temperature"):
        judge = Judge(provider="anthropic", temperature=0.1)
    await judge.evaluate("Some text.", category)

    assert "temperature" not in fake_api.requests[0]


async def test_openai_is_sent_a_temperature_only_when_asked(fake_api, category):
    await Judge(provider="openai").evaluate("Some text.", category)
    assert "temperature" not in fake_api.requests[0]

    # A model that does not accept the value says so; it is not a "no match".
    with pytest.raises(EvaluationError, match="temperature"):
        await Judge(provider="openai", temperature=0.1).evaluate("Text.", category)


@pytest.mark.parametrize("name", HOSTED)
async def test_retired_model_raises(name, fake_api, category):
    retired = {
        "anthropic": "claude-3-opus-20240229",
        "openai": "gpt-4",
        "gemini": "gemini-1.5-flash",
    }[name]

    with pytest.raises(EvaluationError, match="not found") as failure:
        await Judge(provider=name, model=retired).evaluate("Some text.", category)

    assert failure.value.provider == name
    assert failure.value.model == retired
    assert failure.value.__cause__ is not None


@pytest.mark.parametrize("name", HOSTED)
@pytest.mark.parametrize(
    "text",
    [
        "I cannot judge this.",
        '{"category_match": true, "confidence": 0.9',
        '{"confidence": 0.9}',
        '{"category_match": "maybe", "confidence": 0.9}',
        '{"category_match": true}',
        '{"category_match": true, "confidence": 95}',
        '{"category_match": true, "confidence": 0.9, "scores": {"a": null}}',
        '{"category_match": true, "confidence": 0.9, "scores": {"a": "high"}}',
        '{"category_match": true, "confidence": 0.9, "scores": {"a": 85}}',
        '{"category_match": true, "confidence": 0.9, "scores": {"a": true}}',
        '{"category_match": true, "confidence": 0.9, "scores": [0.8]}',
        "[]",
        "",
    ],
)
async def test_unusable_reply_raises(name, text, fake_api, category):
    fake_api.text = text
    with pytest.raises(EvaluationError):
        await Judge(provider=name).evaluate("Some text.", category)


@pytest.mark.parametrize(
    "name,reason",
    [
        ("anthropic", "refusal"),
        ("anthropic", "max_tokens"),
        ("openai", "length"),
        ("openai", "content_filter"),
        ("gemini", "MAX_TOKENS"),
        ("gemini", "SAFETY"),
    ],
)
async def test_reply_that_stopped_early_raises(name, reason, fake_api, category):
    fake_api.stop_reason = reason
    with pytest.raises(EvaluationError, match=f"stopped early: {reason.lower()}"):
        await Judge(provider=name).evaluate("Some text.", category)


async def test_failure_is_not_cached(fake_api, category):
    judge = Judge(provider="anthropic")
    fake_api.status = 400
    with pytest.raises(EvaluationError):
        await judge.evaluate("Some text.", category)

    fake_api.status = 200
    assert (await judge.evaluate("Some text.", category)).matches_category is True


async def test_claude_reply_may_wrap_the_json(fake_api, category):
    fake_api.text = "Here you go:\n```json\n" + fake_api.text + "\n```"
    result = await Judge(provider="anthropic").evaluate("Some text.", category)
    assert result.matches_category is True


async def test_consensus_does_not_count_a_failed_judge_as_a_vote(fake_api, category):
    judge = Judge(
        provider=[AnthropicProvider(), OpenAIProvider(model="gpt-4")],
        consensus_mode=ConsensusMode.MAJORITY,
    )
    with pytest.raises(EvaluationError, match="gpt-4"):
        await judge.evaluate("Some text.", category)


async def test_consensus_of_two_providers(fake_api, category):
    judge = Judge(provider=[AnthropicProvider(), OpenAIProvider()])
    result = await judge.evaluate("Some text.", category)
    assert result.metadata["positive_votes"] == 2


@pytest.mark.parametrize("name", HOSTED)
async def test_missing_key_raises(name, fake_api, category, monkeypatch):
    for variable in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_KEY",
        "CLAUDE_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_KEY",
        "AZURE_OPENAI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_AI_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(variable, raising=False)
    with pytest.raises(ValueError, match="API key not found"):
        await Judge(provider=name).evaluate("Some text.", category)


@pytest.mark.parametrize("name", ["anthropic", "openai"])
async def test_missing_package_raises(name, fake_api, category, monkeypatch):
    monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=f"pip install {name}"):
        await Judge(provider=name).evaluate("Some text.", category)


def test_missing_gemini_package_does_not_become_the_mock(monkeypatch):
    from llm_judge.providers import gemini

    monkeypatch.setattr(gemini, "GEMINI_AVAILABLE", False)
    with pytest.raises(ImportError, match="pip install google-genai"):
        Judge(provider="gemini")


def test_providers_argument_does_not_become_the_mock():
    # The README used to show this spelling. It judged with the mock provider.
    with pytest.raises(TypeError, match="provider="):
        Judge(providers=["gpt-4", "claude-3"])


class TestGemini:
    @pytest.mark.parametrize("text", ["No.", "{}", '{"category_match": true}'])
    async def test_unusable_text_reply_raises(self, text, fake_api, category):
        fake_api.text = text
        judge = Judge(provider="gemini", use_structured_output=False)
        with pytest.raises(EvaluationError):
            await judge.evaluate("Some text.", category)

    async def test_text_reply_may_wrap_the_json(self, fake_api, category):
        fake_api.text = "Here you go:\n```json\n" + fake_api.text + "\n```"
        judge = Judge(provider="gemini", use_structured_output=False)
        assert (await judge.evaluate("Some text.", category)).matches_category is True
        assert "responseSchema" not in fake_api.requests[0]["generationConfig"]

    async def test_request(self, fake_api, category):
        await Judge(provider="gemini").evaluate("Some text.", category)
        config = fake_api.requests[0]["generationConfig"]

        assert config["responseMimeType"] == "application/json"
        assert config["responseSchema"]["properties"]["confidence"]["type"] == "NUMBER"
        assert "matches_category" in config["responseSchema"]["required"]
        assert config["maxOutputTokens"] == 8192
        assert "temperature" not in config
        assert "thinkingConfig" not in config

    async def test_settings_are_sent_only_when_asked(self, fake_api, category):
        judge = Judge(provider="gemini", temperature=0.0, thinking_budget=512)
        await judge.evaluate("Some text.", category)
        config = fake_api.requests[0]["generationConfig"]

        assert config["temperature"] == 0.0
        # The SDK writes thinking_budget; the API reads either spelling
        assert list(config["thinkingConfig"].values()) == [512]

    async def test_each_provider_keeps_its_own_key(self, fake_api, category):
        first, second = GeminiProvider(api_key="one"), GeminiProvider(api_key="two")
        for provider in (first, second, first):
            await provider.evaluate("Some text.", category)
        keys = [headers["x-goog-api-key"] for headers in fake_api.headers]
        assert keys == ["one", "two", "one"]

    async def test_blocked_prompt_raises(self, fake_api, category):
        fake_api.refusal = "SAFETY"
        with pytest.raises(EvaluationError, match="prompt blocked: safety"):
            await Judge(provider="gemini").evaluate("Some text.", category)

    async def test_passing_failure_is_tried_again(self, fake_api, category):
        fake_api.failures = [503]
        result = await Judge(provider="gemini").evaluate("Some text.", category)
        assert result.matches_category is True
        assert len(fake_api.requests) == 2

    async def test_timeout(self, fake_api, category):
        fake_api.gate = threading.Barrier(9, timeout=30)  # Too late for the client
        judge = Judge(provider="gemini")
        judge.providers.timeout = 0.1  # Judge() accepts no less than 10
        with pytest.raises(EvaluationError, match="timed out"):
            await judge.evaluate("Some text.", category)

    @pytest.mark.parametrize("timeout", [9.9, 0, -1, None, float("inf"), float("nan")])
    def test_unusable_timeout_raises(self, timeout, fake_api):
        with pytest.raises(ValueError, match="at least 10 seconds"):
            Judge(provider="gemini", timeout=timeout)

    async def test_timeout_reaches_the_api(self, fake_api, category):
        await Judge(provider="gemini", timeout=10).evaluate("Some text.", category)
        assert fake_api.headers[0]["X-Server-Timeout"] == "10"

    async def test_vertex_setting_of_another_program_is_ignored(
        self, fake_api, category, monkeypatch
    ):
        monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
        result = await Judge(provider="gemini").evaluate("Some text.", category)
        assert result.matches_category is True


@pytest.mark.parametrize("name", HOSTED)
async def test_batch_holds_as_many_requests_as_it_may(name, fake_api, category):
    # Each request stays open until 40 are, so this passes only if 40 run at once
    fake_api.gate = threading.Barrier(40, timeout=5)
    texts = [f"text {i}" for i in range(40)]
    results = await Judge(provider=name).batch_evaluate(
        texts, category, max_concurrent=40
    )
    assert len(results) == 40


@pytest.mark.parametrize("name", HOSTED)
async def test_batch_holds_no_more_requests_than_it_may(name, fake_api, category):
    fake_api.gate = threading.Barrier(3, timeout=5)
    fake_api.delay = 0.1  # Long enough for one request too many to arrive
    texts = [f"text {i}" for i in range(12)]
    await Judge(provider=name).batch_evaluate(texts, category, max_concurrent=3)
    assert fake_api.most_open == 3
    assert len(fake_api.requests) == 12


async def test_batch_asks_once_for_equal_texts(fake_api, category):
    judge = Judge(provider="openai")
    results = await judge.batch_evaluate(["same", "same", "other", "same"], category)
    assert [r.matches_category for r in results] == [True] * 4
    assert len(fake_api.requests) == 2
    assert judge.get_cache_stats() == {"size": 2, "hits": 2, "misses": 2}


async def test_equal_texts_leave_room_for_others(fake_api, category):
    # Passes only if three different texts are open at once
    fake_api.gate = threading.Barrier(3, timeout=5)
    texts = ["same", "same", "same", "one", "two"]
    results = await Judge(provider="openai").batch_evaluate(texts, category, 3)
    assert len(results) == 5


async def test_batch_without_a_cache_asks_every_time(fake_api, category):
    fake_api.gate = threading.Barrier(3, timeout=5)
    judge = Judge(provider="openai", cache_enabled=False)
    await judge.batch_evaluate(["same"] * 3, category)
    assert len(fake_api.requests) == 3


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot send SIGINT")
@pytest.mark.parametrize("name", HOSTED)
def test_ctrl_c_does_not_wait_for_open_requests(name, fake_api):
    fake_api.gate = threading.Barrier(9, timeout=30)  # No request is answered in time
    code = (
        "import asyncio, signal, sys\n"
        "from llm_judge import CategoryRegistry, Judge\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        "category = CategoryRegistry().get('academic_writing')\n"
        "judge = Judge(provider=sys.argv[1])\n"
        "asyncio.run(judge.batch_evaluate(['one', 'two'], category))\n"
    )
    with subprocess.Popen(
        [sys.executable, "-c", code, name], stderr=subprocess.PIPE, text=True
    ) as program:
        try:
            deadline = time.monotonic() + 30
            while fake_api.open < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            program.send_signal(signal.SIGINT)
            errors = program.communicate(timeout=10)[1]
        finally:
            program.kill()
    assert "KeyboardInterrupt" in errors


@pytest.mark.parametrize(
    "classes",
    [
        [AnthropicProvider],
        [OpenAIProvider],
        [GeminiProvider],
        [AnthropicProvider, OpenAIProvider, GeminiProvider],
    ],
)
async def test_close(classes, fake_api, category):
    judge = Judge(provider=[provider() for provider in classes])
    await judge.evaluate("Some text.", category)
    clients = [provider.client for provider in judge.providers]
    judge.close()
    judge.close()  # Closing twice is fine

    for client in clients:
        gemini = getattr(client, "_api_client", None)
        assert (gemini._httpx_client if gemini else client._client).is_closed
    assert (await judge.evaluate("Other text.", category)).matches_category is True


async def test_simulated_failure_raises_like_a_real_one(category):
    judge = Judge(provider="mock", config=MockConfig(failure_rate=1.0))
    with pytest.raises(EvaluationError):
        await judge.evaluate("Some text.", category)


def test_mock_provider_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Judge(provider="mock")


def test_default_models_have_a_price():
    from llm_judge.utils.cost_tracker import CostTracker

    for provider in (AnthropicProvider, OpenAIProvider, GeminiProvider):
        default = inspect.signature(provider).parameters["model"].default
        assert default in CostTracker.MODEL_PRICING


def test_a_google_model_name_with_its_prefix_has_the_same_price():
    from llm_judge.utils.cost_tracker import CostTracker

    tracker = CostTracker()
    assert tracker.calculate_cost(
        "models/gemini-3.5-flash-lite", 8, 8
    ) == tracker.calculate_cost("gemini-3.5-flash-lite", 8, 8)


def advice(model):
    from llm_judge.utils.cost_tracker import CostTracker

    tracker = CostTracker()
    tracker.track_evaluation("p", model, {"input_tokens": 5000, "output_tokens": 500})
    return tracker.recommend_optimization()["recommendations"]


def test_cost_advice_names_a_cheaper_current_model():
    assert advice("claude-opus-5-6")[0]["alternative"] == "claude-haiku-5-5"
    assert advice("claude-opus-5-6")[0]["potential_savings"] == "at least 97%"
    assert advice("gpt-4o-mini")[0]["alternative"] == "gpt-6-luna"
    # 0.15 -> 0.10 and 0.60 -> 0.50 dollars: the smaller saving is the safe claim
    assert advice("gpt-4o-mini")[0]["potential_savings"] == "at least 16%"
    assert advice("gpt-6-luna") == []


def test_cost_advice_does_not_claim_that_batches_are_cheaper():
    from llm_judge.utils.cost_tracker import CostTracker

    tracker = CostTracker()
    tracker.track_evaluation("p", "gpt-6-luna", {"input_tokens": 9, "output_tokens": 1})
    assert tracker.recommend_optimization()["recommendations"] == []
    assert "RECOMMENDATIONS" not in tracker.get_cost_report()
    tracker.track_evaluation("p", "gpt-6.2-sol", {"input_tokens": 99})
    assert "Switch from gpt-6.2-sol to gpt-6-luna" in tracker.get_cost_report()


@pytest.mark.parametrize(
    "word,expected", [("Yes", True), ("true", True), ("no", False), ("False", False)]
)
async def test_verdict_may_be_a_word(word, expected, fake_api, category):
    fake_api.text = json.dumps({"category_match": word, "confidence": 0.9})
    result = await Judge(provider="openai").evaluate("Some text.", category)
    assert result.matches_category is expected


async def test_openai_refusal_is_reported(fake_api, category):
    fake_api.refusal = "I can't help with that."
    with pytest.raises(EvaluationError, match="I can't help"):
        await Judge(provider="openai").evaluate("Some text.", category)


def test_evaluation_error_survives_pickling():
    error = pickle.loads(pickle.dumps(EvaluationError("boom", "openai", "gpt-6-luna")))
    assert str(error) == "openai (gpt-6-luna): boom"
    assert (error.provider, error.model) == ("openai", "gpt-6-luna")


@pytest.mark.parametrize("wrong", [[], (), ["openai"], OpenAIProvider, 3])
def test_wrong_provider_value_does_not_become_the_mock(wrong):
    with pytest.raises(TypeError, match="provider must be"):
        Judge(provider=wrong)


def test_no_provider_warns_that_verdicts_are_invented():
    with pytest.warns(UserWarning, match="mock provider"):
        Judge()


async def test_cache_tells_long_texts_apart(fake_api, category):
    judge = Judge(provider="openai")
    start = "x" * 100
    await judge.evaluate(start + " one", category)
    await judge.evaluate(start + " two", category)
    await judge.evaluate(start + " two", category)

    assert len(fake_api.requests) == 2
    assert judge.get_cache_stats() == {"size": 2, "hits": 1, "misses": 2}


async def test_batch_finishes_the_rest_before_it_raises(category):
    class Flaky(MockProvider):
        calls = []

        async def evaluate(self, content, category, examples=None):
            self.calls.append(content)
            if content == "bad" and self.calls.count("bad") == 1:
                raise EvaluationError("first try fails", "mock", self.model)
            return await super().evaluate(content, category, examples)

    texts = ["bad", "one", "two", "three"]
    judge = Judge(provider=Flaky(config=MockConfig(response_delay=0.01)))
    with pytest.raises(EvaluationError):
        await judge.batch_evaluate(texts, category)
    assert sorted(Flaky.calls) == sorted(texts)

    assert len(await judge.batch_evaluate(texts, category)) == 4
    assert Flaky.calls.count("bad") == 2 and Flaky.calls.count("one") == 1


async def test_strict_consensus_needs_three_quarters(category):
    class Fixed(MockProvider):
        def __init__(self, match):
            super().__init__()
            self.match = match

        async def evaluate(self, content, category, examples=None):
            return ProviderResult(self.match, 0.9, {}, "", "", self.model, cost=0.5)

    async def strict(*votes):
        judge = Judge([Fixed(v) for v in votes], consensus_mode=ConsensusMode.STRICT)
        return await judge.evaluate("Some text.", category)

    two_of_three = await strict(True, True, False)
    assert two_of_three.matches_category is False
    assert two_of_three.metadata["agreement"] is False
    assert (await strict(True, True, True, False)).matches_category is True
    assert two_of_three.evaluation_cost == 1.5


@pytest.mark.parametrize(
    "name,cost", [("anthropic", 0.006), ("openai", 0.00015), ("gemini", 0.00055)]
)
async def test_costs_are_recorded(name, cost, fake_api, category):
    # 1000 tokens in, 100 out. For Gemini, 40 of the 100 are thinking.
    judge = Judge(provider=name)
    result = await judge.evaluate("Some text.", category)
    assert result.evaluation_cost == pytest.approx(cost)
    summary = judge.get_cost_summary()
    assert summary["total_evaluations"] == 1
    assert summary["total_cost"] == pytest.approx(cost)


def test_false_can_be_the_required_value():
    pii = next(
        prop
        for prop in CategoryRegistry().get("safe_content").characteristic_properties
        if prop.name == "pii_present"
    )
    assert pii.meets_threshold(False) is True
    assert pii.meets_threshold(True) is False


@pytest.mark.parametrize("name", HOSTED)
async def test_prompt_states_the_scale_of_the_scores(name, fake_api, category):
    await Judge(provider=name).evaluate("Some text.", category)
    prompt = json.dumps(fake_api.requests[0])
    scale = "from 0 to 1" if name == "gemini" else "(0-1)"
    assert f"score {scale} for how well" in prompt


async def test_claude_gets_room_to_think(fake_api, category):
    await Judge(provider="anthropic").evaluate("Some text.", category)
    assert fake_api.requests[0]["max_tokens"] == 16000


async def test_half_an_emoji_does_not_break_the_cache(category):
    result = await Judge(provider="mock").evaluate("bad \ud83d text", category)
    assert result.category == category.name


def test_unknown_model_price_is_announced(caplog):
    from llm_judge.utils.cost_tracker import CostTracker

    CostTracker().calculate_cost("some-new-model", 1, 1)
    assert "No price known for some-new-model" in caplog.text


async def test_unwritable_cost_history_keeps_the_verdict(fake_api, category, tmp_path):
    path = tmp_path / "missing folder" / "costs.json"
    judge = Judge(provider="openai", cost_history_file=path)
    assert (await judge.evaluate("Some text.", category)).matches_category is True


async def test_unreadable_cost_history_is_not_overwritten(fake_api, category, tmp_path):
    path = tmp_path / "costs.json"
    path.write_text('[{"provider": "openai"}]')
    judge = Judge(provider="openai", cost_history_file=path)
    await judge.evaluate("Some text.", category)
    assert path.read_text() == '[{"provider": "openai"}]'


async def test_stop_iteration_in_a_call_does_not_hang(fake_api, category):
    def used_up(**kwargs):
        raise StopIteration

    provider = OpenAIProvider()
    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=used_up)), close=lambda: None
    )
    with pytest.raises(EvaluationError, match="StopIteration"):
        await asyncio.wait_for(provider.evaluate("Some text.", category), 10)
