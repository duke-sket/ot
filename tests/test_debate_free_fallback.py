import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import openai
import pytest

from metaculus_bot import debate, debate_free_fallback
from metaculus_bot.bot_profiles import get_bot_profile, load_bot_profiles
from metaculus_bot.debate import DEFAULT_FREE_FALLBACK_MODELS, DebateConfig, DebateWebSearchClient, run_debate
from metaculus_bot.debate_free_fallback import (
    DebateModelsUnavailableError,
    get_fallback_state,
    parse_free_models,
    reset_fallback_state,
)
from metaculus_bot.forecaster import TemplateForecaster
from tests.test_debate import _make_binary_q

F1 = DEFAULT_FREE_FALLBACK_MODELS[0]
F2, F3 = "example/free-two:free", "example/free-three:free"
NO_TOOLS = "example/text-only:free"
PAID = "openai/gpt-5.6-sol"
ANSWER = json.dumps({"probability": 0.2, "evidence_strength": "strong"})


def _catalog_item(model_id: str, *, tools: bool = True, prompt: str = "0", completion: str = "0") -> dict[str, Any]:
    return {
        "id": model_id,
        "pricing": {"prompt": prompt, "completion": completion},
        "supported_parameters": ["tools", "reasoning"] if tools else ["reasoning"],
        "context_length": 100000,
        "architecture": {"output_modalities": ["text"]},
    }


def _error(status: int, message: str, code: str | int | None = None) -> httpx.Response:
    return httpx.Response(
        status,
        json={"error": {"message": message, "code": code if code is not None else status}},
        headers={"retry-after-ms": "0"},
    )


def _chat(content: str | None = None, *, tool: bool = False) -> httpx.Response:
    message: dict[str, Any] = {"role": "assistant", "content": ANSWER if content is None else content}
    if tool:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "tavily_search", "arguments": json.dumps({"query": "Event X"})},
                }
            ],
        }
    return httpx.Response(
        200,
        json={
            "id": "chat_1",
            "object": "chat.completion",
            "created": 0,
            "model": "test",
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool else "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def _openai_ok() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "gpt-5.6-sol",
            "status": "completed",
            "output": [
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": ANSWER, "annotations": []}],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        },
    )


class API:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.requests: list[dict[str, Any]] = []
        self.openai_error: tuple[int, str, str | int] | None = (
            429,
            "You exceeded your current quota",
            "insufficient_quota",
        )
        self.openrouter_error: tuple[int, str, str | int] | None = (402, "Insufficient credits", 402)
        self.free_errors: dict[str, tuple[int, str, str | int]] = {}
        self.catalog = [_catalog_item(F1), _catalog_item(F2), _catalog_item(NO_TOOLS, tools=False)]
        self.use_tools = False
        self.free_content: str | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model = str(body["model"])
        label = "openai" if request.url.host == "api.openai.com" else model
        self.calls.append(label)
        self.requests.append(body)
        error = self._selected_error(label)
        if error is not None:
            return _error(error[0], error[1], error[2])
        if label == "openai":
            return _openai_ok()
        if model.endswith(":free"):
            if self.use_tools and body.get("tools") and not any(m.get("role") == "tool" for m in body["messages"]):
                return _chat(tool=True)
            return _chat(self.free_content)
        return _chat()

    def _selected_error(self, label: str) -> tuple[int, str, str | int] | None:
        if label == "openai":
            return self.openai_error
        if label.endswith(":free"):
            return self.free_errors.get(label)
        return self.openrouter_error

    def sequence(self) -> list[str]:
        result: list[str] = []
        for call in self.calls:
            if not result or result[-1] != call:
                result.append(call)
        return result


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[API]:
    reset_fallback_state()
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    monkeypatch.delenv("FORCE_FREE_FALLBACK", raising=False)
    fake = API()
    real_client = openai.AsyncOpenAI

    def factory(**kwargs: Any) -> openai.AsyncOpenAI:
        kwargs["http_client"] = httpx.AsyncClient(transport=httpx.MockTransport(fake))
        return real_client(**kwargs)

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(debate.openai, "AsyncOpenAI", factory)
    monkeypatch.setattr("openai._base_client.anyio.sleep", no_sleep)
    monkeypatch.setattr(debate, "get_free_models", AsyncMock(side_effect=lambda: parse_free_models(fake.catalog)))
    monkeypatch.setattr(
        debate,
        "tavily_search",
        AsyncMock(return_value={"query": "Event X", "results": [{"content": "Real search evidence"}]}),
    )
    yield fake
    reset_fallback_state()


def _cfg() -> DebateConfig:
    return DebateConfig(free_fallback_models=(F2, F1, NO_TOOLS), prediction_markets_enabled=False)


async def _complete(cfg: DebateConfig | None = None) -> debate.ModelTurnResponse:
    return await DebateWebSearchClient(cfg or _cfg()).complete(
        model="gpt-5.6-sol",
        system_prompt="sys",
        messages=[{"role": "user", "content": "Question: Will Event X occur?\n\nForecast it."}],
    )


@pytest.mark.parametrize(
    ("openai_error", "router_error"),
    [
        ((429, "Quota exceeded", "insufficient_quota"), (402, "Insufficient credits", 402)),
        ((403, "Billing hard limit reached", "billing_hard_limit_reached"), (403, "Key limit exceeded", 403)),
        ((429, "Rate limit reached", "rate_limit_exceeded"), (429, "Rate limited", 429)),
    ],
)
async def test_fallback_order_and_run_circuit_breaker(
    api: API, openai_error: tuple[int, str, str | int], router_error: tuple[int, str, str | int]
) -> None:
    api.openai_error = openai_error
    api.openrouter_error = router_error
    api.free_errors[F2] = (429, "Free model rate limited", 429)
    api.use_tools = True

    first = await _complete()
    assert first.provider == "openrouter-free"
    assert first.model == F1
    assert first.usage.web_searches == 1
    assert first.usage.estimated_cost_usd == 0
    assert api.sequence() == ["openai", PAID, F2, F1]
    assert get_fallback_state().exhausted == {"openai", "openrouter"}

    if openai_error[2] == "rate_limit_exceeded":
        assert api.calls.count("openai") == 3
        assert api.calls.count(PAID) == 3

    api.calls.clear()
    second = await _complete()  # A new client represents another debate in the same run.
    assert second.model == F1
    assert set(api.calls) == {F1}

    # A fresh run starts with paid providers again.
    reset_fallback_state()
    api.openai_error = None
    api.openrouter_error = None
    api.calls.clear()
    third = await _complete()
    assert third.provider == "openai"
    assert api.calls == ["openai"]


async def test_openai_exhaustion_keeps_paid_openrouter(api: API) -> None:
    api.openrouter_error = None
    first = await _complete()
    second = await _complete()
    assert first.provider == second.provider == "openrouter"
    assert api.sequence() == ["openai", PAID]
    assert get_fallback_state().exhausted == {"openai"}


async def test_other_errors_do_not_open_circuit(api: API) -> None:
    api.openai_error = (400, "Invalid request", "invalid_request")
    api.openrouter_error = (400, "Invalid request", "invalid_request")
    with pytest.raises(RuntimeError, match="All debate providers failed"):
        await _complete()
    assert api.calls == ["openai", PAID]
    assert not get_fallback_state().exhausted


async def test_embedded_openrouter_error_falls_back(api: API, monkeypatch: pytest.MonkeyPatch) -> None:
    original = API.__call__

    def handler(self: API, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["model"] == PAID:
            self.calls.append(PAID)
            return httpx.Response(
                200, json={"id": "x", "choices": [], "error": {"code": 402, "message": "Insufficient credits"}}
            )
        return original(self, request)

    monkeypatch.setattr(API, "__call__", handler)
    result = await _complete()
    assert result.provider == "openrouter-free"


def test_catalog_requires_free_suffix_and_zero_prices() -> None:
    paid_request = _catalog_item("example/request:free")
    paid_request["pricing"]["request"] = "0.01"
    catalog = parse_free_models(
        [
            _catalog_item(F1),
            _catalog_item(NO_TOOLS, tools=False),
            _catalog_item(PAID, prompt="0.1", completion="0.2"),
            _catalog_item("example/zero-priced"),
            _catalog_item("example/charged:free", completion="0.01"),
            paid_request,
            {"id": "example/unknown:free", "supported_parameters": ["tools"]},
        ]
    )
    assert [(m.id, m.supports_tools) for m in catalog] == [(F1, True), (NO_TOOLS, False)]


async def test_catalog_is_cached_for_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_fallback_state()
    payload = {"data": [_catalog_item(F1)]}

    class Response:
        status = 200

        async def __aenter__(self) -> "Response":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def json(self) -> dict[str, Any]:
            return payload

    class Session(Response):
        def __init__(self, **kwargs: Any) -> None:
            pass

        def get(self, url: str) -> Response:
            assert url == debate_free_fallback.OPENROUTER_MODELS_URL
            gets.append(url)
            return Response()

    gets: list[str] = []
    monkeypatch.setattr(debate_free_fallback.aiohttp, "ClientSession", Session)
    try:
        assert [m.id for m in await debate_free_fallback.get_free_models()] == [F1]
        await debate_free_fallback.get_free_models()
        assert len(gets) == 1
        reset_fallback_state()
        await debate_free_fallback.get_free_models()
        assert len(gets) == 2
    finally:
        reset_fallback_state()


async def test_no_tools_fallback_prefetches_tavily(api: API) -> None:
    api.free_errors[F1] = (429, "Rate limited", 429)
    api.free_errors[F2] = (400, "Tools are not supported", 400)
    result = await _complete()
    assert result.model == NO_TOOLS
    assert result.search_backend == "tavily-prefetched"
    assert result.usage.web_searches == 1
    assert api.sequence() == ["openai", PAID, F2, F1, NO_TOOLS]
    last = api.requests[-1]
    assert "tools" not in last
    assert "Real search evidence" in last["messages"][-1]["content"]


async def test_no_tool_capable_models_uses_prefetched_search(api: API) -> None:
    api.catalog = [_catalog_item(NO_TOOLS, tools=False), _catalog_item(PAID, prompt="1", completion="1")]
    result = await _complete()
    assert result.model == NO_TOOLS
    assert "tools" not in api.requests[-1]


async def test_forced_free_path_and_debate_log(
    api: API, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("FORCE_FREE_FALLBACK", "1")
    api.use_tools = True
    with caplog.at_level(logging.INFO, logger="metaculus_bot.debate"):
        result = await run_debate(_make_binary_q(), config=_cfg())
    assert result.initial_turn.provider == "openrouter-free"
    assert set(api.calls) == {F2}
    assert f"forecaster=openrouter-free:{F2}" in caplog.text
    assert f"critic=openrouter-free:{F2}" in caplog.text
    assert not get_fallback_state().exhausted


async def test_daily_limit_stops_retrying_free_models(api: API) -> None:
    api.free_errors[F2] = (429, "Rate limit exceeded: free-models-per-day", 429)
    with pytest.raises(DebateModelsUnavailableError):
        await _complete()
    assert api.sequence() == ["openai", PAID, F2]


@pytest.mark.parametrize("return_exceptions", [False, True])
async def test_all_models_fail_skips_question_without_publishing(api: API, return_exceptions: bool) -> None:
    for model in (F1, F2, NO_TOOLS):
        api.free_errors[model] = (503, "Unavailable", 503)
    bot = TemplateForecaster(
        publish_reports_to_metaculus=False,
        debate_mode=True,
        debate_config=_cfg(),
        skip_previously_forecasted_questions=False,
    )
    with patch(
        "forecasting_tools.data_models.forecast_report.ForecastReport.publish_report_to_metaculus",
        new=AsyncMock(),
    ) as publish:
        reports = await bot.forecast_questions([_make_binary_q()], return_exceptions=return_exceptions)
    assert reports == []
    publish.assert_not_awaited()


async def test_failed_question_does_not_hide_other_results(api: API, monkeypatch: pytest.MonkeyPatch) -> None:
    bot = TemplateForecaster(
        publish_reports_to_metaculus=False,
        debate_mode=True,
        debate_config=_cfg(),
        skip_previously_forecasted_questions=False,
    )
    bad = _make_binary_q()
    good = _make_binary_q().model_copy(
        update={"id_of_question": 2002, "id_of_post": 1002, "page_url": "https://www.metaculus.com/questions/1002/"}
    )
    original = debate.DebateWebSearchClient.complete

    async def complete(self: DebateWebSearchClient, **kwargs: Any) -> Any:
        if "BAD QUESTION" in json.dumps(kwargs["messages"]):
            raise DebateModelsUnavailableError("all failed")
        return await original(self, **kwargs)

    bad = bad.model_copy(update={"question_text": "BAD QUESTION"})
    monkeypatch.setattr(debate.DebateWebSearchClient, "complete", complete)
    reports = await bot.forecast_questions([bad, good])
    assert len(reports) == 1
    assert not isinstance(reports[0], BaseException)
    assert reports[0].question.id_of_question == 2002


def test_per_bot_free_fallback_config(tmp_path: Path) -> None:
    assert get_bot_profile("bot_1").debate_config.free_fallback_models == DEFAULT_FREE_FALLBACK_MODELS
    second = get_bot_profile("bot_2").debate_config.free_fallback_models
    assert second == ("z-ai/glm-5.3:free",)

    path = tmp_path / "bots.toml"
    path.write_text('[bots.bot_1]\nfree_fallback_models = ["example/custom:free"]\n')
    assert load_bot_profiles(path)["bot_1"].debate_config.free_fallback_models == ("example/custom:free",)
    path.write_text("[bots.bot_1]\nfree_fallback_models = []\n")
    assert load_bot_profiles(path)["bot_1"].debate_config.free_fallback_models == ()


@pytest.mark.parametrize("value", ['"example/custom:free"', '["openai/gpt-5.6-sol"]', "[1]"])
def test_invalid_free_fallback_config_is_rejected(tmp_path: Path, value: str) -> None:
    path = tmp_path / "bots.toml"
    path.write_text(f"[bots.bot_1]\nfree_fallback_models = {value}\n")
    with pytest.raises(ValueError, match="free_fallback_models"):
        load_bot_profiles(path)
