from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from forecasting_tools import MetaculusClient

from metaculus_bot import cli, debate, debate_free_fallback, publish_hardening
from metaculus_bot.bot_profiles import get_bot_profile, load_bot_profiles
from metaculus_bot.debate import CRITIC_SYSTEM_PROMPT, DebateConfig, DebateWebSearchClient, ModelTurnResponse
from metaculus_bot.forecaster import TemplateForecaster
from metaculus_bot.mantic import ManticClient, build_mantic_client
from tests.cli_test_helpers import _cli_main_test_mode, _forecaster_class, _mantic_env
from tests.test_debate import _make_binary_q, _ScriptedClient

fence = chr(96) * 3

ROOT = Path(__file__).resolve().parent.parent
MESSAGES = [{"role": "user", "content": "Question: Will Event X occur?"}]


@pytest.fixture
def searches(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-router")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily")
    monkeypatch.delenv("FORCE_FREE_FALLBACK", raising=False)
    debate_free_fallback.reset_fallback_state()
    mock = AsyncMock(return_value={"results": [{"content": "evidence"}]})
    monkeypatch.setattr(debate, "tavily_search", mock)
    return mock


@pytest.mark.parametrize(("agree", "unique", "expected"), [(True, True, 2), (False, True, 11), (False, False, 1)])
async def test_full_debate_search_budget(
    searches: AsyncMock, monkeypatch: pytest.MonkeyPatch, *, agree: bool, unique: bool, expected: int
) -> None:
    turns = 0

    async def provider(self: DebateWebSearchClient, **kwargs: Any) -> ModelTurnResponse:
        nonlocal turns
        turns += 1
        for extra in range(3):
            query = f"query {turns}-{extra}" if unique else ("shared query" if turns % 2 else "  SHARED   QUERY ")
            await self._run_tavily_tool(json.dumps({"query": query, "max_results": 8}), "test-tavily")
        critic = kwargs["system_prompt"] == CRITIC_SYSTEM_PROMPT
        probability = 0.8 if critic and not agree else 0.2
        return ModelTurnResponse(
            text=json.dumps({"probability": probability}),
            model=kwargs["model"],
            provider="openai",
            search_backend="tavily",
        )

    monkeypatch.setattr(DebateWebSearchClient, "_complete_openai", provider)
    cfg = DebateConfig(prediction_markets_enabled=False)
    result = await debate.run_debate(_make_binary_q(), config=cfg)
    assert searches.await_count == expected
    assert result.total_usage.web_searches == expected
    assert all(call.kwargs["max_results"] == 4 for call in searches.await_args_list)
    if not agree:
        assert len(result.rounds) == 5
        assert turns == 11

    # A different question/debate starts with its own cache.
    await debate.run_debate(_make_binary_q(), config=cfg)
    assert searches.await_count == 2 * expected


async def test_parse_retry_and_provider_fallback_share_one_search(
    searches: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    router_messages: list[Any] = []

    async def openai_provider(self: DebateWebSearchClient, **kwargs: Any) -> ModelTurnResponse:
        await self._run_tavily_tool(json.dumps({"query": "first"}), "test-tavily")
        raise RuntimeError("provider failed after searching")

    async def router(self: DebateWebSearchClient, **kwargs: Any) -> ModelTurnResponse:
        router_messages.append(kwargs["messages"])
        await self._run_tavily_tool(json.dumps({"query": "different"}), "test-tavily")
        text = "not json" if len(router_messages) == 1 else json.dumps({"probability": 0.3})
        return ModelTurnResponse(text=text, model=kwargs["model"], provider="openrouter", search_backend="tavily")

    monkeypatch.setattr(DebateWebSearchClient, "_complete_openai", openai_provider)
    monkeypatch.setattr(DebateWebSearchClient, "_complete_openrouter", router)
    response, prediction = await debate._call_and_parse(
        client=DebateWebSearchClient(DebateConfig()),
        question=_make_binary_q(),
        model="gpt-5.6-sol",
        system_prompt="sys",
        messages=MESSAGES,
    )
    assert prediction == 0.3
    assert searches.await_count == 1
    assert response.usage.web_searches == 1
    assert "evidence" in json.dumps(router_messages[0])


async def test_cache_normalizes_only_within_client(searches: AsyncMock) -> None:
    first = DebateWebSearchClient(DebateConfig())
    await first._run_tavily_tool(json.dumps({"query": "Event X"}), "key")
    await first._run_tavily_tool(json.dumps({"query": "  event   x "}), "key")
    assert searches.await_count == 1
    await DebateWebSearchClient(DebateConfig())._run_tavily_tool(json.dumps({"query": "Event X"}), "key")
    assert searches.await_count == 2


@pytest.mark.parametrize(
    ("bot", "mode", "platform", "expected"),
    [
        ("bot_1", "tournament", "metaculus", "OracleDeckv1"),
        ("bot_2", "tournament", "metaculus", "Tude"),
        ("bot_1", "minibench", "metaculus", "OracleDeckv1"),
        ("bot_2", "minibench", "metaculus", "Tude"),
        ("bot_1", "mantic", "mantic", "Tudeap"),
        ("bot_2", "mantic", "mantic", "Tude"),
    ],
)
def test_cli_routes_accounts_and_publishes_brief_comments(
    monkeypatch: pytest.MonkeyPatch, bot: str, mode: str, platform: str, expected: str
) -> None:
    _mantic_env(monkeypatch)
    monkeypatch.setenv("MANTIC_TOKEN", "a" * 40)
    monkeypatch.setenv("MANTIC_TOKEN_2", "b" * 40)
    monkeypatch.setenv("METACULUS_TOKEN", "c" * 40)
    monkeypatch.setenv("METACULUS_TOKEN_2", "d" * 40)

    config = get_bot_profile(bot).debate_config
    assert config.forecaster_model == "gpt-5.6-sol"
    assert config.critic_models == ("gpt-5.6-sol",)
    assert config.free_fallback_models == ("z-ai/glm-5.3:free",)

    seen: list[str] = []

    def identify(base_url: str, token: str | None) -> Any:
        seen.append(str(token))
        return SimpleNamespace(username=f"account-{str(token)[0]}", user_id=1)

    monkeypatch.setattr(cli, "resolve_account", identify)
    forecaster = _forecaster_class()
    original_parse = cli._parse_cli_args

    def parse() -> Any:
        sys.argv += ["--bot-id", bot]
        return original_parse()

    monkeypatch.setattr(cli, "_parse_cli_args", parse)
    with _cli_main_test_mode(alertable_count=0, mode=mode, forecaster_class=forecaster):
        cli.main()

    env = getattr(get_bot_profile(bot), f"{platform}_token_env")
    expected_token = {
        "MANTIC_TOKEN": "a" * 40,
        "MANTIC_TOKEN_2": "b" * 40,
        "METACULUS_TOKEN": "c" * 40,
        "METACULUS_TOKEN_2": "d" * 40,
    }[env]
    assert seen == [expected_token]

    client: MetaculusClient
    if platform == "mantic":
        client = forecaster.call_args.kwargs["metaculus_client"]
        assert isinstance(client, ManticClient)
        assert client.token == expected_token
    else:
        client = MetaculusClient(token=expected_token)

    cfg = forecaster.call_args.kwargs["debate_config"]
    assert cfg.display_name == expected
    template = TemplateForecaster(
        publish_reports_to_metaculus=False,
        debate_mode=True,
        debate_config=cfg,
    )
    fake = _ScriptedClient(
        [
            "Recent market pricing and revised data support these odds. A second point follows.\n"
            + fence
            + 'json\n{"probability": 0.40}\n'
            + fence,
            '{"probability": 0.42}',
        ]
    )
    with patch("metaculus_bot.debate.DebateWebSearchClient", return_value=fake):
        monkeypatch.setattr(template, "_fetch_prediction_market_snapshot", AsyncMock(return_value=""))
        report = asyncio.run(template.forecast_question(_make_binary_q()))

    posted: list[tuple[int, str, bool]] = []

    def original(self: MetaculusClient, post_id: int, comment_text: str, is_private: bool = True) -> None:
        posted.append((post_id, comment_text, is_private))

    wrapped = publish_hardening._wrap_with_timeout_retry("post_question_comment", original)
    monkeypatch.setattr(publish_hardening, "RUN_STATUS", MagicMock())
    wrapped(client, 1112, report.explanation, is_private=False)
    wrapped(client, post_id=1113, comment_text=report.explanation)
    assert len(posted) == 2
    assert posted[0] == (1112, report.explanation, False)
    assert posted[1] == (1113, report.explanation, True)
    parts = report.explanation.split("\n\n")
    if bot == "bot_2":
        assert len(parts) == 4
        assert parts[0].startswith("I forecast a ")
        assert "Recent market pricing and revised data support these odds." in parts[0]
        assert parts[1] == "## Research summary"
        assert parts[3] == "**Models used:** gpt-5.6-sol. Research sources: Tavily."
        return
    parts = report.explanation.split("\n\n")
    assert len(parts) == 3
    assert parts[0].startswith("# Forecast: ")
    assert parts[1] == "**Key drivers:** Recent market pricing and revised data support these odds."
    assert parts[2] == (
        f"**Convergence:** Debate ({expected}) converged in Round 1 (distance 0.020; 2 Tavily searches)."
    )
    assert "bot_1" not in report.explanation
    assert "bot_2" not in report.explanation
    assert "gpt-5.6-sol" not in report.explanation


def test_missing_second_mantic_token_does_not_use_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MANTIC_TOKEN", "a" * 40)
    monkeypatch.delenv("MANTIC_TOKEN_2", raising=False)
    with pytest.raises(RuntimeError, match="MANTIC_TOKEN_2"):
        build_mantic_client(get_bot_profile("bot_2").mantic_token_env)


def test_display_name_is_configurable(tmp_path: Path) -> None:
    path = tmp_path / "bots.toml"
    path.write_text('[bots.bot_2]\ndisplay_name = { metaculus = "Custom A", mantic = "Custom B" }\n')
    profile = load_bot_profiles(path)["bot_2"]
    assert profile.display_name_for("metaculus") == "Custom A"
    assert profile.display_name_for("mantic") == "Custom B"
    path.write_text('[bots.bot_2]\ndisplay_name = { mantic = "" }\n')
    with pytest.raises(ValueError, match="display_name"):
        load_bot_profiles(path)


def test_mantic_workflow_runs_two_independent_bots() -> None:
    path = ROOT / ".github/workflows/run_bot_on_mantic.yaml"
    workflow = yaml.safe_load(path.read_text())
    job = workflow["jobs"]["forecast_job"]
    assert job["strategy"] == {"fail-fast": False, "matrix": {"bot_id": ["bot_1", "bot_2"]}}
    matrix = "$" + "{{ matrix.bot_id }}"
    assert matrix in job["concurrency"]["group"]
    step = next(s for s in job["steps"] if "--mode mantic" in s.get("run", ""))
    assert f'--bot-id "{matrix}"' in step["run"]
    for name in ("MANTIC_TOKEN", "MANTIC_TOKEN_2"):
        assert step["env"][name] == "$" + "{{ secrets." + name + " }}"
    assert str(step["env"]["DONATED_OPENROUTER_KEY_ENABLED"]).lower() == "false"
