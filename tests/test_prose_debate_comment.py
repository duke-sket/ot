from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from forecasting_tools import MetaculusQuestion, NumericDistribution

from metaculus_bot import debate
from metaculus_bot.bot_profiles import get_bot_profile, load_bot_profiles
from metaculus_bot.debate import DebateConfig, DebateWebSearchClient, ModelTurnResponse, run_debate
from metaculus_bot.debate_comment import distribution_quantile, format_prose_debate_comment
from metaculus_bot.forecaster import TemplateForecaster
from tests.test_debate import (
    _make_binary_q,
    _make_discrete_q,
    _make_mc_q,
    _make_numeric_q,
    _ScriptedClient,
)

FENCE = chr(96) * 3
DRIVER = "My estimate is primarily driven by how weekend deadlines are adjusted and how filing periods are reconciled."
RESEARCH = (
    "Reuters reported on December 20, 2026 that November filings rose 4% from the previous month. "
    "Polymarket prices a 62% chance of continued growth in the fourth quarter."
)


def reply(data: dict[str, Any], *, structured: bool = True, reasoning: str = "") -> str:
    body = dict(data)
    if structured:
        body.update(drivers=DRIVER, research_summary=RESEARCH, evidence_strength="strong")
    return f"{reasoning}\n{FENCE}json\n{json.dumps(body)}\n{FENCE}"


def numeric(shift: float = 0) -> dict[str, Any]:
    return {
        "percentiles": {
            str(p): v + shift for p, v in zip((10, 20, 40, 60, 80, 90), (40, 48, 55, 60, 66, 72), strict=True)
        }
    }


@pytest.mark.parametrize("bot", ["bot_1", "bot_2"])
def test_comment_style_is_configurable(bot: str, tmp_path: Path) -> None:
    expected = "brief" if bot == "bot_1" else "prose"
    assert get_bot_profile(bot).debate_config.comment_style == expected
    path = tmp_path / "bots.toml"
    path.write_text('[bots.bot_2]\ncomment_style = "brief"\n')
    assert load_bot_profiles(path)["bot_2"].debate_config.comment_style == "brief"
    path.write_text('[bots.bot_2]\ncomment_style = "unknown"\n')
    with pytest.raises(ValueError, match="comment_style"):
        load_bot_profiles(path)


@pytest.mark.parametrize("bot", ["bot_1", "bot_2"])
@pytest.mark.parametrize("platform", ["metaculus", "mantic"])
async def test_pipeline_comment_uses_final_published_numeric_forecast(
    monkeypatch: pytest.MonkeyPatch, bot: str, platform: str
) -> None:
    profile = get_bot_profile(bot)
    cfg = dataclasses.replace(
        profile.debate_config,
        display_name=profile.display_name_for(platform),
        prediction_markets_enabled=False,
    )
    q = _make_discrete_q()
    fake = _ScriptedClient([reply(numeric()), reply(numeric(1))])
    template = TemplateForecaster(publish_reports_to_metaculus=False, debate_mode=True, debate_config=cfg)
    monkeypatch.setattr(template, "_fetch_prediction_market_snapshot", AsyncMock(return_value="Polymarket: 62%"))
    with patch("metaculus_bot.debate.DebateWebSearchClient", return_value=fake):
        report = await template.forecast_question(q)

    assert isinstance(report.prediction, NumericDistribution)
    if bot == "bot_1":
        assert report.explanation.startswith("# Forecast: P10=")
        name = "OracleDeckv1" if platform == "metaculus" else "Tudeap"
        assert f"**Convergence:** Debate ({name}) converged in Round 1" in report.explanation
        assert all(
            "In addition to the forecast and evidence_strength" not in c["messages"][0]["content"] for c in fake.calls
        )
        return

    low, median, high = (distribution_quantile(report.prediction, p) for p in (0.1, 0.5, 0.9))
    from_comment = report.explanation.split(". ", 1)[0]
    assert from_comment.startswith("I forecast a median of ")
    values = [float(x) for x in re.findall(r"(-?\d+(?:\.\d+)?)%", from_comment)]
    assert values == pytest.approx([median, low, high], abs=0.051)
    assert DRIVER in report.explanation
    assert f"## Research summary\n\n{RESEARCH}" in report.explanation
    assert report.explanation.endswith("**Models used:** gpt-5.6-sol. Research sources: Tavily and prediction markets.")
    assert len(fake.calls) == 2
    assert all('"research_summary"' in c["messages"][0]["content"] for c in fake.calls)
    assert "bot_1" not in report.explanation
    assert "bot_2" not in report.explanation


@pytest.mark.parametrize(
    ("question", "first", "second", "prefix"),
    [
        (
            _make_binary_q(),
            {"probability": 0.2, "event": "Event X will occur before February 1, 2027"},
            {"probability": 0.2},
            "I forecast a 20.0% chance that Event X will occur before February 1, 2027.",
        ),
        (
            _make_binary_q(),
            {"probability": 0.2},
            {"probability": 0.2},
            "I forecast a 20.0% chance that Event X will occur before 2027-02-01.",
        ),
        (
            _make_mc_q(),
            {"probabilities": {"Alpha": 0.2, "Beta": 0.5, "Gamma": 0.3}},
            {"probabilities": {"Alpha": 0.2, "Beta": 0.5, "Gamma": 0.3}},
            "I forecast Beta as the most likely outcome, with a 50.0% chance, followed by Gamma at 30.0%.",
        ),
        (
            _make_mc_q(),
            {"probabilities": {"Alpha": 0.4, "Beta": 0.4, "Gamma": 0.2}},
            {"probabilities": {"Alpha": 0.4, "Beta": 0.4, "Gamma": 0.2}},
            "I forecast Alpha and Beta as equally likely leading outcomes, with a 40.0% chance each.",
        ),
        (
            _make_numeric_q().model_copy(update={"unit_of_measure": "USD"}),
            {"percentiles": {"10": 2, "20": 3, "40": 4, "60": 6, "80": 7, "90": 8}},
            {"percentiles": {"10": 2, "20": 3, "40": 4, "60": 6, "80": 7, "90": 8}},
            "I forecast a median of $",
        ),
    ],
)
async def test_question_types(
    question: MetaculusQuestion, first: dict[str, Any], second: dict[str, Any], prefix: str
) -> None:
    result = await run_debate(
        question,
        config=DebateConfig(comment_style="prose", extremize_k=1.0),
        client=_ScriptedClient([reply(first), reply(second)]),
    )
    comment = format_prose_debate_comment(question, result)
    assert comment.startswith(prefix)
    assert 60 <= len(comment.split()) <= 180


async def test_fallback_uses_debate_and_retrieved_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily")
    search = AsyncMock(
        return_value={
            "results": [
                {
                    "title": "Filing data",
                    "url": "https://www.reuters.com/data",
                    "published_date": "2026-12-20",
                    "content": "November filings rose by four percent compared with October across all regions.",
                }
            ]
        }
    )
    monkeypatch.setattr(debate, "tavily_search", search)
    calls = 0

    async def provider(self: DebateWebSearchClient, **kwargs: Any) -> ModelTurnResponse:
        nonlocal calls
        calls += 1
        await self._run_tavily_tool(json.dumps({"query": "filing data"}), "test-tavily")
        data = numeric() if calls != 2 else numeric(12)
        text = reply(
            data,
            structured=False,
            reasoning="The critic's clustering objection is valid. "
            "Historical filing records show that most applications arrive during the final week.",
        )
        return ModelTurnResponse(
            text=text,
            model="z-ai/glm-5.3:free" if calls == 2 else "openai/gpt-5.6-sol",
            provider="openai",
            search_backend="tavily",
        )

    monkeypatch.setattr(DebateWebSearchClient, "_complete_openai", provider)
    result = await run_debate(_make_discrete_q(), config=DebateConfig(comment_style="prose", max_rounds=1))
    comment = format_prose_debate_comment(_make_discrete_q(), result)
    assert calls == 3
    assert search.await_count == 1
    assert "Historical filing records" in comment
    assert "reuters.com (2026-12-20)" in comment
    assert "critic" not in comment.lower()
    assert "gpt-5.6-sol, z-ai/glm-5.3:free" in comment
    assert "prediction markets" not in comment


async def test_empty_fields_and_no_market_data() -> None:
    q = _make_binary_q()
    raw = reply({"probability": 0.3, "drivers": None, "research_summary": 12}, structured=False)
    result = await run_debate(
        q,
        config=DebateConfig(comment_style="prose"),
        client=_ScriptedClient([raw, raw]),
        market_snapshot="No sufficiently relevant market among 3 candidates — none was judged to bear on it.",
    )
    comment = format_prose_debate_comment(q, result)
    assert "The available research did not provide additional verified evidence" in comment
    assert comment.endswith("**Models used:** gpt-5.6-sol. Research sources: Tavily.")
