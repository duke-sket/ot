"""Unit tests for the forecaster-vs-fresh-critic debate engine."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from forecasting_tools import (
    BinaryQuestion,
    DiscreteQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
)

from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.bot_profiles import activate_bot_metaculus_token, get_bot_profile
from metaculus_bot.cli import _parse_cli_args
from metaculus_bot.debate import (
    CRITIC_SYSTEM_PROMPT,
    DebateConfig,
    DebateResult,
    DebateRound,
    DebateTurn,
    DebateWebSearchClient,
    ModelTurnResponse,
    UsageStats,
    _call_and_parse,
    _extract_key_drivers_one_line,
    aggregate_debate_predictions,
    format_brief_debate_comment,
    format_debate_summary,
    parse_prediction,
    predictions_agree,
    resolve_openai_model,
    resolve_openrouter_model,
    run_debate,
)
from metaculus_bot.forecaster import TemplateForecaster


def _make_binary_q() -> BinaryQuestion:
    return BinaryQuestion(
        question_text="Will Event X occur before 2027-02-01?",
        background_info="Background context for Event X.",
        resolution_criteria="Resolves Yes if official source confirms Event X.",
        fine_print="",
        id_of_post=1001,
        id_of_question=2001,
        page_url="https://competitions.mantic.com/questions/1001/",
    )


def _make_mc_q() -> MultipleChoiceQuestion:
    return MultipleChoiceQuestion(
        question_text="Which candidate will win Election Y?",
        options=["Alpha", "Beta", "Gamma"],
        background_info="Three-way race.",
        resolution_criteria="Resolves to the certified winner.",
        fine_print="",
        id_of_post=1002,
        id_of_question=2002,
        page_url="https://competitions.mantic.com/questions/1002/",
    )


def _make_numeric_q() -> NumericQuestion:
    return NumericQuestion(
        question_text="What will US CPI YoY (%) be in January 2027?",
        lower_bound=0.0,
        upper_bound=10.0,
        open_lower_bound=True,
        open_upper_bound=True,
        unit_of_measure="%",
        background_info="BLS CPI-U 12-month percent change.",
        resolution_criteria="Resolves to BLS release.",
        fine_print="",
        id_of_post=1003,
        id_of_question=2003,
        page_url="https://competitions.mantic.com/questions/1003/",
    )


def _make_discrete_q() -> DiscreteQuestion:
    return DiscreteQuestion(
        question_text="What percentage of 2025 hospital discharges were emergency?",
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=False,
        open_upper_bound=False,
        unit_of_measure="%",
        background_info="Public hospital dataset.",
        resolution_criteria="Resolves to percentage in official CSV.",
        fine_print="",
        id_of_post=1004,
        id_of_question=2004,
        page_url="https://competitions.mantic.com/questions/1004/",
    )


def _dist(question: NumericQuestion, values: list[float]) -> NumericDistribution:
    pcts = [10, 20, 40, 60, 80, 90]
    return NumericDistribution.from_question(
        [Percentile(percentile=p / 100.0, value=v) for p, v in zip(pcts, values, strict=True)],
        question,
    )


class _ScriptedClient:
    """Deterministic mock client that records every call to verify isolation and model alternation."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        model: str,
        system_prompt: str,
        messages: list[dict[str, str]],
    ) -> ModelTurnResponse:
        idx = len(self.calls)
        self.calls.append(
            {
                "model": model,
                "system_prompt": system_prompt,
                "messages": [dict(m) for m in messages],
            }
        )
        text = self._responses[idx]
        return ModelTurnResponse(
            text=text,
            model=model,
            provider="openai",
            search_backend="tavily",
            usage=UsageStats(
                input_tokens=500,
                output_tokens=150,
                total_tokens=650,
                web_searches=1,
                estimated_cost_usd=0.003,
            ),
        )


def test_model_slug_resolution() -> None:
    assert resolve_openai_model("gpt-5.6-sol") == "gpt-5.6-sol"
    assert resolve_openai_model("openrouter/openai/gpt-5.5:online") == "gpt-5.5"
    assert resolve_openrouter_model("gpt-5.6-sol") == "openai/gpt-5.6-sol"
    assert resolve_openrouter_model("gpt-5.5") == "openai/gpt-5.5"


def test_binary_agreement_and_aggregation() -> None:
    q = _make_binary_q()
    cfg = DebateConfig(binary_agreement_pp=0.04)

    agreed, dist = predictions_agree(q, 0.40, 0.43, cfg)
    assert agreed is True
    assert dist == pytest.approx(0.03)

    agreed_far, dist_far = predictions_agree(q, 0.40, 0.55, cfg)
    assert agreed_far is False
    assert dist_far == pytest.approx(0.15)

    agg = aggregate_debate_predictions(q, 0.40, 0.60)
    assert agg == pytest.approx(0.50)


def test_mc_agreement_tvd_and_aggregation() -> None:
    q = _make_mc_q()
    cfg = DebateConfig(mc_agreement_tvd=0.05)

    pa = PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name="Alpha", probability=0.50),
            PredictedOption(option_name="Beta", probability=0.30),
            PredictedOption(option_name="Gamma", probability=0.20),
        ]
    )
    pb_close = PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name="Alpha", probability=0.47),
            PredictedOption(option_name="Beta", probability=0.33),
            PredictedOption(option_name="Gamma", probability=0.20),
        ]
    )
    pb_far = PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name="Alpha", probability=0.20),
            PredictedOption(option_name="Beta", probability=0.60),
            PredictedOption(option_name="Gamma", probability=0.20),
        ]
    )

    agreed, tvd = predictions_agree(q, pa, pb_close, cfg)
    assert agreed is True
    assert tvd == pytest.approx(0.03)

    agreed_far, tvd_far = predictions_agree(q, pa, pb_far, cfg)
    assert agreed_far is False
    assert tvd_far == pytest.approx(0.30)

    agg = aggregate_debate_predictions(q, pa, pb_far)
    assert isinstance(agg, PredictedOptionList)
    probs = {po.option_name: po.probability for po in agg.predicted_options}
    assert sum(probs.values()) == pytest.approx(1.0)
    assert probs["Alpha"] == pytest.approx(0.35)
    assert probs["Beta"] == pytest.approx(0.45)
    assert probs["Gamma"] == pytest.approx(0.20)


def test_numeric_and_discrete_agreement_and_aggregation() -> None:
    q = _make_numeric_q()
    cfg = DebateConfig(numeric_agreement_rel=0.12)

    da = _dist(q, [2.0, 2.3, 2.7, 3.1, 3.5, 4.0])
    db_close = _dist(q, [2.1, 2.4, 2.8, 3.2, 3.6, 4.1])
    db_far = _dist(q, [3.0, 3.3, 3.7, 4.1, 4.5, 5.0])

    agreed, rel = predictions_agree(q, da, db_close, cfg)
    assert agreed is True
    assert rel == pytest.approx(0.05)

    agreed_far, rel_far = predictions_agree(q, da, db_far, cfg)
    assert agreed_far is False
    assert rel_far == pytest.approx(0.50)

    agg = aggregate_debate_predictions(q, da, db_far)
    assert isinstance(agg, NumericDistribution)
    pct_map = {round(p.percentile * 100): p.value for p in agg.declared_percentiles}
    assert pct_map[10] == pytest.approx(2.5)
    assert pct_map[90] == pytest.approx(4.5)

    dq = _make_discrete_q()
    parsed = parse_prediction(
        dq,
        '```json\n{"percentiles": {"10": 0.0, "20": 5.0, "40": 15.0, "60": 25.0, "80": 50.0, "90": 100.0}}\n```',
    )
    assert isinstance(parsed, NumericDistribution)
    assert len(parsed.cdf) > 0


async def test_debate_early_agreement_on_round_1() -> None:
    q = _make_binary_q()
    client = _ScriptedClient(
        [
            'Initial reasoning.\n```json\n{"probability": 0.40}\n```',
            'Critic 1 reasoning.\n```json\n{"probability": 0.42}\n```',
        ]
    )
    cfg = DebateConfig(max_rounds=5, binary_agreement_pp=0.04)
    result = await run_debate(q, config=cfg, client=client)

    assert result.agreed is True
    assert result.agreement_round == 1
    assert len(result.rounds) == 1
    assert result.rounds[0].forecaster_update is None
    assert result.aggregated_prediction == pytest.approx(0.41)
    assert result.final_prediction == pytest.approx((0.41 / 0.59) ** 1.2 / (1 + (0.41 / 0.59) ** 1.2))
    assert len(client.calls) == 2
    assert result.total_usage.web_searches == 2


async def test_debate_runs_5_rounds_with_fresh_critics_and_alternating_models() -> None:
    q = _make_binary_q()
    responses = [
        'Initial F0.\n```json\n{"probability": 0.20}\n```',
        'SECRET_CRITIC_TOKEN_R1.\n```json\n{"probability": 0.80}\n```',
        'Updated F1.\n```json\n{"probability": 0.25}\n```',
        'SECRET_CRITIC_TOKEN_R2.\n```json\n{"probability": 0.75}\n```',
        'Updated F2.\n```json\n{"probability": 0.26}\n```',
        'SECRET_CRITIC_TOKEN_R3.\n```json\n{"probability": 0.76}\n```',
        'Updated F3.\n```json\n{"probability": 0.27}\n```',
        'SECRET_CRITIC_TOKEN_R4.\n```json\n{"probability": 0.77}\n```',
        'Updated F4.\n```json\n{"probability": 0.28}\n```',
        'SECRET_CRITIC_TOKEN_R5.\n```json\n{"probability": 0.78}\n```',
        'Updated F5.\n```json\n{"probability": 0.30}\n```',
    ]
    client = _ScriptedClient(responses)
    cfg = DebateConfig(
        forecaster_model="gpt-5.6-sol",
        critic_models=("gpt-5.5", "gpt-5.6-sol"),
        max_rounds=5,
        binary_agreement_pp=0.04,
    )
    result = await run_debate(q, config=cfg, client=client)

    assert result.agreed is False
    assert result.agreement_round is None
    assert len(result.rounds) == 5
    assert result.final_prediction == pytest.approx(0.54)
    assert "final_round_50_50_average" in result.aggregation_method

    critic_calls = [c for c in client.calls if c["system_prompt"] == CRITIC_SYSTEM_PROMPT]
    assert len(critic_calls) == 5
    assert [c["model"] for c in critic_calls] == [
        "gpt-5.5",
        "gpt-5.6-sol",
        "gpt-5.5",
        "gpt-5.6-sol",
        "gpt-5.5",
    ]
    for i, call in enumerate(critic_calls):
        assert len(call["messages"]) == 1
        prompt_text = call["messages"][0]["content"]
        for prev_r in range(1, i + 1):
            assert f"SECRET_CRITIC_TOKEN_R{prev_r}" not in prompt_text

    summary = format_debate_summary(q, result)
    assert "Forecaster vs. Fresh Critic Debate Summary" in summary
    assert "50/50 average" in summary


async def test_debate_provider_fallback_openai_to_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    cfg = DebateConfig(provider_order=("openai", "openrouter"))
    client = DebateWebSearchClient(cfg)

    expected = ModelTurnResponse(
        text='Fallback ok\n```json\n{"probability": 0.55}\n```',
        model="openai/gpt-5.6-sol",
        provider="openrouter",
        search_backend="tavily",
    )
    with (
        patch.object(client, "_complete_openai", new=AsyncMock(side_effect=RuntimeError("openai down"))),
        patch.object(client, "_complete_openrouter", new=AsyncMock(return_value=expected)) as mock_or,
    ):
        resp = await client.complete(
            model="gpt-5.6-sol",
            system_prompt="sys",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert resp.provider == "openrouter"
        assert mock_or.await_count == 1


async def test_forecaster_debate_mode_bypasses_legacy_research() -> None:
    q = _make_binary_q()
    bot = TemplateForecaster(
        publish_reports_to_metaculus=False,
        debate_mode=True,
        debate_config=DebateConfig(max_rounds=2, prediction_markets_enabled=False),
    )
    assert bot.min_forecasters_to_publish == 1
    bot.aggregation_strategy = AggregationStrategy.CONDITIONAL_STACKING

    fake_client = _ScriptedClient(
        [
            'Init.\n```json\n{"probability": 0.60}\n```',
            'Critic.\n```json\n{"probability": 0.62}\n```',
        ]
    )
    with (
        patch.object(
            bot,
            "_prepare_forecast_tasks",
            new=AsyncMock(side_effect=AssertionError("legacy research must not run")),
        ),
        patch("metaculus_bot.debate.DebateWebSearchClient", return_value=fake_client),
    ):
        report = await bot.forecast_question(q)
        expected = (0.61 / 0.39) ** 1.2 / (1 + (0.61 / 0.39) ** 1.2)
        assert report.prediction == pytest.approx(expected)
        assert f"# Forecast: {expected:.1%}" in report.explanation
        assert "**Convergence:**" in report.explanation
        assert report.explanation.startswith("# Forecast:")
        assert "STACKER" not in report.explanation


def test_cli_mantic_enables_debate_and_supports_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py", "--mode", "mantic", "--dry-run"])
    args = _parse_cli_args()
    assert args.run_mode == "mantic"
    assert args.dry_run is True
    assert args.debate is True

    monkeypatch.setattr(sys, "argv", ["main.py", "--mode", "test_questions", "--debate", "--no-publish"])
    args2 = _parse_cli_args()
    assert args2.run_mode == "test_questions"
    assert args2.dry_run is True
    assert args2.debate is True


def test_bot_profiles_load_dual_bot_config_and_token_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    b1 = get_bot_profile("bot_1")
    b2 = get_bot_profile("bot_2")

    assert b1.debate_config.forecaster_model == "gpt-5.6-sol"
    assert b1.debate_config.critic_models == ("gpt-5.6-sol",)
    assert b1.mantic_token_env == "MANTIC_TOKEN"
    assert b1.metaculus_token_env == "METACULUS_TOKEN"

    assert b2.debate_config.forecaster_model == "gpt-5.6-sol"
    assert b2.mantic_token_env == "MANTIC_TOKEN_2"
    assert b1.debate_config.extremize_k == 1.3
    assert b2.debate_config.extremize_k == 1.2
    assert b2.debate_config.critic_models == ("gpt-5.6-sol",)
    assert b2.metaculus_token_env == "METACULUS_TOKEN_2"
    assert b2.debate_config.binary_agreement_pp < b1.debate_config.binary_agreement_pp

    monkeypatch.setenv("METACULUS_TOKEN", "tok-1")
    monkeypatch.setenv("METACULUS_TOKEN_2", "tok-2")
    activate_bot_metaculus_token(b2)
    assert os.environ["METACULUS_TOKEN"] == "tok-2"


def test_brief_comment_is_concise() -> None:
    q = _make_binary_q()
    turn0 = DebateTurn(
        role="forecaster",
        round_num=0,
        model="gpt-5.6-sol",
        provider="openai",
        search_backend="tavily",
        prediction=0.40,
        reasoning="Recent BLS revisions and market pricing imply moderate odds of Event X. Detailed analysis follows.",
        usage=UsageStats(total_tokens=500, web_searches=1),
    )
    critic1 = DebateTurn(
        role="critic",
        round_num=1,
        model="gpt-5.5",
        provider="openai",
        search_backend="tavily",
        prediction=0.42,
        reasoning="Agree closely after checking base rates.",
        usage=UsageStats(total_tokens=450, web_searches=1),
    )
    res = DebateResult(
        question_type="binary",
        initial_turn=turn0,
        rounds=[DebateRound(round_num=1, critic_turn=critic1, agreed_after_critic=True, distance_after_critic=0.02)],
        agreed=True,
        agreement_round=1,
        final_prediction=0.41,
        final_distance=0.02,
        aggregation_method="agreed_midpoint_round_1",
        total_usage=UsageStats(total_tokens=950, web_searches=2),
    )
    comment = format_brief_debate_comment(q, res, bot_id="bot_1")
    assert comment == (
        "# Forecast: 41.0%\n\n"
        "**Key drivers:** Recent BLS revisions and market pricing imply moderate odds of Event X.\n\n"
        "**Convergence:** Debate (Tudeap) converged in Round 1 (distance 0.020; 2 Tavily searches)."
    )

    assert len(comment) < 600

    disagreement = dataclasses.replace(res, agreed=False, agreement_round=None)
    comment = format_brief_debate_comment(q, disagreement, bot_id="bot_2", display_name="Custom")
    assert "**Convergence:** Debate (Custom) completed 1 rounds without full agreement;" in comment
    assert "gpt-5.6-sol" not in comment


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        (
            "These are the main factors behind the forecast:\n"
            "Recent economic data show inflation falling steadily. Markets reacted positively.",
            "Recent economic data show inflation falling steadily.",
        ),
        (
            "The U.S. economy grew by 2.5 percent last quarter. Employment also increased.",
            "The U.S. economy grew by 2.5 percent last quarter.",
        ),
        (
            "**Key drivers:** Supply remains limited across several major markets! Prices may change.",
            "Supply remains limited across several major markets!",
        ),
        ("Supply remains limited across several major markets", "Supply remains limited across several major markets."),
    ],
)
def test_key_drivers_are_one_sentence(reasoning: str, expected: str) -> None:
    assert _extract_key_drivers_one_line(reasoning) == expected


async def test_out_of_range_numeric_forecast_retries_with_bounds() -> None:
    q = _make_numeric_q()
    invalid = (
        "Too high."
        + chr(10)
        + json.dumps({"percentiles": {"10": 14, "20": 21, "40": 30, "60": 39, "80": 54, "90": 70}})
    )
    corrected = json.dumps({"percentiles": {"10": 2, "20": 3, "40": 4, "60": 6, "80": 8, "90": 9}})
    client = _ScriptedClient([invalid, corrected])
    _, pred = await _call_and_parse(
        client=client,
        question=q,
        model="test-model",
        system_prompt="system",
        messages=[{"role": "user", "content": "q"}],
    )
    assert isinstance(pred, NumericDistribution)
    assert pred.declared_percentiles[0].value == 2
    retry = client.calls[1]["messages"][-1]["content"]
    assert "bounds are 0.0 to 10.0" in retry
    assert "No declared percentiles are within the range" in retry


@pytest.mark.parametrize("values", [[14, 21, 30, 39, 54, 70], [-70, -54, -39, -30, -21, -14]])
async def test_persistently_extreme_numeric_forecast_uses_nearest_open_edge(values: list[float]) -> None:
    q = _make_numeric_q()
    invalid = json.dumps({"percentiles": {str(p): v for p, v in zip([10, 20, 40, 60, 80, 90], values, strict=True)}})
    client = _ScriptedClient([invalid, invalid])
    _, pred = await _call_and_parse(
        client=client,
        question=q,
        model="test-model",
        system_prompt="system",
        messages=[{"role": "user", "content": "q"}],
    )
    assert isinstance(pred, NumericDistribution)
    if values[0] > 10:
        assert all(10 <= p.value <= 12.5 for p in pred.declared_percentiles)
    else:
        assert all(-2.5 <= p.value <= 0 for p in pred.declared_percentiles)


async def test_repeated_unparseable_numeric_forecast_still_fails() -> None:
    client = _ScriptedClient(["not json", "still not json"])
    with pytest.raises(ValueError, match="Could not extract JSON"):
        await _call_and_parse(
            client=client,
            question=_make_numeric_q(),
            model="test-model",
            system_prompt="system",
            messages=[{"role": "user", "content": "q"}],
        )
