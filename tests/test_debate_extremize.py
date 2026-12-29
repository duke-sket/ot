import json
import math
from pathlib import Path
from typing import Any

import pytest
from forecasting_tools import MultipleChoiceQuestion, NumericDistribution, PredictedOption, PredictedOptionList

from metaculus_bot.bot_profiles import get_bot_profile, load_bot_profiles
from metaculus_bot.debate import (
    CRITIC_SYSTEM_PROMPT,
    FORECASTER_SYSTEM_PROMPT,
    DebateConfig,
    build_critic_prompt,
    effective_extremize_k,
    extremize_debate_prediction,
    run_debate,
)
from metaculus_bot.numeric.out_of_range_floor import floor_published_tails, tail_floor_for_platform
from tests.test_debate import _dist, _make_binary_q, _make_mc_q, _make_numeric_q, _ScriptedClient


def _rated(p: float, level: str) -> str:
    return (
        "The available evidence favors this forecast."
        + chr(10)
        + json.dumps({"probability": p, "evidence_strength": level})
    )


def _mc(values: list[float]) -> tuple[MultipleChoiceQuestion, PredictedOptionList]:
    q = _make_mc_q()
    names = [f"Option {i}" for i in range(len(values))]
    q = q.model_copy(update={"options": names})
    return q, PredictedOptionList(
        predicted_options=[PredictedOption(option_name=n, probability=p) for n, p in zip(names, values, strict=True)]
    )


def _values(pred: Any) -> list[float]:
    assert isinstance(pred, PredictedOptionList)
    return [o.probability for o in pred.predicted_options]


@pytest.mark.parametrize("k", [1.0, 1.2, 1.3])
def test_binary_log_odds_extremizing(k: float) -> None:
    q = _make_binary_q()
    out = extremize_debate_prediction(q, 0.7, k)
    expected = 1 / (1 + math.exp(-k * math.log(0.7 / 0.3)))
    assert out == pytest.approx(expected)
    assert extremize_debate_prediction(q, 0.3, k) == pytest.approx(1 - expected)
    assert extremize_debate_prediction(q, 0.5, k) == pytest.approx(0.5)


@pytest.mark.parametrize(("before", "after"), [(0.0, 0.02), (0.01, 0.02), (0.99, 0.98), (1.0, 0.98)])
@pytest.mark.parametrize("k", [1.0, 1.3])
def test_binary_final_is_clamped(before: float, after: float, k: float) -> None:
    assert extremize_debate_prediction(_make_binary_q(), before, k) == pytest.approx(after)


def test_multiple_choice_power_scaling() -> None:
    q, pred = _mc([0.6, 0.3, 0.1])
    out = _values(extremize_debate_prediction(q, pred, 1.3))
    raw = [p**1.3 for p in [0.6, 0.3, 0.1]]
    assert out == pytest.approx([p / sum(raw) for p in raw])
    assert sum(out) == pytest.approx(1.0)


def test_multiple_choice_floor_and_normalization() -> None:
    q, pred = _mc([0.8, 0.18, 0.012, 0.007, 0.001])
    out = _values(extremize_debate_prediction(q, pred, 1.3))
    assert sum(out) == pytest.approx(1.0)
    assert min(out) >= 0.01 - 1e-12
    assert out == sorted(out, reverse=True)
    assert out[0] < 0.99

    unsharpened = _values(extremize_debate_prediction(q, pred, 1.0))
    assert sum(unsharpened) == pytest.approx(1.0)
    assert min(unsharpened) >= 0.01 - 1e-12

    many_q, many = _mc([1 / 120] * 120)
    assert _values(extremize_debate_prediction(many_q, many, 1.3)) == pytest.approx([1 / 120] * 120)


def test_numeric_narrows_around_median_and_keeps_tail_floors() -> None:
    q = _make_numeric_q()
    original = _dist(q, [1, 2, 4, 6, 8, 9])
    out = extremize_debate_prediction(q, original, 1.3)
    assert isinstance(out, NumericDistribution)
    values = [p.value for p in out.declared_percentiles]
    scale = 1 / 1.15
    assert values == pytest.approx([5 + (v - 5) * scale for v in [1, 2, 4, 6, 8, 9]])
    assert values == sorted(values)
    assert extremize_debate_prediction(q, original, 1.0) is original

    floored = floor_published_tails(out, q)
    cdf = [p.percentile for p in floored.distribution.get_cdf()]
    floor = tail_floor_for_platform(q)
    assert floor > 0
    assert cdf[0] >= floor - 1e-6
    assert 1 - cdf[-1] >= floor - 1e-6

    q = q.model_copy(update={"open_lower_bound": False, "open_upper_bound": False})
    closed = _dist(q, [0.5, 1, 2, 3, 4, 9])
    narrowed = extremize_debate_prediction(q, closed, 1.3)
    assert isinstance(narrowed, NumericDistribution)
    assert all(q.lower_bound < p.value < q.upper_bound for p in narrowed.declared_percentiles)


@pytest.mark.parametrize(
    ("forecaster", "critic", "expected"),
    [
        ("strong", "strong", 1.3),
        ("strong", "moderate", 1.2),
        ("strong", "weak", 1.0),
        ("weak", "weak", 1.0),
    ],
)
def test_k_scales_with_evidence(forecaster: str, critic: str, expected: float) -> None:
    k = effective_extremize_k(
        DebateConfig(extremize_k=1.3),
        agreed=True,
        agreement_round=1,
        forecaster_reasoning=_rated(0.7, forecaster),
        critic_reasoning=_rated(0.7, critic),
    )
    assert k == pytest.approx(expected)


def test_no_agreement_late_agreement_and_missing_ratings() -> None:
    cfg = DebateConfig(extremize_k=1.3)
    strong = _rated(0.7, "strong")
    assert (
        effective_extremize_k(
            cfg, agreed=False, agreement_round=None, forecaster_reasoning=strong, critic_reasoning=strong
        )
        == 1.0
    )
    late = effective_extremize_k(
        cfg, agreed=True, agreement_round=4, forecaster_reasoning=strong, critic_reasoning=strong
    )
    assert late == pytest.approx(1.15)
    missing = effective_extremize_k(
        cfg, agreed=True, agreement_round=1, forecaster_reasoning="{}", critic_reasoning="{}"
    )
    assert missing == pytest.approx(1.2)


async def test_full_debate_extremizes_after_aggregation() -> None:
    q = _make_binary_q()
    client = _ScriptedClient([_rated(0.70, "strong"), _rated(0.72, "strong")])
    result = await run_debate(q, config=DebateConfig(extremize_k=1.3), client=client)
    assert result.aggregated_prediction == pytest.approx(0.71)
    assert result.extremize_k == pytest.approx(1.3)
    assert isinstance(result.final_prediction, float)
    assert result.final_prediction == pytest.approx(extremize_debate_prediction(q, 0.71, 1.3))


def test_per_bot_extremize_config(tmp_path: Path) -> None:
    assert get_bot_profile("bot_1").debate_config.extremize_k == 1.3
    assert get_bot_profile("bot_2").debate_config.extremize_k == 1.2

    path = tmp_path / "bots.toml"
    path.write_text("[bots.bot_1]" + chr(10) + "extremize_k = 1.0" + chr(10))
    assert load_bot_profiles(path)["bot_1"].debate_config.extremize_k == 1.0


@pytest.mark.parametrize("value", ["0.9", "2.5", "nan", "inf", "true"])
def test_invalid_extremize_config_is_rejected(tmp_path: Path, value: str) -> None:
    path = tmp_path / "bots.toml"
    path.write_text("[bots.bot_1]" + chr(10) + f"extremize_k = {value}" + chr(10))
    with pytest.raises(ValueError, match="extremize_k"):
        load_bot_profiles(path)


def test_prompts_require_anchors_and_justified_middle_forecasts() -> None:
    for prompt in (FORECASTER_SYSTEM_PROMPT, CRITIC_SYSTEM_PROMPT):
        assert "liquid prediction market" in prompt
        assert "clear base rate" in prompt
        assert "3% or 97%" in prompt
        assert "between 30% and 70%" in prompt
        assert "specific reason the evidence is genuinely balanced" in prompt
    assert "Check specifically" in CRITIC_SYSTEM_PROMPT
    q = _make_binary_q()
    critic = build_critic_prompt(q, 0.45, "Unclear.")
    assert "Proposed forecast: 45.0%" in critic
