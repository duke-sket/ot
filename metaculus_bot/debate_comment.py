"""First-person forecast comments with a research summary and the models used."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlparse

import json_repair
from forecasting_tools import (
    BinaryQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    PredictedOptionList,
)
from forecasting_tools.data_models import binary_report as _binary_report  # noqa: F401
from forecasting_tools.data_models import forecast_report
from forecasting_tools.data_models import multiple_choice_report as _multiple_choice_report  # noqa: F401
from forecasting_tools.data_models import numeric_report as _numeric_report  # noqa: F401
from pydantic import field_validator

if TYPE_CHECKING:
    from metaculus_bot.debate import DebateResult, PredictionValue

PROSE_COMMENT_INSTRUCTIONS = (
    "\n\nIn addition to the forecast and evidence_strength, include these string fields in the SAME final JSON object:\n"
    '- "drivers": one sentence of at most 30 words beginning "My estimate is primarily driven by", '
    "stating the substantive factors behind your estimate.\n"
    '- "research_summary": 2 to 3 concise sentences, at most 80 words, summarizing the actual evidence found '
    "in your Tavily results, the prediction-market snapshot, and the question. Include specific key facts, "
    "base rates, market prices, dates, and named sources where available. Combine evidence from the earlier "
    "research you were given when useful. Do not invent facts or sources. Do not describe the debate or "
    "mention agreeing with or rejecting the critic.\n"
    "The final forecast will combine several estimates after your response, so do not repeat your own "
    "predicted numbers in these two fields."
)
BINARY_EVENT_INSTRUCTION = (
    '\n- "event": the positive resolution outcome rewritten as a grammatical clause that completes '
    '"I forecast a 17.2% chance that ...", without final punctuation. '
    'For example, "Will Event X occur before May?" becomes "Event X will occur before May".'
)

_META = re.compile(
    r"\b(critic(?:'s|s)?|forecaster(?:'s)?|debate|objection|counterargument)\b"
    r"|\bI (?:accept|agree|concede)\b"
    r"|\bbot_[12]\b",
    re.IGNORECASE,
)


def prompt_for_comment(prompt: str, question: MetaculusQuestion, style: str) -> str:
    if style != "prose":
        return prompt
    return prompt + prose_instructions(question)


def prose_instructions(question: MetaculusQuestion) -> str:
    return PROSE_COMMENT_INSTRUCTIONS + (BINARY_EVENT_INSTRUCTION if isinstance(question, BinaryQuestion) else "")


def _sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\u201c(])", text)
    out: list[str] = []
    for part in parts:
        if out and re.search(
            r"(?:\b(?:U\.S|U\.K|Mr|Mrs|Ms|Dr|St|vs|etc|Inc|No|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)|\be\.g|\bi\.e)\.$",
            out[-1],
            re.IGNORECASE,
        ):
            out[-1] += " " + part
        else:
            out.append(part)
    return out


def _clean(value: Any) -> str:
    if isinstance(value, list):
        value = " ".join(str(v) for v in value if isinstance(v, str))
    if not isinstance(value, str):
        return ""
    value = re.sub(r"\bbot_[12]\b", "", value)
    value = re.sub(r"[#*" + re.escape(chr(96)) + "]+", "", value)
    return " ".join(value.split()).strip()


def _limit(sentences: list[str], max_words: int) -> str:
    chosen: list[str] = []
    count = 0
    for original in sentences:
        sentence = original
        words = sentence.split()
        if not words:
            continue
        if count + len(words) > max_words:
            if not chosen:
                shortened = " ".join(words[:max_words]).rstrip(" ,;:-")
                chosen.append(shortened + ".")
            break
        if not re.search(r"[.!?][\"')\u201d]?$", sentence):
            sentence = sentence.rstrip(" ,;:-") + "."
        chosen.append(sentence)
        count += len(words)
    return " ".join(chosen)


def _object(text: str) -> dict[str, Any]:
    fence = re.escape(chr(96) * 3)
    blocks = re.findall(fence + r"(?:json)?\s*(\{.*?\})\s*" + fence, text, re.DOTALL | re.IGNORECASE)
    if not blocks and "{" in text and "}" in text:
        blocks = [text[text.find("{") : text.rfind("}") + 1]]
    for raw in reversed(blocks):
        parsed = json_repair.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    return {}


def _prose_sentences(reasoning: str) -> list[str]:
    fence = re.escape(chr(96) * 3)
    cleaned = re.sub(fence + r".*?" + fence, "", reasoning, flags=re.DOTALL)
    out: list[str] = []
    for raw in cleaned.splitlines():
        line = raw.strip()
        if not line or line.startswith(("{", '"', "}")):
            continue
        line = line.split('{"', 1)[0]
        line = _clean(re.sub(r"^\s*(?:[-]|\d+[.)])\s+", "", line))
        out.extend(
            sentence
            for sentence in _sentences(line)
            if len(sentence.split()) >= 5 and not sentence.endswith(":") and not _META.search(sentence)
        )
    return out


def _number(value: float) -> str:
    a = abs(value)
    if a >= 1000:
        text = f"{value:,.1f}"
    elif a >= 1 or a == 0:
        text = f"{value:.1f}"
    elif a >= 0.01:
        text = f"{value:.2f}"
    else:
        text = f"{value:.3g}"
    if "." in text and "e" not in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _unit(question: NumericQuestion) -> str:
    unit = (question.unit_of_measure or "").strip()
    if unit:
        return unit
    title = question.question_text.lower()
    if "(%)" in title or title.startswith(("what percentage", "what percent", "what share")):
        return "%"
    return ""


def _with_unit(value: float, unit: str) -> str:
    low = unit.lower()
    if low in {"year", "years a.d."}:
        return str(round(value))
    number = _number(value)
    if low in {"%", "percent", "percentage", "percent (%)"}:
        return number + "%"
    if low in {"$", "usd", "us dollars", "dollars"}:
        return ("-$" + number[1:] if number.startswith("-") else "$" + number) + (" USD" if low == "usd" else "")
    if unit in {"€", "£", "₦"}:
        return ("-" + unit + number[1:]) if number.startswith("-") else unit + number
    if low in {"°c", "°f", "c", "f"} and unit != "C":
        return number + unit
    if low == "°":
        return number + unit
    return f"{number} {unit}" if unit else number


def distribution_quantile(dist: NumericDistribution, target: float) -> float:
    """Read a quantile from the full CDF that is submitted to the platform."""
    cdf = dist.get_cdf()
    if target <= cdf[0].percentile:
        return float(cdf[0].value)
    for left, right in pairwise(cdf):
        if left.percentile <= target <= right.percentile:
            width = right.percentile - left.percentile
            if width <= 0:
                return float(right.value)
            fraction = (target - left.percentile) / width
            lo, hi = float(left.value), float(right.value)
            zp = dist.zero_point
            if zp is not None and lo > zp and hi > zp:
                return float(zp + math.exp(math.log(lo - zp) + fraction * (math.log(hi - zp) - math.log(lo - zp))))
            return lo + fraction * (hi - lo)
    return float(cdf[-1].value)


def _binary_event(question: MetaculusQuestion) -> str | None:
    title = " ".join(question.question_text.split()).rstrip("?").strip()
    match = re.match(r"^(Will|Would|Can|Could|Should)\s+(.+)$", title, re.IGNORECASE)
    if match:
        modal = match.group(1).lower()
        rest = match.group(2)
        # Move the modal after a short subject only when the verb boundary is clear.
        tokens = rest.split()
        verbs = {
            "be",
            "have",
            "happen",
            "occur",
            "win",
            "reach",
            "exceed",
            "become",
            "pass",
            "fall",
            "rise",
            "increase",
            "decrease",
            "remain",
            "launch",
            "announce",
            "sign",
            "release",
            "end",
            "start",
            "close",
            "open",
            "hit",
            "drop",
            "grow",
            "return",
            "approve",
            "elect",
            "report",
            "publish",
        }
        for i in range(1, min(len(tokens), 12)):
            if tokens[i].lower() in verbs:
                return " ".join([*tokens[:i], modal, *tokens[i:]])
    match = re.match(r"^(Is|Are|Was|Were)\s+(.+)$", title, re.IGNORECASE)
    if match and len(match.group(2).split()) >= 2:
        first, rest = match.group(2).split(" ", 1)
        if first.lower() not in {"the", "a", "an", "there"}:
            return f"{first} {match.group(1).lower()} {rest}"
    return None


def _multiple_choice(pred: PredictedOptionList) -> str:
    options = sorted(pred.predicted_options, key=lambda o: o.probability, reverse=True)
    if not options:
        return "I forecast no specific outcome because no options were available."
    top = options[0].probability
    tied = [o for o in options if abs(o.probability - top) < 0.0005]
    if len(tied) > 1:
        names = ", ".join(o.option_name for o in tied[:-1]) + " and " + tied[-1].option_name
        return f"I forecast {names} as equally likely leading outcomes, with a {top * 100:.1f}% chance each."
    first = f"I forecast {options[0].option_name} as the most likely outcome, with a {top * 100:.1f}% chance"
    if len(options) > 1:
        second = options[1]
        return first + f", followed by {second.option_name} at {second.probability * 100:.1f}%."
    return first + "."


def _opening(question: MetaculusQuestion, pred: PredictionValue, event: str) -> str:
    if isinstance(question, BinaryQuestion) and isinstance(pred, (int, float)):
        chance = float(pred) * 100
        clause = event.rstrip(". ").strip() or _binary_event(question)
        if clause:
            clause = re.sub(r"^that\s+", "", clause, flags=re.IGNORECASE)
            return f"I forecast a {chance:.1f}% chance that {clause}."
        title = " ".join(question.question_text.split()).rstrip("?")
        return f'I forecast a {chance:.1f}% chance of "yes" for the question "{title}".'
    if isinstance(question, MultipleChoiceQuestion) and isinstance(pred, PredictedOptionList):
        return _multiple_choice(pred)
    if isinstance(question, NumericQuestion) and isinstance(pred, NumericDistribution):
        unit = _unit(question)
        low, median, high = (_with_unit(distribution_quantile(pred, p), unit) for p in (0.1, 0.5, 0.9))
        return f"I forecast a median of {median}, with the 10th percentile at {low} and the 90th percentile at {high}."
    if getattr(pred, "is_date", False) and isinstance(pred, NumericDistribution):
        dates = [
            datetime.fromtimestamp(distribution_quantile(pred, p), UTC).strftime("%B %d, %Y").replace(" 0", " ")
            for p in (0.1, 0.5, 0.9)
        ]
        return f"I forecast a median date of {dates[1]}, with the 10th percentile at {dates[0]} and the 90th percentile at {dates[2]}."
    return f"I forecast {pred}."


def _source_name(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host.removeprefix("www.")


def _retrieved_sentences(result: DebateResult) -> list[str]:
    out: list[str] = []
    for item in result.search_results:
        content = _clean(item.get("content", ""))
        snippets = [s for s in _sentences(content) if len(s.split()) >= 6 and not _META.search(s)]
        if not snippets:
            continue
        source = _source_name(str(item.get("url", ""))) or _clean(item.get("title", "")) or "a retrieved source"
        date = str(item.get("published_date", "")).strip()
        label = f"{source} ({date})" if date and len(date) <= 32 else source
        snippet = _limit([snippets[0]], 28)
        out.append(f"{label} reported: {snippet}")
        if len(out) >= 2:
            break
    return out


def _market_available(snapshot: str) -> bool:
    return bool(snapshot.strip()) and not snapshot.strip().startswith("No sufficiently relevant market among")


def _driver(objects: list[dict[str, Any]], fallback: list[str]) -> str:
    for obj in objects:
        sentences = [s for s in _sentences(_clean(obj.get("drivers"))) if not _META.search(s)]
        if sentences:
            return _limit([sentences[0]], 35)
    return _limit(fallback[:1], 35) or "I found limited evidence on which to base this estimate."


def _research(objects: list[dict[str, Any]], fallback: list[str], result: DebateResult) -> str:
    for obj in objects:
        sentences = [s for s in _sentences(_clean(obj.get("research_summary"))) if not _META.search(s)]
        if sentences:
            return _limit(sentences[:3], 80)
    retrieved = _retrieved_sentences(result)
    combined: list[str] = []
    # Prefer actual retrieved evidence together with the debate's factual reasoning.
    for s in [*fallback[:2], *retrieved[:2], *fallback[2:4]]:
        if s not in combined:
            combined.append(s)
    market = [
        _clean(line)
        for line in result.market_snapshot.splitlines()
        if "%" in line and re.search(r"polymarket|kalshi|manifold|predictit", line, re.IGNORECASE)
    ]
    if market and _market_available(result.market_snapshot):
        combined = [*combined[:2], _limit([market[0].replace("|", " ")], 25)]
    return (
        _limit(combined[:3], 80)
        or "The available research did not provide additional verified evidence beyond the question details."
    )


def format_prose_debate_comment(
    question: MetaculusQuestion,
    result: DebateResult,
    *,
    prediction: PredictionValue | None = None,
) -> str:
    """Render the first-person comment from the final forecast."""
    turns = [result.initial_turn]
    for rnd in result.rounds:
        turns.append(rnd.critic_turn)
        if rnd.forecaster_update is not None:
            turns.append(rnd.forecaster_update)

    forecaster_turns = [t for t in reversed(turns) if t.role == "forecaster"]
    critic_turns = [t for t in reversed(turns) if t.role == "critic"]
    ordered = [*forecaster_turns, *critic_turns]
    objects = [_object(t.reasoning) for t in ordered]
    fallback: list[str] = []
    for turn in ordered:
        for sentence in _prose_sentences(turn.reasoning):
            if sentence not in fallback:
                fallback.append(sentence)

    # The critic sees the forecaster's research, so its summary often covers both searches.
    research_objects = objects
    if result.rounds and result.rounds[-1].agreed_after_critic:
        research_objects = [
            objects[len(forecaster_turns)],
            *objects[: len(forecaster_turns)],
            *objects[len(forecaster_turns) + 1 :],
        ]

    event = next((e for obj in objects if (e := _clean(obj.get("event")))), "")
    pred = result.final_prediction if prediction is None else prediction
    opening = _opening(question, pred, event)
    driver = _driver(objects, fallback)
    research = _research(
        research_objects,
        [s for s in fallback if s != fallback[0]]
        if len(fallback) > 1 and not any(obj.get("drivers") for obj in objects)
        else fallback,
        result,
    )

    models = list(dict.fromkeys(t.model.removeprefix("openrouter/").removeprefix("openai/") for t in turns if t.model))
    sources: list[str] = []
    if result.total_usage.web_searches > 0 or result.search_results:
        sources.append("Tavily")
    if _market_available(result.market_snapshot):
        sources.append("prediction markets")
    model_line = f"**Models used:** {', '.join(models)}"
    if sources:
        model_line += f". Research sources: {' and '.join(sources)}."
    return f"{opening} {driver}\n\n## Research summary\n\n{research}\n\n{model_line}"


def allow_prose_report_explanations() -> None:
    """Let forecasting-tools store the new prose comments; the rest still need a heading."""
    base = forecast_report.ForecastReport
    if getattr(base, "_allows_prose_explanations", False):
        return

    def validate_explanation_starts_with_hash(cls: type, v: str) -> str:
        text = v.strip()
        prose = (
            text.startswith("I forecast ") and "\n\n## Research summary\n\n" in text and "\n\n**Models used:**" in text
        )
        if not text.startswith("#") and not prose:
            raise ValueError("Explanation must start with a '#' character")
        return v

    classes: list[Any] = [base]
    for cls in classes:
        classes.extend(sub for sub in cls.__subclasses__() if sub not in classes)
    for cls in classes:
        decorator = cls.__pydantic_decorators__.field_validators.get("validate_explanation_starts_with_hash")
        if decorator is not None:
            decorator.func = classmethod(validate_explanation_starts_with_hash).__get__(None, cls)
        cls.validate_explanation_starts_with_hash = field_validator("explanation")(
            validate_explanation_starts_with_hash
        )
    for cls in classes:
        cls.model_rebuild(force=True)
    cast(Any, base)._allows_prose_explanations = True
