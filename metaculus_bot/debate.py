"""Forecaster-vs-critic debate engine with web/news search only.

Implements the iterative adversarial debate forecasting methodology:
1. A forecaster model makes an initial forecast with reasoning.
2. Up to ``max_rounds`` (default 5) debate rounds follow:
   - A **fresh critic** (new context containing ONLY the question and the forecaster's
     current forecast + reasoning, with zero prior critic transcripts) independently
     researches the question, critiques the forecast, and proposes its own number.
   - If forecaster and critic roughly agree (within configurable per-question-type
     thresholds), the debate terminates early at their agreed midpoint.
   - Otherwise, the forecaster sees the critic's critique and proposed number, can
     search again, and updates its forecast.
3. If they still do not agree after ``max_rounds``, the final prediction is the
   50/50 average of the final forecaster and final critic predictions.

Every model call in the debate (forecaster and critic alike) has access ONLY to web/news
search — Tavily news/web search via a single ``tavily_search`` function tool when
``TAVILY_API_KEY`` is configured, with automatic fallback to native model web search
(OpenAI Responses API ``web_search`` or OpenRouter ``:online``) — and NO other tools.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import pairwise
from typing import Any, Literal, Protocol, cast
from urllib.parse import urlparse

import aiohttp
import json_repair
import openai
from forecasting_tools import (
    BinaryQuestion,
    DiscreteQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    ReasonedPrediction,
)
from forecasting_tools.forecast_bots.forecast_bot import ResearchWithPredictions

from metaculus_bot.constants import MANTIC_HOST
from metaculus_bot.debate_comment import format_prose_debate_comment, prompt_for_comment, prose_instructions
from metaculus_bot.debate_free_fallback import (
    FREE_PROVIDER,
    PROVIDER_ERRORS,
    DebateModelsUnavailableError,
    FreeModel,
    check_embedded_error,
    error_status,
    forced_free_fallback,
    free_model_blocked,
    get_fallback_state,
    get_free_models,
    is_exhaustion_error,
    mark_exhausted,
    order_free_models,
    remember_free_failure,
)
from metaculus_bot.probabilistic_tools.aggregation import satopaa_extremize

logger = logging.getLogger(__name__)

ProviderName = Literal["openai", "openrouter"]
SearchTopic = Literal["news", "general"]
PredictionValue = float | PredictedOptionList | NumericDistribution

STANDARD_PERCENTILES: tuple[int, ...] = (10, 20, 40, 60, 80, 90)

# Approximate USD per 1M tokens for OpenAI direct cost estimation when provider omits cost.
# OpenRouter responses include exact USD cost directly in usage.cost.
_APPROX_PRICE_PER_M_TOKENS: dict[str, tuple[float, float]] = {
    "gpt-5.6-sol": (2.50, 15.00),
}

_MODEL_TO_OPENROUTER: dict[str, str] = {
    "gpt-5.6-sol": "openai/gpt-5.6-sol",
}

DEFAULT_FREE_FALLBACK_MODELS: tuple[str, ...] = ("z-ai/glm-5.3:free",)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

TAVILY_FUNCTION_SCHEMA: dict[str, Any] = {
    "name": "tavily_search",
    "description": (
        "Search current news and web sources via Tavily. Use topic='news' for recent "
        "events, announcements, economic releases, and breaking developments, or "
        "topic='general' for reference data, official reports, and historical base rates."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Concise search query.",
            },
            "topic": {
                "type": "string",
                "enum": ["news", "general"],
                "description": "Search index: 'news' (default) for recent news or 'general' for web/reference.",
            },
            "time_range": {
                "type": "string",
                "enum": ["day", "week", "month", "year"],
                "description": "Optional recency filter.",
            },
        },
        "required": ["query"],
    },
}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid float for %s=%r; using default %s", name, raw, default)
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid int for %s=%r; using default %s", name, raw, default)
        return default


def _env_provider_order(default: tuple[ProviderName, ...] = ("openai", "openrouter")) -> tuple[ProviderName, ...]:
    raw = os.environ.get("DEBATE_PROVIDER_ORDER", "").strip()
    if not raw:
        return default
    parsed: list[ProviderName] = []
    for part in raw.split(","):
        p = part.strip().lower()
        if p == "openai":
            parsed.append("openai")
        elif p == "openrouter":
            parsed.append("openrouter")
    return tuple(parsed) if parsed else default


@dataclass(frozen=True)
class DebateConfig:
    """Configurable parameters for the forecaster-vs-critic debate."""

    bot_id: str = "bot_1"
    forecaster_model: str = "gpt-5.6-sol"
    critic_models: tuple[str, ...] = ("gpt-5.6-sol",)
    max_rounds: int = 5
    provider_order: tuple[ProviderName, ...] = ("openai", "openrouter")
    # Agreement thresholds per question type
    binary_agreement_pp: float = 0.04  # 4 percentage points (|p_f - p_c| <= 0.04)
    mc_agreement_tvd: float = 0.05  # Total variation distance <= 0.05
    numeric_agreement_rel: float = 0.12  # Mean percentile diff / P10-P90 width <= 0.12
    # Search settings (web/news search ONLY; no other tools)
    tavily_enabled: bool = True
    prediction_markets_enabled: bool = True
    tavily_default_topic: SearchTopic = "news"
    tavily_max_results: int = 4
    max_search_calls_per_turn: int = 1
    request_timeout_s: float = 180.0
    # Maximum sharpening of the final aggregate; 1.0 disables sharpening.
    extremize_k: float = 1.3
    # Ordered free OpenRouter models used after paid providers run out of credit or quota.
    free_fallback_models: tuple[str, ...] = DEFAULT_FREE_FALLBACK_MODELS
    # Set by the CLI for the active bot and platform.
    display_name: str = ""
    comment_style: str = "brief"

    def __post_init__(self) -> None:
        k = self.extremize_k
        if isinstance(k, bool) or not isinstance(k, (int, float)) or not math.isfinite(k) or not 1.0 <= k <= 2.0:
            raise ValueError(f"extremize_k must be a number between 1.0 and 2.0 (got {k!r})")
        if self.max_search_calls_per_turn != 1:
            raise ValueError("max_search_calls_per_turn must be 1")
        if (
            isinstance(self.tavily_max_results, bool)
            or not isinstance(self.tavily_max_results, int)
            or not 1 <= self.tavily_max_results <= 5
        ):
            raise ValueError("tavily_max_results must be an integer between 1 and 5")
        if self.comment_style not in ("brief", "prose"):
            raise ValueError(f"comment_style must be 'brief' or 'prose' (got {self.comment_style!r})")
        models: Any = self.free_fallback_models
        if not isinstance(models, tuple) or any(
            not isinstance(m, str) or not m.endswith(":free") or len(m) <= len(":free") for m in models
        ):
            raise ValueError("free_fallback_models must be a list of OpenRouter model ids ending in ':free'")

    @classmethod
    def from_env(cls) -> DebateConfig:
        forecaster = os.environ.get("DEBATE_FORECASTER_MODEL", "").strip() or "gpt-5.6-sol"
        critics_raw = os.environ.get("DEBATE_CRITIC_MODELS", "").strip()
        critic_models = (
            tuple(m.strip() for m in critics_raw.split(",") if m.strip()) if critics_raw else ("gpt-5.6-sol",)
        )
        tavily_flag = os.environ.get("DEBATE_TAVILY_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}
        pm_flag = os.environ.get("PREDICTION_MARKETS_ENABLED", "true").strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        return cls(
            bot_id=os.environ.get("BOT_ID", "").strip() or "bot_1",
            forecaster_model=forecaster,
            critic_models=critic_models,
            max_rounds=max(1, _env_int("DEBATE_MAX_ROUNDS", 5)),
            provider_order=_env_provider_order(),
            binary_agreement_pp=_env_float("DEBATE_BINARY_AGREEMENT_PP", 0.04),
            mc_agreement_tvd=_env_float("DEBATE_MC_AGREEMENT_TVD", 0.05),
            numeric_agreement_rel=_env_float("DEBATE_NUMERIC_AGREEMENT_REL", 0.12),
            tavily_enabled=tavily_flag,
            prediction_markets_enabled=pm_flag,
            max_search_calls_per_turn=1,
            extremize_k=_env_float("DEBATE_EXTREMIZE_K", 1.3),
        )


@dataclass
class UsageStats:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    web_searches: int = 0
    estimated_cost_usd: float = 0.0

    def add(self, other: UsageStats) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.total_tokens += other.total_tokens
        self.web_searches += other.web_searches
        self.estimated_cost_usd += other.estimated_cost_usd


@dataclass
class ModelTurnResponse:
    text: str
    model: str
    provider: str
    search_backend: str
    usage: UsageStats = field(default_factory=UsageStats)


@dataclass
class DebateTurn:
    role: Literal["forecaster", "critic"]
    round_num: int
    model: str
    provider: str
    search_backend: str
    prediction: PredictionValue
    reasoning: str
    usage: UsageStats


@dataclass
class DebateRound:
    round_num: int
    critic_turn: DebateTurn
    agreed_after_critic: bool
    distance_after_critic: float
    forecaster_update: DebateTurn | None = None
    agreed_after_update: bool = False
    distance_after_update: float | None = None


@dataclass
class DebateResult:
    question_type: str
    initial_turn: DebateTurn
    rounds: list[DebateRound]
    agreed: bool
    agreement_round: int | None
    final_prediction: PredictionValue
    final_distance: float
    aggregation_method: str
    total_usage: UsageStats
    aggregated_prediction: PredictionValue | None = None
    extremize_k: float = 1.0
    search_results: list[dict[str, str]] = field(default_factory=list)
    market_snapshot: str = ""


class DebateModelClient(Protocol):
    async def complete(
        self,
        *,
        model: str,
        system_prompt: str,
        messages: list[dict[str, str]],
    ) -> ModelTurnResponse: ...


def resolve_openai_model(model: str) -> str:
    """Normalize a model slug to the direct OpenAI API model ID."""
    cleaned = model.strip()
    if cleaned.startswith("openrouter/"):
        cleaned = cleaned.removeprefix("openrouter/")
    if cleaned.startswith("openai/"):
        cleaned = cleaned.removeprefix("openai/")
    if cleaned.endswith(":online"):
        cleaned = cleaned.removesuffix(":online")
    return cleaned


def resolve_openrouter_model(model: str) -> str:
    """Normalize a model slug to the OpenRouter API model ID (without :online)."""
    cleaned = model.strip()
    if cleaned.startswith("openrouter/"):
        cleaned = cleaned.removeprefix("openrouter/")
    if cleaned.endswith(":online"):
        cleaned = cleaned.removesuffix(":online")
    if cleaned in _MODEL_TO_OPENROUTER:
        return _MODEL_TO_OPENROUTER[cleaned]
    if "/" not in cleaned:
        return f"openai/{cleaned}"
    return cleaned


def _estimate_openai_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    base = resolve_openai_model(model)
    in_price, out_price = _APPROX_PRICE_PER_M_TOKENS.get(base, (2.50, 15.00))
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000.0


async def tavily_search(
    *,
    api_key: str,
    query: str,
    topic: SearchTopic = "news",
    time_range: str | None = None,
    max_results: int = 5,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Execute a single Tavily REST search (news or general web)."""
    payload: dict[str, Any] = {
        "api_key": api_key,
        "query": query,
        "topic": topic,
        "search_depth": "basic",
        "max_results": max(1, min(8, int(max_results))),
        "include_answer": False,
    }
    if time_range in {"day", "week", "month", "year"}:
        payload["time_range"] = time_range

    timeout = aiohttp.ClientTimeout(total=timeout_s)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.post(TAVILY_SEARCH_URL, json=payload) as resp,
    ):
        if resp.status != 200:
            body = (await resp.text())[:300]
            raise RuntimeError(f"Tavily HTTP {resp.status}: {body}")
        data = await resp.json()

    compact_results = []
    for item in data.get("results", [])[: payload["max_results"]]:
        compact_results.append(
            {
                "title": str(item.get("title", ""))[:180],
                "url": str(item.get("url", "")),
                "published_date": str(item.get("published_date", "")),
                "content": str(item.get("content", ""))[:900],
            }
        )
    return {
        "query": query,
        "topic": topic,
        "results": compact_results,
    }


FREE_MODEL_ERRORS: tuple[type[Exception], ...] = (
    *PROVIDER_ERRORS,
    AttributeError,
    IndexError,
    KeyError,
    TypeError,
)


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
            if isinstance(text, str):
                parts.append(text)
        return " ".join(parts).strip()
    return ""


def _prefetch_query(messages: list[dict[str, str]]) -> str:
    for message in messages:
        content = message.get("content", "")
        match = re.search(r"(?:^|\n)Question:\s*(.+)", content)
        if match:
            return match.group(1).strip()[:300]
    return next((m.get("content", "")[:300] for m in messages if m.get("content")), "current news")


@dataclass
class _SearchTurn:
    used: int = 0
    actual: int = 0
    reported: int = 0
    results: list[str] = field(default_factory=list)


_DEBATE_RESEARCH: contextvars.ContextVar[list[dict[str, str]] | None] = contextvars.ContextVar(
    "debate_research", default=None
)
_PROSE_RETRY: contextvars.ContextVar[bool] = contextvars.ContextVar("prose_retry", default=False)

_SEARCH_TURN: contextvars.ContextVar[_SearchTurn | None] = contextvars.ContextVar("debate_search_turn", default=None)


def _collect_search_results(result_text: str) -> None:
    collected = _DEBATE_RESEARCH.get()
    if collected is None:
        return
    for item in json.loads(result_text).get("results", []):
        if isinstance(item, dict):
            collected.append({str(k): str(v) for k, v in item.items()})


def _messages_with_turn_results(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    turn = _SEARCH_TURN.get()
    if turn is None or not turn.results:
        return messages
    content = (
        "This turn's Tavily search was already used. Do not search again. Previous search results:"
        + chr(10)
        + chr(10).join(turn.results)
    )
    if any(m.get("content") == content for m in messages):
        return messages
    return [*messages, {"role": "user", "content": content}]


class DebateWebSearchClient:
    """Calls OpenAI or OpenRouter with Tavily news search (or native web search fallback).

    Strictly exposes ONLY web/news search — never AskNews, Exa, Python execution,
    financial tools, or any other external tool.
    """

    def __init__(self, config: DebateConfig) -> None:
        self._config = config
        # One client serves one debate, so this cache is scoped to a single question.
        self._search_cache: dict[str, str] = {}

    def _available_providers(self) -> list[ProviderName]:
        providers: list[ProviderName] = []
        for provider in self._config.provider_order:
            if provider == "openai" and os.environ.get("OPENAI_API_KEY", "").strip():
                providers.append("openai")
            elif provider == "openrouter" and os.environ.get("OPENROUTER_API_KEY", "").strip():
                providers.append("openrouter")
        return providers

    def _tavily_key(self) -> str:
        if not self._config.tavily_enabled:
            return ""
        return os.environ.get("TAVILY_API_KEY", "").strip()

    async def complete(
        self,
        *,
        model: str,
        system_prompt: str,
        messages: list[dict[str, str]],
    ) -> ModelTurnResponse:
        turn = _SEARCH_TURN.get()
        owns_turn = turn is None
        token = _SEARCH_TURN.set(_SearchTurn()) if owns_turn else None
        try:
            turn = _SEARCH_TURN.get()
            assert turn is not None
            if turn.results:
                messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": "This turn's Tavily search was already used. Do not search again. "
                        "Previous search results:\n" + "\n".join(turn.results),
                    },
                ]
            return await self._complete_with_fallback(model=model, system_prompt=system_prompt, messages=messages)
        finally:
            if token is not None:
                _SEARCH_TURN.reset(token)

    async def _complete_with_fallback(
        self,
        *,
        model: str,
        system_prompt: str,
        messages: list[dict[str, str]],
    ) -> ModelTurnResponse:
        forced = forced_free_fallback()
        providers = self._available_providers()
        if not providers and not forced:
            raise RuntimeError("No LLM API key available for debate. Set OPENAI_API_KEY and/or OPENROUTER_API_KEY.")

        errors: list[str] = []
        use_free = forced
        state = get_fallback_state()
        for provider in [] if forced else providers:
            if provider in state.exhausted:
                use_free = True
                errors.append(f"{provider}: skipped (exhausted earlier in this run)")
                continue
            try:
                if provider == "openai":
                    resp = await self._complete_openai(model=model, system_prompt=system_prompt, messages=messages)
                else:
                    resp = await self._complete_openrouter(model=model, system_prompt=system_prompt, messages=messages)
            except PROVIDER_ERRORS as exc:
                exhausted = is_exhaustion_error(exc)
                if exhausted:
                    use_free = True
                    mark_exhausted(provider, exc)
                logger.warning(
                    "Debate provider=%s model=%s failed (%s: %s); trying fallback if available",
                    provider,
                    model,
                    type(exc).__name__,
                    str(exc)[:240],
                )
                errors.append(f"{provider}: {type(exc).__name__}: {exc}")
                messages = _messages_with_turn_results(messages)
            else:
                self._record_turn_searches(resp)
                logger.info(
                    "DEBATE_MODEL bot=%s provider=%s model=%s search=%s searches=%d",
                    self._config.bot_id,
                    resp.provider,
                    resp.model,
                    resp.search_backend,
                    resp.usage.web_searches,
                )
                return resp

        if not use_free:
            raise RuntimeError(f"All debate providers failed for model={model}: {'; '.join(errors)}")
        try:
            resp = await self._complete_free(system_prompt=system_prompt, messages=messages, errors=errors)
        except DebateModelsUnavailableError as exc:
            raise DebateModelsUnavailableError(
                f"All debate providers failed for model={model}, including free fallback: {str(exc)[:2000]}"
            ) from exc
        self._record_turn_searches(resp)
        logger.info(
            "DEBATE_MODEL bot=%s provider=%s model=%s search=%s searches=%d",
            self._config.bot_id,
            resp.provider,
            resp.model,
            resp.search_backend,
            resp.usage.web_searches,
        )
        return resp

    async def _complete_free(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, str]],
        errors: list[str],
    ) -> ModelTurnResponse:
        if not os.environ.get("OPENROUTER_API_KEY", "").strip():
            errors.append("free fallback: OPENROUTER_API_KEY is not set")
            raise DebateModelsUnavailableError("; ".join(errors))
        preferred = self._config.free_fallback_models
        try:
            catalog = await get_free_models() if preferred else []
        except PROVIDER_ERRORS as exc:
            errors.append(f"free catalog: {type(exc).__name__}: {exc}")
            raise DebateModelsUnavailableError("; ".join(errors)) from exc

        ordered = order_free_models(catalog, preferred)
        by_id = {m.id: m for m in catalog}
        tavily_key = self._tavily_key()
        if tavily_key:
            for model_id in ordered:
                if not by_id[model_id].supports_tools:
                    continue
                resp = await self._try_free_tool_model(model_id, system_prompt, messages, errors)
                if resp is not None:
                    return resp
                if get_fallback_state().free_daily_exhausted:
                    break
            if get_fallback_state().free_daily_exhausted:
                raise DebateModelsUnavailableError("; ".join(errors))

        return await self._complete_free_without_tools(
            catalog=catalog,
            ordered=ordered,
            system_prompt=system_prompt,
            messages=messages,
            errors=errors,
        )

    async def _try_free_tool_model(
        self,
        model_id: str,
        system_prompt: str,
        messages: list[dict[str, str]],
        errors: list[str],
    ) -> ModelTurnResponse | None:
        if free_model_blocked(model_id):
            errors.append(f"{model_id}: skipped (recently unavailable)")
            return None
        try:
            return await self._free_chat(model=model_id, system_prompt=system_prompt, messages=messages, use_tools=True)
        except FREE_MODEL_ERRORS as exc:
            remember_free_failure(model_id, exc)
            logger.warning(
                "DEBATE_FREE_FAILED model=%s status=%s error=%s; trying next free model",
                model_id,
                error_status(exc),
                str(exc)[:240],
            )
            errors.append(f"{model_id}: {type(exc).__name__}: {str(exc)[:240]}")
            return None

    async def _complete_free_without_tools(
        self,
        *,
        catalog: list[FreeModel],
        ordered: list[str],
        system_prompt: str,
        messages: list[dict[str, str]],
        errors: list[str],
    ) -> ModelTurnResponse:
        if get_fallback_state().free_daily_exhausted or not ordered:
            raise DebateModelsUnavailableError("; ".join(errors) or "No free models available")
        logger.warning("DEBATE_FREE_NO_TOOLS: prefetching Tavily results and using free models without tools")
        tavily_key = self._tavily_key()
        research = ""
        if tavily_key:
            query = _prefetch_query(messages)
            turn = _SEARCH_TURN.get()
            if turn is not None and turn.results:
                research = "\n".join(turn.results)
            else:
                research = await self._run_tavily_tool(
                    json.dumps({"query": query, "topic": "general"}),
                    tavily_key,
                )

        prompt = (
            system_prompt + "\n\nNo search tools are available for this turn. Do not call any tools. "
            "Use the search results supplied in the user message, if any, and write your final forecast now."
        )
        prepared = [dict(m) for m in messages]
        note = (
            f"=== PREFETCHED TAVILY SEARCH RESULTS ===\n{research}"
            if tavily_key
            else "No Tavily search is available for this turn."
        )
        prepared.append({"role": "user", "content": note})

        # Prefer models that never advertise tools; the tool-capable ones already failed this turn.
        tool_support = {m.id: m.supports_tools for m in catalog}
        candidates = list(ordered)
        if tavily_key:
            candidates = [m for m in ordered if not tool_support[m]] + [m for m in ordered if tool_support[m]]
        else:
            candidates = [m for m in ordered if not free_model_blocked(m)]

        for model_id in candidates:
            try:
                resp = await self._free_chat(model=model_id, system_prompt=prompt, messages=prepared, use_tools=False)
            except FREE_MODEL_ERRORS as exc:
                remember_free_failure(model_id, exc)
                logger.warning(
                    "DEBATE_FREE_FAILED model=%s no_tools=true status=%s error=%s; trying next free model",
                    model_id,
                    error_status(exc),
                    str(exc)[:240],
                )
                errors.append(f"{model_id} (no tools): {type(exc).__name__}: {str(exc)[:240]}")
                if get_fallback_state().free_daily_exhausted:
                    break
                continue
            resp.search_backend = "tavily-prefetched" if tavily_key else "none"
            return resp
        raise DebateModelsUnavailableError("; ".join(errors) or "No free models available")

    async def _free_chat(
        self,
        *,
        model: str,
        system_prompt: str,
        messages: list[dict[str, str]],
        use_tools: bool,
    ) -> ModelTurnResponse:
        # Free-tier rate limits are frequent: move to the next model instead of retrying the same one.
        async with openai.AsyncOpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
            timeout=min(self._config.request_timeout_s, 120.0),
            max_retries=0,
        ) as client:
            chat_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
            chat_messages.extend({"role": m["role"], "content": m["content"]} for m in messages)
            usage = UsageStats()
            for _ in range(self._config.max_search_calls_per_turn + 3):
                kwargs: dict[str, Any] = {"model": model, "messages": chat_messages}
                if (
                    use_tools
                    and not self._searches_exhausted()
                    and usage.web_searches < self._config.max_search_calls_per_turn
                ):
                    kwargs["tools"] = [{"type": "function", "function": TAVILY_FUNCTION_SCHEMA}]
                # Enforce a wall-clock limit even if the provider keeps sending keepalive bytes.
                async with asyncio.timeout(min(self._config.request_timeout_s, 120.0)):
                    resp = await client.chat.completions.create(**kwargs)
                check_embedded_error(resp)
                self._accumulate_openrouter_usage(usage, model, resp)
                usage.estimated_cost_usd = 0.0
                if not resp.choices:
                    raise RuntimeError(f"Free OpenRouter model {model} returned no choices")
                msg = resp.choices[0].message
                tool_calls = msg.tool_calls or []
                if not tool_calls:
                    text = _message_text(msg.content)
                    if not text:
                        raise RuntimeError(f"Free OpenRouter model {model} returned empty content")
                    return ModelTurnResponse(
                        text=text,
                        model=model,
                        provider=FREE_PROVIDER,
                        search_backend="tavily" if use_tools else "none",
                        usage=usage,
                    )
                if not use_tools:
                    raise RuntimeError(f"Free OpenRouter model {model} requested tools when none were offered")
                await self._append_free_tool_results(chat_messages, msg, usage)
        raise RuntimeError(f"Free OpenRouter model {model} did not finish within the tool-call limit")

    async def _append_free_tool_results(self, chat_messages: list[dict[str, Any]], msg: Any, usage: UsageStats) -> None:
        calls = msg.tool_calls or []
        assistant: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        serialized: list[dict[str, Any]] = []
        for tc in calls:
            function = getattr(tc, "function", None)
            if function is None:
                raise RuntimeError("Free OpenRouter model returned an unsupported tool call")
            serialized.append(
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": function.name, "arguments": function.arguments},
                }
            )
        assistant["tool_calls"] = serialized
        reasoning_details = getattr(msg, "reasoning_details", None)
        if reasoning_details:
            assistant["reasoning_details"] = reasoning_details
        chat_messages.append(assistant)
        for call in serialized:
            function = call["function"]
            if function["name"] != "tavily_search":
                content = json.dumps({"error": "Only tavily_search is permitted."})
            elif usage.web_searches >= self._config.max_search_calls_per_turn:
                content = json.dumps(
                    {"notice": "Search limit reached for this turn. Produce your final forecast now.", "results": []}
                )
            else:
                usage.web_searches += 1
                content = await self._run_tavily_tool(function["arguments"] or "{}", self._tavily_key())
            chat_messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})

    @staticmethod
    def _record_turn_searches(resp: ModelTurnResponse) -> None:
        turn = _SEARCH_TURN.get()
        if turn is not None:
            resp.usage.web_searches = turn.actual - turn.reported
            turn.reported = turn.actual

    def _searches_exhausted(self) -> bool:
        turn = _SEARCH_TURN.get()
        return turn is not None and turn.used >= self._config.max_search_calls_per_turn

    async def _run_tavily_tool(self, raw_arguments: str, api_key: str) -> str:
        try:
            args = json.loads(raw_arguments) if raw_arguments else {}
        except json.JSONDecodeError:
            repaired = json_repair.loads(raw_arguments)
            args = repaired if isinstance(repaired, dict) else {}
        if not isinstance(args, dict):
            args = {}

        query = str(args.get("query", "")).strip()
        if not query:
            return json.dumps({"error": "Missing required search query.", "results": []})
        key = " ".join(query.casefold().split())
        turn = _SEARCH_TURN.get()
        if key in self._search_cache:
            result_text = self._search_cache[key]
            if turn is not None:
                # Reusing cached results still completes this turn's single search.
                turn.used = min(self._config.max_search_calls_per_turn, turn.used + 1)
                turn.results.append(result_text)
            logger.info("DEBATE_TAVILY_CACHE hit")
            return result_text
        if turn is not None and turn.used >= self._config.max_search_calls_per_turn:
            return json.dumps(
                {
                    "notice": "Search limit reached for this turn. Use the available results and produce your final forecast.",
                    "results": [],
                    "previous_results": turn.results,
                }
            )

        topic_raw = str(args.get("topic", self._config.tavily_default_topic)).strip().lower()
        topic: SearchTopic = "general" if topic_raw == "general" else "news"
        time_range = args.get("time_range")
        try:
            result = await tavily_search(
                api_key=api_key,
                query=query,
                topic=topic,
                time_range=str(time_range) if time_range else None,
                max_results=self._config.tavily_max_results,
            )
            result_text = json.dumps(result)
        except (aiohttp.ClientError, TimeoutError, RuntimeError, ValueError) as exc:
            logger.warning("Tavily search failed for query=%r: %s", query, exc)
            result_text = json.dumps({"error": f"Tavily search error: {exc}", "results": []})
        finally:
            if turn is not None:
                turn.used += 1
                turn.actual += 1
        _collect_search_results(result_text)
        # Cache failed searches too, so a failing service is not queried repeatedly for the same text.
        self._search_cache[key] = result_text
        if turn is not None:
            turn.results.append(result_text)
        return result_text

    async def _complete_openai(  # noqa: PLR0914
        self,
        *,
        model: str,
        system_prompt: str,
        messages: list[dict[str, str]],
    ) -> ModelTurnResponse:
        openai_model = resolve_openai_model(model)
        client = openai.AsyncOpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            timeout=self._config.request_timeout_s,
        )
        tavily_key = self._tavily_key()
        usage = UsageStats()

        input_items: list[dict[str, Any]] = [{"role": m["role"], "content": m["content"]} for m in messages]

        if tavily_key:
            tools: list[dict[str, Any]] = [{"type": "function", **TAVILY_FUNCTION_SCHEMA}]
            search_backend = "tavily"
            resp: Any = await client.responses.create(
                model=openai_model,
                instructions=system_prompt,
                input=cast(Any, input_items),
                tools=cast(Any, [] if self._searches_exhausted() else tools),
            )
            self._accumulate_openai_usage(usage, openai_model, resp)

            searches_done = self._config.max_search_calls_per_turn if self._searches_exhausted() else 0
            while True:
                fn_calls = [
                    item
                    for item in (resp.output or [])
                    if getattr(item, "type", None) == "function_call" and getattr(item, "name", None) == "tavily_search"
                ]
                if not fn_calls:
                    break
                tool_outputs: list[dict[str, Any]] = []
                for fc in fn_calls:
                    call_id = getattr(fc, "call_id", "")
                    if searches_done >= self._config.max_search_calls_per_turn:
                        tool_outputs.append(
                            {
                                "type": "function_call_output",
                                "call_id": call_id,
                                "output": json.dumps(
                                    {
                                        "notice": "Search limit reached for this turn. Produce your final forecast now.",
                                        "results": [],
                                    }
                                ),
                            }
                        )
                        continue
                    searches_done += 1
                    usage.web_searches += 1
                    raw_args = getattr(fc, "arguments", "{}")
                    result_json = await self._run_tavily_tool(raw_args, tavily_key)
                    tool_outputs.append(
                        {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": result_json,
                        }
                    )

                next_tools = tools if searches_done < self._config.max_search_calls_per_turn else []
                resp = await client.responses.create(
                    model=openai_model,
                    instructions=system_prompt,
                    previous_response_id=resp.id,
                    input=cast(Any, tool_outputs),
                    tools=cast(Any, next_tools),
                )
                self._accumulate_openai_usage(usage, openai_model, resp)

            text = (resp.output_text or "").strip()
            if not text:
                raise RuntimeError(f"OpenAI Responses API returned empty text for {openai_model}")
            return ModelTurnResponse(
                text=text,
                model=openai_model,
                provider="openai",
                search_backend=search_backend,
                usage=usage,
            )

        # Tavily unavailable: run without tools (native model web search is disabled by policy).
        logger.warning("TAVILY_API_KEY not set or disabled; running %s without search tools", openai_model)
        resp = await client.responses.create(
            model=openai_model,
            instructions=system_prompt,
            input=cast(Any, input_items),
        )
        self._accumulate_openai_usage(usage, openai_model, resp)
        text = (resp.output_text or "").strip()
        if not text:
            raise RuntimeError(f"OpenAI Responses API returned empty text for {openai_model}")
        return ModelTurnResponse(
            text=text,
            model=openai_model,
            provider="openai",
            search_backend="none",
            usage=usage,
        )

    @staticmethod
    def _accumulate_openai_usage(usage: UsageStats, model: str, resp: Any) -> None:
        resp_usage = getattr(resp, "usage", None)
        if resp_usage is None:
            return
        in_tok = int(getattr(resp_usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(resp_usage, "output_tokens", 0) or 0)
        tot_tok = int(getattr(resp_usage, "total_tokens", in_tok + out_tok) or (in_tok + out_tok))
        usage.input_tokens += in_tok
        usage.output_tokens += out_tok
        usage.total_tokens += tot_tok
        usage.estimated_cost_usd += _estimate_openai_cost(model, in_tok, out_tok)

    async def _complete_openrouter(
        self,
        *,
        model: str,
        system_prompt: str,
        messages: list[dict[str, str]],
    ) -> ModelTurnResponse:
        or_model = resolve_openrouter_model(model)
        client = openai.AsyncOpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
            timeout=self._config.request_timeout_s,
        )
        tavily_key = self._tavily_key()
        usage = UsageStats()

        chat_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        chat_messages.extend({"role": m["role"], "content": m["content"]} for m in messages)

        if tavily_key:
            tools: list[dict[str, Any]] = [{"type": "function", "function": TAVILY_FUNCTION_SCHEMA}]
            searches_done = self._config.max_search_calls_per_turn if self._searches_exhausted() else 0
            while True:
                kwargs: dict[str, Any] = {
                    "model": or_model,
                    "messages": chat_messages,
                }
                if searches_done < self._config.max_search_calls_per_turn:
                    kwargs["tools"] = tools
                resp = await client.chat.completions.create(**kwargs)
                check_embedded_error(resp)
                self._accumulate_openrouter_usage(usage, or_model, resp)
                msg = resp.choices[0].message
                tool_calls = msg.tool_calls or []
                if not tool_calls:
                    text = (msg.content or "").strip()
                    if not text:
                        raise RuntimeError(f"OpenRouter returned empty content for {or_model}")
                    return ModelTurnResponse(
                        text=text,
                        model=or_model,
                        provider="openrouter",
                        search_backend="tavily",
                        usage=usage,
                    )

                chat_messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )
                for tc in tool_calls:
                    if tc.function.name != "tavily_search":
                        chat_messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps({"error": "Only tavily_search is permitted."}),
                            }
                        )
                        continue
                    if searches_done >= self._config.max_search_calls_per_turn:
                        chat_messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(
                                    {
                                        "notice": "Search limit reached for this turn. Produce your final forecast now.",
                                        "results": [],
                                    }
                                ),
                            }
                        )
                        continue
                    searches_done += 1
                    usage.web_searches += 1
                    result_json = await self._run_tavily_tool(tc.function.arguments, tavily_key)
                    chat_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result_json,
                        }
                    )

        # Tavily unavailable: run without tools (native model web search is disabled by policy).
        logger.warning("TAVILY_API_KEY not set or disabled; running %s on OpenRouter without search tools", or_model)
        resp = await client.chat.completions.create(
            model=or_model,
            messages=cast(Any, chat_messages),
        )
        check_embedded_error(resp)
        self._accumulate_openrouter_usage(usage, or_model, resp)
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError(f"OpenRouter returned empty content for {or_model}")
        return ModelTurnResponse(
            text=text,
            model=or_model,
            provider="openrouter",
            search_backend="none",
            usage=usage,
        )

    @staticmethod
    def _accumulate_openrouter_usage(usage: UsageStats, model: str, resp: Any) -> None:
        resp_usage = getattr(resp, "usage", None)
        if resp_usage is None:
            return
        in_tok = int(getattr(resp_usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(resp_usage, "completion_tokens", 0) or 0)
        tot_tok = int(getattr(resp_usage, "total_tokens", in_tok + out_tok) or (in_tok + out_tok))
        usage.input_tokens += in_tok
        usage.output_tokens += out_tok
        usage.total_tokens += tot_tok
        extra = getattr(resp_usage, "model_extra", None) or {}
        exact_cost = getattr(resp_usage, "cost", None)
        if exact_cost is None and isinstance(extra, dict):
            exact_cost = extra.get("cost")
        if exact_cost is not None:
            usage.estimated_cost_usd += float(exact_cost)
        else:
            usage.estimated_cost_usd += _estimate_openai_cost(model, in_tok, out_tok)


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

DECISIVE_FORECASTING_GUIDANCE = (
    "When a liquid prediction market price or a clear base rate exists, anchor your forecast on it and "
    "move away only for specific evidence. Be willing to give decisive forecasts, including as far as 3% "
    "or 97% for binary questions when the evidence supports it. Do not hover near the middle without a "
    "reason, and do not be overconfident beyond what the evidence supports. For any binary forecast "
    "between 30% and 70%, state the specific reason the evidence is genuinely balanced; if you cannot, "
    'move toward the side the evidence favors. Add an "evidence_strength" field to your final JSON object'
    ' with the value "weak", "moderate", or "strong", rating how strong the evidence behind your forecast'
    " is."
)

FORECASTER_SYSTEM_PROMPT = (
    "You are an expert calibrated superforecaster competing in a forecasting tournament. "
    "You have access ONLY to web/news search to gather up-to-date facts, base rates, and "
    "recent developments. Use at most one search per turn; skip searching if the available information is sufficient. Be rigorous, avoid anchoring on headlines, check base rates and "
    "resolution criteria carefully, and always end your response with the exact JSON block requested. "
    + DECISIVE_FORECASTING_GUIDANCE
)

CRITIC_SYSTEM_PROMPT = (
    "You are an independent, fresh forecasting critic reviewing another forecaster's prediction. "
    "You have NO prior conversation history — evaluate the question and the proposed forecast "
    "from scratch. Use web/news search to verify key factual claims, look for overlooked "
    "evidence, base rates, edge cases, or resolution-criteria traps, and then propose your own "
    "calibrated forecast. Use at most one search per turn; skip searching if the available information is sufficient. Do not agree out of politeness, and do not disagree for the sake of it: "
    "if the forecaster's number is well-calibrated, say so and propose a close number; if it has "
    "blind spots, explain them crisply and give your independent estimate. Always end your "
    "response with the exact JSON block requested. Check specifically whether the forecaster "
    "ignored a liquid prediction market or a clear base rate. If the forecaster's binary "
    "probability is between 30% and 70%, check whether it gives a specific reason the evidence "
    "is genuinely balanced; if not, challenge that hedging and propose a forecast on the side "
    "the evidence favors. " + DECISIVE_FORECASTING_GUIDANCE
)


def _question_type_label(question: MetaculusQuestion) -> str:
    if isinstance(question, BinaryQuestion):
        return "binary"
    if isinstance(question, MultipleChoiceQuestion):
        return "multiple_choice"
    if isinstance(question, DiscreteQuestion):
        return "discrete"
    if isinstance(question, NumericQuestion):
        return "numeric"
    return type(question).__name__.lower()


def _format_question_block(question: MetaculusQuestion) -> str:
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    lines = [
        f"Today's date (UTC): {today}",
        f"Question: {question.question_text}",
    ]
    if question.background_info:
        lines.append(f"Background:\n{question.background_info.strip()}")
    if question.resolution_criteria:
        lines.append(f"Resolution Criteria:\n{question.resolution_criteria.strip()}")
    if question.fine_print:
        lines.append(f"Fine Print:\n{question.fine_print.strip()}")

    if isinstance(question, MultipleChoiceQuestion):
        opts = "\n".join(f"- {opt}" for opt in question.options)
        lines.append(f"Options:\n{opts}")
    elif isinstance(question, NumericQuestion):
        unit = getattr(question, "unit_of_measure", None) or "unspecified"
        lines.append(
            f"Numeric Bounds: lower={question.lower_bound} "
            f"({'open' if question.open_lower_bound else 'closed'}), "
            f"upper={question.upper_bound} "
            f"({'open' if question.open_upper_bound else 'closed'}), "
            f"units={unit}"
        )
    return "\n\n".join(lines)


def _output_format_instructions(question: MetaculusQuestion) -> str:
    if isinstance(question, BinaryQuestion):
        return (
            "End your response with a single ```json code block containing your probability "
            "as a decimal between 0.01 and 0.99:\n"
            '```json\n{"probability": 0.42}\n```'
        )
    if isinstance(question, MultipleChoiceQuestion):
        example = {opt: round(1.0 / max(1, len(question.options)), 3) for opt in question.options}
        return (
            "End your response with a single ```json code block containing probabilities "
            "for EVERY exact option name, summing to 1.0:\n"
            f"```json\n{json.dumps({'probabilities': example}, indent=2)}\n```"
        )
    if isinstance(question, NumericQuestion):
        lo, hi = float(question.lower_bound), float(question.upper_bound)
        example = {str(p): float(f"{lo + (hi - lo) * p / 100:.6g}") for p in STANDARD_PERCENTILES}
        fence = chr(96) * 3
        return (
            "End your response with a single " + fence + "json code block containing strictly increasing "
            "numeric values for the 10th, 20th, 40th, 60th, 80th, and 90th percentiles "
            "(matching the question's units). At least one percentile must lie within the question's "
            "bounds or within 25% of the question's width beyond them. The JSON below only shows the format:"
            + chr(10)
            + fence
            + "json"
            + chr(10)
            + json.dumps({"percentiles": example})
            + chr(10)
            + fence
        )
    raise TypeError(f"Unsupported question type for debate: {type(question).__name__}")


def format_prediction_brief(question: MetaculusQuestion, pred: PredictionValue) -> str:
    """Compact human-readable representation of a prediction for prompts and logs."""
    if isinstance(question, BinaryQuestion) and isinstance(pred, (int, float)):
        return f"{float(pred) * 100:.1f}%"
    if isinstance(question, MultipleChoiceQuestion) and isinstance(pred, PredictedOptionList):
        parts = [f"{po.option_name}: {po.probability * 100:.1f}%" for po in pred.predicted_options]
        return "; ".join(parts)
    if isinstance(question, NumericQuestion) and isinstance(pred, NumericDistribution):
        pct_map = {round(p.percentile * 100): p.value for p in pred.declared_percentiles}
        parts = [f"P{k}={pct_map[k]:.4g}" for k in sorted(pct_map)]
        return ", ".join(parts)
    return str(pred)


def build_initial_forecaster_prompt(question: MetaculusQuestion, market_snapshot: str = "") -> str:
    return (
        f"{_format_question_block(question)}\n\n"
        f"{('=== PREDICTION MARKET SNAPSHOT ===\n' + market_snapshot.strip() + '\n\n') if market_snapshot.strip() else ''}"
        "Search recent news via tavily_search first to ground your estimate in current facts "
        "and base rates. Explain your reasoning concisely, then give your calibrated forecast.\n\n"
        f"{_output_format_instructions(question)}"
    )


def build_critic_prompt(
    question: MetaculusQuestion,
    current_prediction: PredictionValue,
    current_reasoning: str,
    market_snapshot: str = "",
) -> str:
    """Build a fresh critic prompt containing ONLY the question and current forecast.

    Deliberately excludes all prior critic turns and round history so each critic
    evaluates independently without defending earlier arguments.
    """
    return (
        f"{_format_question_block(question)}\n\n"
        f"{('=== PREDICTION MARKET SNAPSHOT ===\n' + market_snapshot.strip() + '\n\n') if market_snapshot.strip() else ''}"
        "=== CURRENT FORECAST UNDER REVIEW ===\n"
        f"Proposed forecast: {format_prediction_brief(question, current_prediction)}\n\n"
        f"Forecaster's reasoning:\n{current_reasoning.strip()}\n\n"
        "=== YOUR TASK AS FRESH CRITIC ===\n"
        "1. Independently search recent news/web sources to verify key claims and check for "
        "missed developments, base rates, or resolution criteria nuances.\n"
        "2. Identify the strongest flaws, biases, or missing evidence in the current forecast "
        "(or confirm where it is solid).\n"
        "3. Propose your own independent calibrated forecast.\n\n"
        f"{_output_format_instructions(question)}"
    )


def build_forecaster_rebuttal_prompt(
    *,
    question: MetaculusQuestion,
    round_num: int,
    critic_model: str,
    critic_prediction: PredictionValue,
    critic_reasoning: str,
) -> str:
    return (
        f"=== INDEPENDENT CRITIC REVIEW (Round {round_num}, {critic_model}) ===\n"
        f"Critic's proposed forecast: {format_prediction_brief(question, critic_prediction)}\n\n"
        f"Critic's reasoning:\n{critic_reasoning.strip()}\n\n"
        "=== YOUR TASK ===\n"
        "Carefully evaluate the critic's points. Search the web/news if needed to verify new "
        "claims or resolve factual disagreements. Update your forecast where the critic's "
        "evidence warrants it, or explain clearly why you hold firm, and provide your updated "
        "reasoning and forecast.\n\n"
        f"{_output_format_instructions(question)}"
    )


# ---------------------------------------------------------------------------
# Prediction parsing
# ---------------------------------------------------------------------------


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the last JSON object from fenced ```json blocks or raw text."""
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = list(reversed(fenced))
    if not candidates:
        brace_matches = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, flags=re.DOTALL)
        candidates = list(reversed(brace_matches))
    for raw in candidates:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            repaired = json_repair.loads(raw)
            if isinstance(repaired, dict):
                return repaired
    return None


def _parse_binary_prediction(text: str) -> float:
    obj = _extract_json_object(text)
    val: float | None = None
    if obj is not None:
        for key in ("probability", "prob", "p", "forecast"):
            if key in obj and obj[key] is not None:
                val = float(obj[key])
                break
    if val is None:
        m = re.search(r"(?:probability|forecast)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(%?)", text, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            if m.group(2) == "%":
                val /= 100.0
    if val is None or math.isnan(val) or math.isinf(val):
        raise ValueError(f"Could not parse binary probability from response: {text[-300:]!r}")
    if 1.0 < val <= 100.0:
        val /= 100.0
    return max(0.01, min(0.99, val))


def _normalize_option_probs(options: list[str], raw_map: dict[str, Any]) -> PredictedOptionList:
    lower_lookup = {str(k).strip().lower(): float(v) for k, v in raw_map.items() if v is not None}
    values: list[float] = []
    for opt in options:
        opt_l = opt.strip().lower()
        if opt_l in lower_lookup:
            v = lower_lookup[opt_l]
        else:
            matched = [val for key, val in lower_lookup.items() if opt_l in key or key in opt_l]
            v = matched[0] if matched else 0.0
        if 1.0 < v <= 100.0:
            v /= 100.0
        values.append(max(1e-6, v))

    total = sum(values)
    values = [1.0 / len(options)] * len(options) if total <= 0 else [v / total for v in values]

    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=opt, probability=prob) for opt, prob in zip(options, values, strict=True)
        ]
    )


def _parse_mc_prediction(question: MultipleChoiceQuestion, text: str) -> PredictedOptionList:
    obj = _extract_json_object(text)
    if obj is None:
        raise ValueError(f"Could not extract JSON object for multiple choice: {text[-300:]!r}")
    raw_map = obj.get("probabilities") if isinstance(obj.get("probabilities"), dict) else obj
    if not isinstance(raw_map, dict) or not raw_map:
        raise ValueError(f"Missing probabilities map for multiple choice: {obj!r}")
    return _normalize_option_probs(question.options, raw_map)


def _build_valid_numeric_distribution(
    question: NumericQuestion,
    pct_values: dict[int, float],
) -> NumericDistribution:
    ordered_keys = sorted(pct_values.keys())
    vals = [float(pct_values[k]) for k in ordered_keys]

    lo = float(question.lower_bound)
    hi = float(question.upper_bound)
    span = max(abs(hi - lo), 1.0)
    eps = max(1e-6 * span, 1e-9)

    if not question.open_lower_bound:
        vals = [max(lo + eps, v) for v in vals]
    if not question.open_upper_bound:
        vals = [min(hi - eps, v) for v in vals]

    for i in range(1, len(vals)):
        if vals[i] <= vals[i - 1]:
            vals[i] = vals[i - 1] + eps
    if not question.open_upper_bound and vals[-1] >= hi:
        start = min(vals[0], hi - (len(vals) + 1) * eps)
        if not question.open_lower_bound:
            start = max(lo + eps, start)
        step = max((hi - eps - start) / max(1, len(vals) - 1), eps)
        vals = [start + i * step for i in range(len(vals))]

    percentiles = [Percentile(percentile=k / 100.0, value=v) for k, v in zip(ordered_keys, vals, strict=True)]
    return NumericDistribution.from_question(percentiles, question)


def _parse_numeric_prediction(question: NumericQuestion, text: str) -> NumericDistribution:
    obj = _extract_json_object(text)
    if obj is None:
        raise ValueError(f"Could not extract JSON object for numeric question: {text[-300:]!r}")
    raw_pcts = obj.get("percentiles") if isinstance(obj.get("percentiles"), dict) else obj
    if not isinstance(raw_pcts, dict):
        raise ValueError(f"Missing percentiles map for numeric question: {obj!r}")

    parsed: dict[int, float] = {}
    for k, v in raw_pcts.items():
        if v is None:
            continue
        k_str = re.sub(r"[^0-9.]", "", str(k))
        if not k_str:
            continue
        k_num = float(k_str)
        pct_int = round(k_num * 100) if 0 < k_num < 1 else round(k_num)
        if 1 <= pct_int <= 99:
            parsed[pct_int] = float(v)

    if len(parsed) < 3:
        raise ValueError(f"Expected at least 3 valid percentiles, got {parsed!r}")

    if all(p in parsed for p in STANDARD_PERCENTILES):
        parsed = {p: parsed[p] for p in STANDARD_PERCENTILES}
    return _build_valid_numeric_distribution(question, parsed)


def parse_prediction(question: MetaculusQuestion, text: str) -> PredictionValue:
    if isinstance(question, BinaryQuestion):
        return _parse_binary_prediction(text)
    if isinstance(question, MultipleChoiceQuestion):
        return _parse_mc_prediction(question, text)
    if isinstance(question, NumericQuestion):
        return _parse_numeric_prediction(question, text)
    raise TypeError(f"Unsupported question type: {type(question).__name__}")


# ---------------------------------------------------------------------------
# Agreement & aggregation logic
# ---------------------------------------------------------------------------


def _declared_percentile_map(dist: NumericDistribution) -> dict[int, float]:
    return {round(p.percentile * 100): float(p.value) for p in dist.declared_percentiles}


def _interp_percentile(pct_map: dict[int, float], target: int) -> float:
    if target in pct_map:
        return pct_map[target]
    keys = sorted(pct_map.keys())
    if target <= keys[0]:
        return pct_map[keys[0]]
    if target >= keys[-1]:
        return pct_map[keys[-1]]
    for lo_k, hi_k in pairwise(keys):
        if lo_k <= target <= hi_k:
            frac = (target - lo_k) / (hi_k - lo_k)
            return pct_map[lo_k] + frac * (pct_map[hi_k] - pct_map[lo_k])
    return pct_map[keys[-1]]


def prediction_distance(
    question: MetaculusQuestion,
    pred_a: PredictionValue,
    pred_b: PredictionValue,
) -> float:
    """Compute interpretable distance between two predictions of the same question type.

    - Binary: absolute difference in probability (0.04 = 4 percentage points).
    - Multiple choice: Total Variation Distance = 0.5 * sum(|p_a(i) - p_b(i)|).
    - Numeric / discrete: mean absolute percentile difference across P10..P90
      divided by the average P10-P90 spread (floored at 2% of question span).
    """
    if isinstance(question, BinaryQuestion):
        assert isinstance(pred_a, (int, float))
        assert isinstance(pred_b, (int, float))
        return abs(float(pred_a) - float(pred_b))

    if isinstance(question, MultipleChoiceQuestion):
        assert isinstance(pred_a, PredictedOptionList)
        assert isinstance(pred_b, PredictedOptionList)
        map_a = {po.option_name: po.probability for po in pred_a.predicted_options}
        map_b = {po.option_name: po.probability for po in pred_b.predicted_options}
        return 0.5 * sum(abs(map_a.get(opt, 0.0) - map_b.get(opt, 0.0)) for opt in question.options)

    if isinstance(question, NumericQuestion):
        assert isinstance(pred_a, NumericDistribution)
        assert isinstance(pred_b, NumericDistribution)
        ma = _declared_percentile_map(pred_a)
        mb = _declared_percentile_map(pred_b)
        vals_a = [_interp_percentile(ma, p) for p in STANDARD_PERCENTILES]
        vals_b = [_interp_percentile(mb, p) for p in STANDARD_PERCENTILES]
        width_a = abs(vals_a[-1] - vals_a[0])
        width_b = abs(vals_b[-1] - vals_b[0])
        q_span = abs(float(question.upper_bound) - float(question.lower_bound))
        scale = max(0.5 * (width_a + width_b), 0.02 * q_span, 1e-9)
        mean_diff = sum(abs(a - b) for a, b in zip(vals_a, vals_b, strict=True)) / len(STANDARD_PERCENTILES)
        return mean_diff / scale

    raise TypeError(f"Unsupported question type: {type(question).__name__}")


def predictions_agree(
    question: MetaculusQuestion,
    pred_a: PredictionValue,
    pred_b: PredictionValue,
    config: DebateConfig,
) -> tuple[bool, float]:
    """Return ``(agreed, distance)`` using the question type's configured threshold."""
    dist = prediction_distance(question, pred_a, pred_b)
    if isinstance(question, BinaryQuestion):
        return dist <= config.binary_agreement_pp, dist
    if isinstance(question, MultipleChoiceQuestion):
        return dist <= config.mc_agreement_tvd, dist
    if isinstance(question, NumericQuestion):
        return dist <= config.numeric_agreement_rel, dist
    raise TypeError(f"Unsupported question type: {type(question).__name__}")


def aggregate_debate_predictions(
    question: MetaculusQuestion,
    forecaster_pred: PredictionValue,
    critic_pred: PredictionValue,
) -> PredictionValue:
    """Combine forecaster and critic predictions by 50/50 averaging."""
    if isinstance(question, BinaryQuestion):
        assert isinstance(forecaster_pred, (int, float))
        assert isinstance(critic_pred, (int, float))
        avg = 0.5 * (float(forecaster_pred) + float(critic_pred))
        return max(0.01, min(0.99, avg))

    if isinstance(question, MultipleChoiceQuestion):
        assert isinstance(forecaster_pred, PredictedOptionList)
        assert isinstance(critic_pred, PredictedOptionList)
        map_f = {po.option_name: po.probability for po in forecaster_pred.predicted_options}
        map_c = {po.option_name: po.probability for po in critic_pred.predicted_options}
        avg_map = {opt: 0.5 * (map_f.get(opt, 0.0) + map_c.get(opt, 0.0)) for opt in question.options}
        return _normalize_option_probs(question.options, avg_map)

    if isinstance(question, NumericQuestion):
        assert isinstance(forecaster_pred, NumericDistribution)
        assert isinstance(critic_pred, NumericDistribution)
        mf = _declared_percentile_map(forecaster_pred)
        mc = _declared_percentile_map(critic_pred)
        avg_pcts = {p: 0.5 * (_interp_percentile(mf, p) + _interp_percentile(mc, p)) for p in STANDARD_PERCENTILES}
        return _build_valid_numeric_distribution(question, avg_pcts)

    raise TypeError(f"Unsupported question type: {type(question).__name__}")


def _evidence_level(text: str) -> float | None:
    """Read the model's evidence rating; missing or unrecognized ratings return None."""
    obj = _extract_json_object(text)
    if obj is None:
        return None
    rating = obj.get("evidence_strength")
    if not isinstance(rating, str):
        return None
    return {"weak": 0.0, "moderate": 2.0 / 3.0, "strong": 1.0}.get(rating.strip().lower())


def effective_extremize_k(
    config: DebateConfig,
    *,
    agreed: bool,
    agreement_round: int | None,
    forecaster_reasoning: str,
    critic_reasoning: str,
) -> float:
    """Scale sharpening by the weaker evidence rating of the two final debaters."""
    if not agreed or agreement_round is None:
        return 1.0
    levels = [_evidence_level(forecaster_reasoning), _evidence_level(critic_reasoning)]
    known = [level for level in levels if level is not None]
    if not known:
        strength = 2.0 / 3.0
    elif len(known) == 1:
        strength = min(known[0], 2.0 / 3.0)
    else:
        strength = min(known)
    # A late agreement is less decisive than an early one.
    if agreement_round >= 4:
        strength *= 0.5
    elif agreement_round == 3:
        strength *= 0.75
    return 1.0 + (config.extremize_k - 1.0) * strength


def _floor_option_probabilities(values: list[float], minimum: float = 0.01) -> list[float]:
    """Enforce a minimum per option while keeping the probabilities summing to one."""
    n = len(values)
    if n == 0:
        return []
    if n * minimum >= 1.0:
        # An unfulfillable floor (over 100 options): distribute as evenly as possible.
        return [1.0 / n] * n
    total = sum(values)
    probs = [v / total for v in values] if total > 0 else [1.0 / n] * n
    floored: set[int] = set()
    while True:
        remaining = 1.0 - minimum * len(floored)
        free_mass = sum(p for i, p in enumerate(probs) if i not in floored)
        free_count = n - len(floored)
        result = [
            minimum if i in floored else remaining * (p / free_mass if free_mass > 0 else 1.0 / free_count)
            for i, p in enumerate(probs)
        ]
        new = {i for i, p in enumerate(result) if p < minimum and i not in floored}
        if not new:
            return result
        floored.update(new)


def extremize_debate_prediction(question: MetaculusQuestion, prediction: PredictionValue, k: float) -> PredictionValue:
    """Sharpen the aggregated forecast, then apply the final safety limits."""
    if not math.isfinite(k) or k < 1.0:
        raise ValueError(f"extremize k must be finite and >= 1 (got {k})")
    if isinstance(question, BinaryQuestion):
        assert isinstance(prediction, (int, float))
        p = float(prediction)
        sharpened = p if k == 1.0 else satopaa_extremize([p], alpha=k)
        return max(0.02, min(0.98, sharpened))

    if isinstance(question, MultipleChoiceQuestion):
        assert isinstance(prediction, PredictedOptionList)
        options = prediction.predicted_options
        powered = [max(0.0, float(o.probability)) ** k for o in options]
        floored = _floor_option_probabilities(powered)
        if k == 1.0 and all(o.probability >= 0.01 for o in options):
            return prediction
        return PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name=o.option_name, probability=p) for o, p in zip(options, floored, strict=True)
            ]
        )

    if isinstance(question, NumericQuestion):
        assert isinstance(prediction, NumericDistribution)
        if k == 1.0:
            return prediction
        pcts = _declared_percentile_map(prediction)
        median = _interp_percentile(pcts, 50)
        # Narrow only half as strongly as the probability sharpening.
        scale = 1.0 / (1.0 + 0.5 * (k - 1.0))
        narrowed = {p: median + (v - median) * scale for p, v in pcts.items()}
        # The forecaster pipeline applies the existing numeric tail floors before publishing.
        return _build_valid_numeric_distribution(question, narrowed)

    raise TypeError(f"Unsupported question type for debate: {type(question).__name__}")


# ---------------------------------------------------------------------------
# Core debate loop
# ---------------------------------------------------------------------------


def _project_extreme_numeric_prediction(question: NumericQuestion, text: str) -> NumericDistribution:
    """Represent a forecast entirely beyond an open bound at the nearest representable edge.

    Only called after the model has been asked to correct an out-of-range response.
    """
    obj = _extract_json_object(text)
    if obj is None:
        raise ValueError("Could not extract JSON object for numeric question.")
    raw = obj.get("percentiles")
    if not isinstance(raw, dict):
        raise ValueError("Missing percentiles map for numeric question.")
    values = [float(raw[str(p)]) for p in STANDARD_PERCENTILES]
    if not all(math.isfinite(v) for v in values) or any(b <= a for a, b in pairwise(values)):
        raise ValueError("Expected finite, strictly increasing numeric percentiles.")
    lo, hi = float(question.lower_bound), float(question.upper_bound)
    width = hi - lo
    n = len(values)
    if values[0] > hi and question.open_upper_bound:
        projected = [hi + width * (0.05 + 0.15 * i / (n - 1)) for i in range(n)]
    elif values[-1] < lo and question.open_lower_bound:
        projected = [lo - width * (0.20 - 0.15 * i / (n - 1)) for i in range(n)]
    else:
        raise ValueError("Numeric forecast is not entirely beyond one open bound.")
    return _build_valid_numeric_distribution(question, dict(zip(STANDARD_PERCENTILES, projected, strict=True)))


async def _call_and_parse(
    *,
    client: DebateModelClient,
    question: MetaculusQuestion,
    model: str,
    system_prompt: str,
    messages: list[dict[str, str]],
) -> tuple[ModelTurnResponse, PredictionValue]:
    """Call model and parse prediction, retrying once if JSON formatting failed."""
    token = _SEARCH_TURN.set(_SearchTurn())
    try:
        return await _call_and_parse_turn(
            client=client, question=question, model=model, system_prompt=system_prompt, messages=messages
        )
    finally:
        _SEARCH_TURN.reset(token)


async def _call_and_parse_turn(
    *,
    client: DebateModelClient,
    question: MetaculusQuestion,
    model: str,
    system_prompt: str,
    messages: list[dict[str, str]],
) -> tuple[ModelTurnResponse, PredictionValue]:
    resp = await client.complete(model=model, system_prompt=system_prompt, messages=messages)
    try:
        pred = parse_prediction(question, resp.text)
        return resp, pred
    except ValueError as first_err:
        logger.warning("Parse failed for model=%s (%s); requesting formatted JSON retry", model, first_err)
        error_text = " ".join(str(first_err).split())[:1500]
        bounds_text = ""
        if isinstance(question, NumericQuestion):
            bounds_text = (
                f" The question's bounds are {question.lower_bound} to {question.upper_bound}, "
                f"in units of {getattr(question, 'unit_of_measure', None) or 'unspecified'}."
            )
        retry_messages = [
            *messages,
            {"role": "assistant", "content": resp.text},
            {
                "role": "user",
                "content": (
                    "Your previous response could not be used as the required JSON forecast. "
                    f"Error: {error_text}.{bounds_text} "
                    "Correct the forecast while preserving your reasoning as closely as possible, "
                    "and reply with the exact JSON format below."
                    + chr(10)
                    + chr(10)
                    + _output_format_instructions(question)
                    + (prose_instructions(question) if _PROSE_RETRY.get() else "")
                ),
            },
        ]
        retry_resp = await client.complete(model=model, system_prompt=system_prompt, messages=retry_messages)
        retry_resp.usage.add(resp.usage)
        try:
            pred = parse_prediction(question, retry_resp.text)
        except ValueError as retry_err:
            if not isinstance(question, NumericQuestion):
                if retry_resp.provider == FREE_PROVIDER:
                    raise DebateModelsUnavailableError(
                        f"Free model {retry_resp.model} returned no usable forecast: {retry_err}"
                    ) from retry_err
                raise
            try:
                pred = _project_extreme_numeric_prediction(question, retry_resp.text)
            except (ValueError, KeyError, TypeError):
                if retry_resp.provider == FREE_PROVIDER:
                    raise DebateModelsUnavailableError(
                        f"Free model {retry_resp.model} returned no usable forecast: {retry_err}"
                    ) from retry_err
                raise retry_err from None
            logger.warning(
                "Numeric forecast from model=%s remained entirely beyond an open bound; projected to nearest edge",
                model,
            )
        combined_text = f"{resp.text}\n\n{retry_resp.text}"
        return (
            ModelTurnResponse(
                text=combined_text,
                model=retry_resp.model,
                provider=retry_resp.provider,
                search_backend=retry_resp.search_backend,
                usage=retry_resp.usage,
            ),
            pred,
        )


async def _run_debate(  # noqa: PLR0914, PLR0915
    question: MetaculusQuestion,
    *,
    config: DebateConfig | None = None,
    client: DebateModelClient | None = None,
    market_snapshot: str = "",
) -> DebateResult:
    """Run the forecaster-vs-fresh-critic debate for up to ``config.max_rounds`` rounds."""
    cfg = config or DebateConfig.from_env()
    active_client: DebateModelClient = client or DebateWebSearchClient(cfg)
    total_usage = UsageStats()

    # Round 0: Initial forecaster prediction
    initial_prompt = prompt_for_comment(
        build_initial_forecaster_prompt(question, market_snapshot=market_snapshot), question, cfg.comment_style
    )
    forecaster_messages: list[dict[str, str]] = [{"role": "user", "content": initial_prompt}]
    init_resp, init_pred = await _call_and_parse(
        client=active_client,
        question=question,
        model=cfg.forecaster_model,
        system_prompt=FORECASTER_SYSTEM_PROMPT,
        messages=forecaster_messages,
    )
    forecaster_messages.append({"role": "assistant", "content": init_resp.text})
    total_usage.add(init_resp.usage)

    initial_turn = DebateTurn(
        role="forecaster",
        round_num=0,
        model=init_resp.model,
        provider=init_resp.provider,
        search_backend=init_resp.search_backend,
        prediction=init_pred,
        reasoning=init_resp.text,
        usage=init_resp.usage,
    )
    logger.info(
        "DEBATE_INIT qid=%s model=%s provider=%s search=%s pred=%s searches=%d",
        question.id_of_question,
        initial_turn.model,
        initial_turn.provider,
        initial_turn.search_backend,
        format_prediction_brief(question, init_pred),
        initial_turn.usage.web_searches,
    )

    current_pred: PredictionValue = init_pred
    current_reasoning: str = init_resp.text
    rounds: list[DebateRound] = []
    agreed = False
    agreement_round: int | None = None
    last_critic_pred: PredictionValue = init_pred
    final_distance = 0.0

    for round_num in range(1, cfg.max_rounds + 1):
        critic_model = cfg.critic_models[(round_num - 1) % len(cfg.critic_models)]
        # FRESH critic: brand-new single-message context with ONLY question + current forecast
        critic_prompt = build_critic_prompt(question, current_pred, current_reasoning, market_snapshot=market_snapshot)
        critic_prompt = prompt_for_comment(critic_prompt, question, cfg.comment_style)
        critic_messages = [{"role": "user", "content": critic_prompt}]

        critic_resp, critic_pred = await _call_and_parse(
            client=active_client,
            question=question,
            model=critic_model,
            system_prompt=CRITIC_SYSTEM_PROMPT,
            messages=critic_messages,
        )
        total_usage.add(critic_resp.usage)
        last_critic_pred = critic_pred

        critic_turn = DebateTurn(
            role="critic",
            round_num=round_num,
            model=critic_resp.model,
            provider=critic_resp.provider,
            search_backend=critic_resp.search_backend,
            prediction=critic_pred,
            reasoning=critic_resp.text,
            usage=critic_resp.usage,
        )

        agreed_critic, dist_critic = predictions_agree(question, current_pred, critic_pred, cfg)
        final_distance = dist_critic
        logger.info(
            "DEBATE_CRITIC qid=%s round=%d model=%s pred=%s dist=%.4f agreed=%s searches=%d",
            question.id_of_question,
            round_num,
            critic_turn.model,
            format_prediction_brief(question, critic_pred),
            dist_critic,
            agreed_critic,
            critic_turn.usage.web_searches,
        )

        if agreed_critic:
            rounds.append(
                DebateRound(
                    round_num=round_num,
                    critic_turn=critic_turn,
                    agreed_after_critic=True,
                    distance_after_critic=dist_critic,
                )
            )
            agreed = True
            agreement_round = round_num
            break

        # Forecaster responds to the critic and can update its forecast
        rebuttal_prompt = build_forecaster_rebuttal_prompt(
            question=question,
            round_num=round_num,
            critic_model=critic_turn.model,
            critic_prediction=critic_pred,
            critic_reasoning=critic_turn.reasoning,
        )
        rebuttal_prompt = prompt_for_comment(rebuttal_prompt, question, cfg.comment_style)
        forecaster_messages.append({"role": "user", "content": rebuttal_prompt})
        upd_resp, upd_pred = await _call_and_parse(
            client=active_client,
            question=question,
            model=cfg.forecaster_model,
            system_prompt=FORECASTER_SYSTEM_PROMPT,
            messages=forecaster_messages,
        )
        forecaster_messages.append({"role": "assistant", "content": upd_resp.text})
        total_usage.add(upd_resp.usage)

        update_turn = DebateTurn(
            role="forecaster",
            round_num=round_num,
            model=upd_resp.model,
            provider=upd_resp.provider,
            search_backend=upd_resp.search_backend,
            prediction=upd_pred,
            reasoning=upd_resp.text,
            usage=upd_resp.usage,
        )
        current_pred = upd_pred
        current_reasoning = upd_resp.text

        agreed_upd, dist_upd = predictions_agree(question, current_pred, critic_pred, cfg)
        final_distance = dist_upd
        logger.info(
            "DEBATE_UPDATE qid=%s round=%d model=%s pred=%s dist=%.4f agreed=%s searches=%d",
            question.id_of_question,
            round_num,
            update_turn.model,
            format_prediction_brief(question, upd_pred),
            dist_upd,
            agreed_upd,
            update_turn.usage.web_searches,
        )

        rounds.append(
            DebateRound(
                round_num=round_num,
                critic_turn=critic_turn,
                agreed_after_critic=False,
                distance_after_critic=dist_critic,
                forecaster_update=update_turn,
                agreed_after_update=agreed_upd,
                distance_after_update=dist_upd,
            )
        )

        if agreed_upd:
            agreed = True
            agreement_round = round_num
            break

    aggregated_prediction = aggregate_debate_predictions(question, current_pred, last_critic_pred)
    k = effective_extremize_k(
        cfg,
        agreed=agreed,
        agreement_round=agreement_round,
        forecaster_reasoning=current_reasoning,
        critic_reasoning=rounds[-1].critic_turn.reasoning if rounds else "",
    )
    final_prediction = extremize_debate_prediction(question, aggregated_prediction, k)
    logger.info(
        "DEBATE_EXTREMIZE qid=%s bot=%s k=%.3f configured_k=%.3f before=%s after=%s",
        question.id_of_question,
        cfg.bot_id,
        k,
        cfg.extremize_k,
        format_prediction_brief(question, aggregated_prediction),
        format_prediction_brief(question, final_prediction),
    )
    aggregation_method = (
        f"agreed_midpoint_round_{agreement_round}"
        if agreed and agreement_round is not None
        else f"final_round_50_50_average_after_{cfg.max_rounds}_rounds"
    )

    logger.info(
        "DEBATE_FINAL qid=%s agreed=%s round=%s method=%s final=%s tokens=%d searches=%d est_cost=$%.4f",
        question.id_of_question,
        agreed,
        agreement_round,
        aggregation_method,
        format_prediction_brief(question, final_prediction),
        total_usage.total_tokens,
        total_usage.web_searches,
        total_usage.estimated_cost_usd,
    )

    turn_models: list[str] = []
    turns: list[DebateTurn] = [initial_turn]
    for completed_round in rounds:
        turns.append(completed_round.critic_turn)
        if completed_round.forecaster_update is not None:
            turns.append(completed_round.forecaster_update)
    for turn in turns:
        label = f"{turn.role}={turn.provider}:{turn.model}"
        if label not in turn_models:
            turn_models.append(label)
    logger.info(
        "DEBATE_FORECAST_MODELS qid=%s bot=%s models=%s",
        question.id_of_question,
        cfg.bot_id,
        ",".join(turn_models),
    )

    return DebateResult(
        question_type=_question_type_label(question),
        initial_turn=initial_turn,
        rounds=rounds,
        agreed=agreed,
        agreement_round=agreement_round,
        final_prediction=final_prediction,
        final_distance=final_distance,
        aggregation_method=aggregation_method,
        total_usage=total_usage,
        aggregated_prediction=aggregated_prediction,
        extremize_k=k,
        search_results=list(_DEBATE_RESEARCH.get() or []),
        market_snapshot=market_snapshot if cfg.comment_style == "prose" else "",
    )


async def run_debate(
    question: MetaculusQuestion,
    *,
    config: DebateConfig | None = None,
    client: DebateModelClient | None = None,
    market_snapshot: str = "",
) -> DebateResult:
    """Run the debate, collecting retrieved evidence only for the prose comment style."""
    cfg = config or DebateConfig.from_env()
    if cfg.comment_style != "prose":
        return await _run_debate(question, config=cfg, client=client, market_snapshot=market_snapshot)
    research_token = _DEBATE_RESEARCH.set([])
    retry_token = _PROSE_RETRY.set(True)
    try:
        return await _run_debate(question, config=cfg, client=client, market_snapshot=market_snapshot)
    finally:
        _PROSE_RETRY.reset(retry_token)
        _DEBATE_RESEARCH.reset(research_token)


def format_debate_summary(question: MetaculusQuestion, result: DebateResult) -> str:
    """Format a compact Markdown debate summary for the published comment."""
    outcome = (
        f"Agreed in Round {result.agreement_round}"
        if result.agreed
        else f"No agreement after {len(result.rounds)} rounds (50/50 average of final forecaster & critic)"
    )
    lines = [
        "### Forecaster vs. Fresh Critic Debate Summary",
        "",
        f"- **Outcome:** {outcome}",
        f"- **Final Forecast:** {format_prediction_brief(question, result.final_prediction)}",
        f"- **Final Distance:** {result.final_distance:.4f} ({result.aggregation_method})",
        f"- **Usage:** {result.total_usage.total_tokens:,} tokens, {result.total_usage.web_searches} web/news searches, ~${result.total_usage.estimated_cost_usd:.4f}",
        "",
        "| Stage | Role | Model | Search | Forecast | Distance |",
        "|---|---|---|---|---|---|",
        (
            f"| Init | Forecaster | `{result.initial_turn.model}` | {result.initial_turn.search_backend} "
            f"({result.initial_turn.usage.web_searches}) | "
            f"{format_prediction_brief(question, result.initial_turn.prediction)} | — |"
        ),
    ]
    for r in result.rounds:
        c = r.critic_turn
        status = " (agreed)" if r.agreed_after_critic else ""
        lines.append(
            f"| R{r.round_num} | Fresh Critic | `{c.model}` | {c.search_backend} ({c.usage.web_searches}) | "
            f"{format_prediction_brief(question, c.prediction)} | {r.distance_after_critic:.4f}{status} |"
        )
        if r.forecaster_update is not None:
            u = r.forecaster_update
            u_status = " (agreed)" if r.agreed_after_update else ""
            dist_str = f"{r.distance_after_update:.4f}{u_status}" if r.distance_after_update is not None else "—"
            lines.append(
                f"| R{r.round_num} | Forecaster Update | `{u.model}` | {u.search_backend} ({u.usage.web_searches}) | "
                f"{format_prediction_brief(question, u.prediction)} | {dist_str} |"
            )
    return "\n".join(lines)


_ABBREVIATIONS = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "st.",
        "vs.",
        "e.g.",
        "i.e.",
        "jan.",
        "feb.",
        "mar.",
        "apr.",
        "jun.",
        "jul.",
        "aug.",
        "sep.",
        "sept.",
        "oct.",
        "nov.",
        "dec.",
        "inc.",
        "approx.",
    }
)


_COUNTRY_NOUNS = frozenset({"Congress", "Government", "Senate", "House", "President", "Federal"})


def _first_sentence(text: str) -> str:
    text = " ".join(text.split())
    for match in re.finditer(r"[.!?]+[\"')\]\u201d\u2019]*(?=\s|$)", text):
        prefix = text[: match.end()]
        word = prefix.split()[-1].lower().strip("\"'(\u201c\u2018")
        if match.end() < len(text) and (word in _ABBREVIATIONS or word in {"u.s.", "u.k.", "e.u."}):
            following = text[match.end() :].lstrip()
            # "The U.S. Congress" continues; "in the U.S. Prices rose" starts a new sentence.
            if (
                word not in {"u.s.", "u.k.", "e.u."}
                or following[:1].islower()
                or following.split()[0] in _COUNTRY_NOUNS
            ):
                continue
        return prefix.strip()
    return text


def _extract_key_drivers_one_line(reasoning: str, max_chars: int = 260) -> str:
    """Extract one sentence describing the key drivers from the final reasoning."""
    fence = chr(96) * 3
    cleaned = re.sub(re.escape(fence) + r".*?" + re.escape(fence), "", reasoning, flags=re.DOTALL)
    sentence = ""
    for raw_line in cleaned.splitlines():
        line = re.sub(r"[#*_" + re.escape(chr(96)) + r"]+", "", raw_line).strip(" -\t")
        line = re.sub(r"^(?:\d+[.)]\s+)", "", line)
        line = re.sub(r"^key drivers\s*:\s*", "", line, flags=re.IGNORECASE).strip()
        if len(line) < 25 or line.endswith(":") or line.startswith(("{", "}")):
            continue
        sentence = _first_sentence(line)
        break
    if not sentence:
        return "Grounded in Tavily news search, prediction-market signals, and base-rate calibration."
    if len(sentence) > max_chars:
        shortened = sentence[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
        return shortened + "."
    if not re.search(r"[.!?]+[\"')\]\u201d\u2019]*$", sentence):
        sentence = sentence.rstrip(" ,;:-") + "."
    return sentence


def _display_name(question: MetaculusQuestion, bot_id: str) -> str:
    if bot_id == "bot_2":
        return "Tude"
    host = (urlparse(question.page_url or "").hostname or "").lower()
    return "Tudeap" if host == MANTIC_HOST or host.endswith("." + MANTIC_HOST) else "OracleDeckv1"


def format_brief_debate_comment(
    question: MetaculusQuestion,
    result: DebateResult,
    *,
    bot_id: str = "bot_1",
    display_name: str = "",
) -> str:
    """Build a brief forecast comment: final number, key drivers, debate convergence."""
    final_str = format_prediction_brief(question, result.final_prediction)
    final_reasoning = (
        result.rounds[-1].forecaster_update.reasoning
        if result.rounds and result.rounds[-1].forecaster_update is not None
        else result.initial_turn.reasoning
    )
    drivers = _extract_key_drivers_one_line(final_reasoning)
    name = display_name or _display_name(question, bot_id)
    if result.agreed and result.agreement_round is not None:
        conv = (
            f"Debate ({name}) converged in "
            f"Round {result.agreement_round} (distance {result.final_distance:.3f}; "
            f"{result.total_usage.web_searches} Tavily searches)."
        )
    else:
        conv = (
            f"Debate ({name}) completed "
            f"{len(result.rounds)} rounds without full agreement; finalized via 50/50 average "
            f"of the final forecaster and critic estimates ({result.total_usage.web_searches} Tavily searches)."
        )
    return f"# Forecast: {final_str}\n\n**Key drivers:** {drivers}\n\n**Convergence:** {conv}"


async def run_debate_for_pipeline(
    question: MetaculusQuestion,
    *,
    config: DebateConfig | None = None,
    client: DebateModelClient | None = None,
    market_snapshot: str = "",
) -> tuple[ResearchWithPredictions[Any], DebateResult]:
    """Run debate and package into ResearchWithPredictions for TemplateForecaster."""
    cfg = config or DebateConfig.from_env()
    result = await run_debate(question, config=cfg, client=client, market_snapshot=market_snapshot)
    brief_comment = (
        format_prose_debate_comment(question, result)
        if cfg.comment_style == "prose"
        else format_brief_debate_comment(question, result, bot_id=cfg.bot_id, display_name=cfg.display_name)
    )
    summary_md = format_debate_summary(question, result)
    prediction = ReasonedPrediction(
        prediction_value=result.final_prediction,
        reasoning=brief_comment,
    )
    rwp: ResearchWithPredictions[Any] = ResearchWithPredictions(
        research_report=summary_md,
        summary_report=brief_comment,
        predictions=[prediction],
    )
    return rwp, result


__all__ = [
    "CRITIC_SYSTEM_PROMPT",
    "FORECASTER_SYSTEM_PROMPT",
    "STANDARD_PERCENTILES",
    "DebateConfig",
    "DebateModelClient",
    "DebateResult",
    "DebateRound",
    "DebateTurn",
    "DebateWebSearchClient",
    "ModelTurnResponse",
    "UsageStats",
    "aggregate_debate_predictions",
    "build_critic_prompt",
    "build_forecaster_rebuttal_prompt",
    "build_initial_forecaster_prompt",
    "format_brief_debate_comment",
    "format_debate_summary",
    "format_prediction_brief",
    "parse_prediction",
    "prediction_distance",
    "predictions_agree",
    "resolve_openai_model",
    "resolve_openrouter_model",
    "run_debate",
    "run_debate_for_pipeline",
    "tavily_search",
]
