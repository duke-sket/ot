"""Run-scoped circuit breaking and live discovery of free OpenRouter debate models."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import openai

logger = logging.getLogger(__name__)

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
FREE_PROVIDER = "openrouter-free"
FREE_RATE_LIMIT_COOLDOWN_S = 60.0

_BILLING_MARKERS = (
    "insufficient_quota",
    "insufficient quota",
    "insufficient credits",
    "insufficient_credits",
    "insufficient balance",
    "not enough credits",
    "no credits",
    "out of credits",
    "more credits",
    "payment required",
    "key limit exceeded",
    "key limit reached",
    "limit exceeded for this key",
    "exceeded your current quota",
    "quota exceeded",
    "quota exhausted",
    "billing",
    "spend limit",
    "spending limit",
    "usage limit",
    "budget exceeded",
    "credit balance",
    "credit_balance",
)


class ProviderAPIError(RuntimeError):
    """An error embedded in an otherwise successful provider response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class DebateModelsUnavailableError(RuntimeError):
    """No model could complete the debate; the question must not be published."""


@dataclass
class FreeModel:
    id: str
    supports_tools: bool
    reasoning: bool
    context_length: int


@dataclass
class FallbackState:
    exhausted: set[str] = field(default_factory=set)
    catalog: list[FreeModel] | None = None
    free_blocked_until: dict[str, float] = field(default_factory=dict)
    free_daily_exhausted: bool = False


_state = FallbackState()


def get_fallback_state() -> FallbackState:
    return _state


def reset_fallback_state() -> None:
    """Start a new run with paid providers available again."""
    global _state  # noqa: PLW0603
    _state = FallbackState()


def forced_free_fallback() -> bool:
    return os.environ.get("FORCE_FREE_FALLBACK", "").strip().lower() in {"1", "true", "yes", "on"}


def error_status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    if isinstance(code, str) and code.isdigit():
        return int(code)
    return None


def error_text(exc: BaseException) -> str:
    body = getattr(exc, "body", None)
    parts = [str(exc), str(getattr(exc, "code", "") or ""), str(getattr(exc, "type", "") or "")]
    if body is not None:
        parts.append(str(body))
    return " ".join(parts).lower()


def is_hard_exhaustion_text(status: int | None, text: str) -> bool:
    if status == 402:
        return True
    lowered = text.lower()
    return any(marker in lowered for marker in _BILLING_MARKERS)


def is_exhaustion_error(exc: BaseException) -> bool:
    """Quota, billing and rate-limit errors; the SDK has already retried transient 429s."""
    if isinstance(exc, DebateModelsUnavailableError):
        return False
    status = error_status(exc)
    return status == 429 or is_hard_exhaustion_text(status, error_text(exc))


def is_daily_free_limit(exc: BaseException) -> bool:
    text = error_text(exc)
    return (
        "free-models-per-day" in text
        or ("free" in text and "per-day" in text)
        or ("per day" in text and "free" in text)
    )


def mark_exhausted(provider: str, exc: BaseException) -> None:
    if provider not in _state.exhausted:
        _state.exhausted.add(provider)
        logger.warning(
            "DEBATE_CIRCUIT_OPEN provider=%s status=%s; skipping this provider for the rest of the run",
            provider,
            error_status(exc),
        )


def _zero_price(value: Any) -> bool:
    if isinstance(value, dict):
        return all(
            _zero_price(v)
            for k, v in value.items()
            if k not in {"utc_start", "utc_end", "utc_days", "min_prompt_tokens"}
        )
    if isinstance(value, list):
        return all(_zero_price(v) for v in value)
    if value is None or isinstance(value, bool):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number == 0.0


def parse_free_models(data: Any) -> list[FreeModel]:
    if not isinstance(data, list):
        raise RuntimeError("OpenRouter model catalog did not contain a model list")
    models: list[FreeModel] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        pricing = item.get("pricing")
        if not isinstance(model_id, str) or not model_id.endswith(":free") or not isinstance(pricing, dict):
            continue
        if "prompt" not in pricing or "completion" not in pricing or not _zero_price(pricing):
            continue
        architecture = item.get("architecture") or {}
        outputs = architecture.get("output_modalities", ["text"]) if isinstance(architecture, dict) else ["text"]
        if not isinstance(outputs, list) or "text" not in outputs or "audio" in outputs:
            continue
        params = item.get("supported_parameters") or []
        if not isinstance(params, list):
            continue
        context = item.get("context_length")
        models.append(
            FreeModel(
                id=model_id,
                supports_tools="tools" in params,
                reasoning="reasoning" in params or "include_reasoning" in params,
                context_length=context if isinstance(context, int) else 0,
            )
        )
    return models


async def get_free_models() -> list[FreeModel]:
    """Fetch the public catalog once per run. Never use a model whose zero price is unverified."""
    if _state.catalog is not None:
        return _state.catalog
    state = _state
    timeout = aiohttp.ClientTimeout(total=20)
    async with aiohttp.ClientSession(timeout=timeout) as session, session.get(OPENROUTER_MODELS_URL) as resp:
        if resp.status != 200:
            raise RuntimeError(f"OpenRouter model catalog returned HTTP {resp.status}")
        payload = await resp.json()
    if not isinstance(payload, dict):
        raise RuntimeError("OpenRouter model catalog returned an invalid response")
    state.catalog = parse_free_models(payload.get("data"))
    logger.info(
        "DEBATE_FREE_CATALOG free_models=%d tool_capable=%d",
        len(state.catalog),
        sum(m.supports_tools for m in state.catalog),
    )
    return state.catalog


def order_free_models(catalog: list[FreeModel], preferred: tuple[str, ...]) -> list[str]:
    """Configured models first, then other live free models (reasoning models and larger contexts first)."""
    if not preferred:
        return []
    available = {m.id: m for m in catalog}
    ordered = [m for m in dict.fromkeys(preferred) if m in available]
    others = sorted(
        (m for m in catalog if m.id not in ordered and "toolcall" not in m.id and not m.id.startswith("~")),
        key=lambda m: (not m.reasoning, -m.context_length, m.id),
    )
    return ordered + [m.id for m in others]


def free_model_blocked(model: str) -> bool:
    until = _state.free_blocked_until.get(model)
    return until is not None and time.monotonic() < until


def remember_free_failure(model: str, exc: BaseException) -> None:
    status = error_status(exc)
    if is_daily_free_limit(exc):
        _state.free_daily_exhausted = True
    if (
        status == 429
        or is_exhaustion_error(exc)
        or isinstance(exc, (TimeoutError, openai.APITimeoutError, openai.APIConnectionError))
    ):
        _state.free_blocked_until[model] = time.monotonic() + FREE_RATE_LIMIT_COOLDOWN_S
    elif status in {403, 404}:
        _state.free_blocked_until[model] = math.inf


def check_embedded_error(resp: Any) -> None:
    error = getattr(resp, "error", None)
    if error is None:
        extra = getattr(resp, "model_extra", None)
        if isinstance(extra, dict):
            error = extra.get("error")
    choices = getattr(resp, "choices", None)
    if error is None and isinstance(choices, list) and choices:
        error = getattr(choices[0], "error", None)
    if error is None and choices is not None and not isinstance(choices, list):
        return
    if error is not None:
        code: int | None = None
        message = str(error)
        if isinstance(error, dict):
            raw = error.get("code")
            message = json.dumps(error, default=str)
            if isinstance(raw, int) or (isinstance(raw, str) and raw.isdigit()):
                code = int(raw)
        raise ProviderAPIError(f"Provider returned an error: {message[:500]}", code)


PROVIDER_ERRORS: tuple[type[Exception], ...] = (
    openai.OpenAIError,
    aiohttp.ClientError,
    TimeoutError,
    RuntimeError,
    ValueError,
)


def contains_unavailable_error(exc: BaseException, seen: set[int] | None = None) -> bool:
    seen = set() if seen is None else seen
    if id(exc) in seen:
        return False
    seen.add(id(exc))
    if isinstance(exc, DebateModelsUnavailableError):
        return True
    if isinstance(exc, BaseExceptionGroup):
        return bool(exc.exceptions) and all(contains_unavailable_error(e, seen.copy()) for e in exc.exceptions)
    linked = exc.__cause__ or exc.__context__
    return linked is not None and contains_unavailable_error(linked, seen)
