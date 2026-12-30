"""Per-bot profile loader backed by bots_config.toml.

Allows a single GitHub Actions workflow to run two distinct bot identities
(bot_1 and bot_2) with different Metaculus tokens, forecaster/critic models,
and debate agreement thresholds.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from metaculus_bot.debate import DebateConfig

DEFAULT_BOTS_CONFIG_PATH: Path = Path(__file__).resolve().parent.parent / "bots_config.toml"
DEFAULT_BOT_ID: str = "bot_1"


@dataclass(frozen=True)
class BotProfile:
    bot_id: str
    description: str
    metaculus_token_env: str
    mantic_token_env: str
    debate_config: DebateConfig
    metaculus_display_name: str = "OracleDeckv1"
    mantic_display_name: str = "Tudeap"

    def display_name_for(self, platform: str) -> str:
        return self.mantic_display_name if platform == "mantic" else self.metaculus_display_name


def _display_names(bot_id: str, raw: Any) -> tuple[str, str]:
    defaults = {
        "metaculus": "Tude" if bot_id == "bot_2" else "OracleDeckv1",
        "mantic": "Tude" if bot_id == "bot_2" else "Tudeap",
    }
    if raw is None:
        return defaults["metaculus"], defaults["mantic"]
    if not isinstance(raw, dict) or set(raw) - set(defaults):
        raise ValueError(f"Bot profile {bot_id!r}: display_name must be a table with metaculus and/or mantic")
    merged = {**defaults, **raw}
    for platform, text in merged.items():
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Bot profile {bot_id!r}: display_name.{platform} must be a non-empty string")
    return merged["metaculus"], merged["mantic"]


def load_bot_profiles(config_path: Path | None = None) -> dict[str, BotProfile]:
    """Load all bot profiles from bots_config.toml."""
    path = config_path or DEFAULT_BOTS_CONFIG_PATH
    raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    bots_section = raw.get("bots")
    if not isinstance(bots_section, dict) or not bots_section:
        raise ValueError(f"No [bots.*] entries found in {path}")

    base_env = DebateConfig.from_env()
    profiles: dict[str, BotProfile] = {}
    for bot_id, entry in bots_section.items():
        if not isinstance(entry, dict):
            continue
        critics_raw = entry.get("critic_models", ["gpt-5.6-sol"])
        critic_models = tuple(str(m).strip() for m in critics_raw if str(m).strip())
        if not critic_models:
            raise ValueError(f"Bot profile {bot_id!r} must define at least one critic model")

        free_raw = entry.get("free_fallback_models", list(base_env.free_fallback_models))
        if not isinstance(free_raw, list) or any(not isinstance(m, str) for m in free_raw):
            raise ValueError(f"Bot profile {bot_id!r}: free_fallback_models must be a list of model ids")

        cfg = DebateConfig(
            bot_id=str(entry.get("name", bot_id)),
            forecaster_model=str(entry.get("forecaster_model", base_env.forecaster_model)),
            critic_models=critic_models,
            max_rounds=max(1, int(entry.get("max_rounds", base_env.max_rounds))),
            provider_order=base_env.provider_order,
            binary_agreement_pp=float(entry.get("binary_agreement_pp", base_env.binary_agreement_pp)),
            mc_agreement_tvd=float(entry.get("mc_agreement_tvd", base_env.mc_agreement_tvd)),
            numeric_agreement_rel=float(entry.get("numeric_agreement_rel", base_env.numeric_agreement_rel)),
            tavily_enabled=bool(entry.get("tavily_enabled", base_env.tavily_enabled)),
            prediction_markets_enabled=bool(
                entry.get("prediction_markets_enabled", base_env.prediction_markets_enabled)
            ),
            tavily_default_topic=base_env.tavily_default_topic,
            tavily_max_results=entry.get("tavily_max_results", base_env.tavily_max_results),
            max_search_calls_per_turn=base_env.max_search_calls_per_turn,
            request_timeout_s=base_env.request_timeout_s,
            extremize_k=entry.get("extremize_k", base_env.extremize_k),
            free_fallback_models=tuple(m.strip() for m in free_raw),
            comment_style=entry.get("comment_style", "brief"),
        )
        metaculus_name, mantic_name = _display_names(bot_id, entry.get("display_name"))
        profiles[bot_id] = BotProfile(
            bot_id=bot_id,
            metaculus_display_name=metaculus_name,
            mantic_display_name=mantic_name,
            description=str(entry.get("description", "")),
            metaculus_token_env=str(entry.get("metaculus_token_env", "METACULUS_TOKEN")),
            mantic_token_env=str(entry.get("mantic_token_env", "MANTIC_TOKEN")),
            debate_config=cfg,
        )
    return profiles


def get_bot_profile(bot_id: str | None = None, config_path: Path | None = None) -> BotProfile:
    """Resolve one bot profile by id (falling back to BOT_ID env var, then bot_1)."""
    resolved_id = (bot_id or os.environ.get("BOT_ID", "")).strip() or DEFAULT_BOT_ID
    profiles = load_bot_profiles(config_path)
    if resolved_id not in profiles:
        available = ", ".join(sorted(profiles))
        raise ValueError(f"Unknown bot_id {resolved_id!r}. Available profiles: {available}")
    return profiles[resolved_id]


def activate_bot_metaculus_token(profile: BotProfile) -> None:
    """Point METACULUS_TOKEN at the profile token env var for this process (e.g. METACULUS_TOKEN_2)."""
    token_env = profile.metaculus_token_env
    if token_env == "METACULUS_TOKEN":  # noqa: S105
        return
    token_val = os.environ.get(token_env, "").strip()
    if not token_val:
        raise RuntimeError(
            f"{token_env} is not set for {profile.bot_id}; refusing to run it under another bot's Metaculus account."
        )
    os.environ["METACULUS_TOKEN"] = token_val


__all__ = [
    "DEFAULT_BOTS_CONFIG_PATH",
    "DEFAULT_BOT_ID",
    "BotProfile",
    "activate_bot_metaculus_token",
    "get_bot_profile",
    "load_bot_profiles",
]
