"""Identify the platform account that owns an API token."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Any

import requests


@dataclass(frozen=True)
class AccountIdentity:
    user_id: int
    username: str


# Keyed by a digest so the token itself is never retained as a cache key.
_CACHE: dict[tuple[str, str], AccountIdentity] = {}


def resolve_account(base_url: str, token: str | None) -> AccountIdentity:
    """Read the account owning this token. Fail rather than guess another account's identity."""
    token = (token or "").strip()
    if not token:
        raise RuntimeError("Cannot identify the bot account: no platform token is set.")
    base = base_url.rstrip("/")
    key = (base, hashlib.sha256(token.encode()).hexdigest())
    if key in _CACHE:
        return _CACHE[key]
    try:
        response = requests.get(
            f"{base}/users/me/",
            headers={"Authorization": f"Token {token}"},
            timeout=20,
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not read the bot account from {base}/users/me/ ({type(exc).__name__}).") from None
    if response.status_code != 200:
        raise RuntimeError(f"Could not read the bot account from {base}/users/me/ (HTTP {response.status_code}).")
    try:
        data: Any = response.json()
    except ValueError:
        raise RuntimeError(f"{base}/users/me/ did not return JSON.") from None
    if not isinstance(data, dict):
        raise RuntimeError(f"{base}/users/me/ returned no authenticated account.")
    user_id = data.get("id")
    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
        raise RuntimeError(f"{base}/users/me/ returned no authenticated account.")
    identity = AccountIdentity(user_id=user_id, username=str(data.get("username") or ""))
    _CACHE[key] = identity
    return identity


def offline_token_env(env_name: str) -> str:
    """Use the second Metaculus account in offline tools when BOT_ID=bot_2."""
    if env_name == "METACULUS_TOKEN" and os.environ.get("BOT_ID", "").strip() == "bot_2":
        return "METACULUS_TOKEN_2"
    return env_name
