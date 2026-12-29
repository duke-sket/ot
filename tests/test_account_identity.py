from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from metaculus_bot import account_identity
from metaculus_bot.account_identity import AccountIdentity, offline_token_env, resolve_account
from metaculus_bot.bot_profiles import activate_bot_metaculus_token, get_bot_profile

METACULUS = "https://www.metaculus.com/api"
MANTIC = "https://competitions.mantic.com/api"


@pytest.fixture(autouse=True)
def clear_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(account_identity, "_CACHE", {})


def test_each_token_and_platform_resolves_its_own_account(monkeypatch: pytest.MonkeyPatch) -> None:
    accounts = {
        (METACULUS, "Token one"): {"id": 190782, "username": "OracleDeckv1"},
        (METACULUS, "Token two"): {"id": 279832, "username": "Tude"},
        (MANTIC, "Token mantic"): {"id": 101, "username": "Tudeap"},
    }
    calls: list[str] = []

    def get(url: str, **kwargs: Any) -> MagicMock:
        calls.append(url)
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = accounts[(url.removesuffix("/users/me/"), kwargs["headers"]["Authorization"])]
        assert kwargs["allow_redirects"] is False
        return response

    monkeypatch.setattr(account_identity.requests, "get", get)
    assert resolve_account(METACULUS, "one") == AccountIdentity(190782, "OracleDeckv1")
    assert resolve_account(METACULUS, "two") == AccountIdentity(279832, "Tude")
    assert resolve_account(MANTIC + "/", "mantic") == AccountIdentity(101, "Tudeap")
    assert resolve_account(METACULUS, "one").user_id == 190782
    assert len(calls) == 3


@pytest.mark.parametrize(
    ("status", "payload"),
    [(401, {}), (302, {}), (200, {}), (200, []), (200, {"id": True}), (200, {"id": 0})],
)
def test_unauthenticated_or_invalid_response_fails(monkeypatch: pytest.MonkeyPatch, status: int, payload: Any) -> None:
    response = MagicMock()
    response.status_code = status
    response.json.return_value = payload
    monkeypatch.setattr(account_identity.requests, "get", lambda *args, **kwargs: response)
    with pytest.raises(RuntimeError) as error:
        resolve_account(METACULUS, "private-test-token")
    assert "private-test-token" not in str(error.value)


def test_missing_token_and_network_error_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="no platform token"):
        resolve_account(METACULUS, None)

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise requests.ConnectionError("private-test-token")

    monkeypatch.setattr(account_identity.requests, "get", fail)
    with pytest.raises(RuntimeError, match="ConnectionError") as error:
        resolve_account(METACULUS, "private-test-token")
    assert "private-test-token" not in str(error.value)


def test_second_bot_never_falls_back_to_first_account(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("METACULUS_TOKEN", "one")
    monkeypatch.delenv("METACULUS_TOKEN_2", raising=False)
    with pytest.raises(RuntimeError, match="METACULUS_TOKEN_2"):
        activate_bot_metaculus_token(get_bot_profile("bot_2"))

    monkeypatch.setenv("BOT_ID", "bot_2")
    assert offline_token_env("METACULUS_TOKEN") == "METACULUS_TOKEN_2"
    assert offline_token_env("MANTIC_TOKEN") == "MANTIC_TOKEN"
    monkeypatch.setenv("BOT_ID", "bot_1")
    assert offline_token_env("METACULUS_TOKEN") == "METACULUS_TOKEN"
