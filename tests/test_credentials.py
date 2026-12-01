import pytest
from pydantic import ValidationError

from vocalbin import cartesia, openai


def test_credentials_read_openai_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")

    credentials = openai.Credentials()

    assert credentials.api_key.get_secret_value() == "environment-key"


def test_credentials_require_openai_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="api_key"):
        openai.Credentials(_env_file=None)


def test_credentials_read_cartesia_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CARTESIA_API_KEY", "cartesia-key")

    credentials = cartesia.Credentials()

    assert credentials.api_key.get_secret_value() == "cartesia-key"


def test_credentials_require_cartesia_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CARTESIA_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="api_key"):
        cartesia.Credentials(_env_file=None)


async def test_client_uses_environment_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    async with openai.Client() as client:
        assert client.sdk.api_key == "environment-key"


async def test_explicit_api_key_takes_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    async with openai.Client(api_key="explicit-key") as client:
        assert client.sdk.api_key == "explicit-key"
