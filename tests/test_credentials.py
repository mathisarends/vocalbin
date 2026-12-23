from pathlib import Path

import pytest
from pydantic import ValidationError

from vocalbin import cartesia, deepgram, elevenlabs, openai, piper


def test_credentials_read_openai_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")

    credentials = openai.Credentials()

    assert credentials.api_key.get_secret_value() == "environment-key"


def test_credentials_require_openai_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="api_key"):
        openai.Credentials()


def test_credentials_read_cartesia_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CARTESIA_API_KEY", "cartesia-key")

    credentials = cartesia.Credentials()

    assert credentials.api_key.get_secret_value() == "cartesia-key"


def test_credentials_require_cartesia_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CARTESIA_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="api_key"):
        cartesia.Credentials()


async def test_the_api_key_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    async with openai.Transcriber() as transcriber:
        assert transcriber.sdk.api_key == "environment-key"


async def test_explicit_api_key_takes_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    async with openai.Transcriber(api_key="explicit-key") as transcriber:
        assert transcriber.sdk.api_key == "explicit-key"


@pytest.mark.parametrize(
    ("settings", "variable"),
    [
        (openai.Credentials, "OPENAI_API_KEY"),
        (cartesia.Credentials, "CARTESIA_API_KEY"),
        (deepgram.Credentials, "DEEPGRAM_API_KEY"),
        (elevenlabs.Credentials, "ELEVENLABS_API_KEY"),
        (piper.Config, "PIPER_MODEL_PATH"),
    ],
)
def test_settings_do_not_read_a_dotenv_file_on_their_own(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    settings: type,
    variable: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(variable, raising=False)
    (tmp_path / ".env").write_text(f"{variable}=from-file\n", encoding="utf-8")

    with pytest.raises(ValidationError):
        settings()

    monkeypatch.setenv(variable, "from-environment")
    assert settings() is not None
