from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI

from vocalbin import openai
from vocalbin.connections import KEEPALIVE_SECONDS


async def test_idle_connections_stay_warm_between_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limits: list[httpx2.Limits] = []

    def create_http_client(**options: Any) -> httpx2.AsyncClient:
        limits.append(options["limits"])
        return httpx2.AsyncClient(**options)

    monkeypatch.setattr(
        openai.connection, "DefaultAsyncHttpxClient", create_http_client
    )
    await openai.connection.Connection.open("test", None).aclose()
    assert [limit.keepalive_expiry for limit in limits] == [KEEPALIVE_SECONDS]


async def test_an_owned_sdk_is_closed_and_an_injected_one_is_not() -> None:
    async with openai.Transcriber(api_key="test") as transcriber:
        await transcriber.with_options(language="de").aclose()
        assert not transcriber.sdk.is_closed()
    assert transcriber.sdk.is_closed()

    async with AsyncOpenAI(api_key="test") as sdk:
        with pytest.raises(ValueError, match="either"):
            openai.Transcriber(api_key="test", sdk=sdk)
        async with openai.Transcriber(sdk=sdk):
            pass
        assert not sdk.is_closed()
