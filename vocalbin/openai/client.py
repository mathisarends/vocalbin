from typing import Unpack

import httpx2
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

from vocalbin.connections import KEEPALIVE_SECONDS
from vocalbin.openai.credentials import Credentials
from vocalbin.openai.stt import SpeechToText, SpeechToTextOptions
from vocalbin.openai.tts import TextToSpeech, TextToSpeechOptions
from vocalbin.ports import AsyncClosable


class Client(AsyncClosable):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        sdk_client: AsyncOpenAI | None = None,
    ) -> None:
        self._owns_sdk = sdk_client is None
        self._sdk = _resolve_sdk_client(api_key, sdk_client)

    @property
    def sdk(self) -> AsyncOpenAI:
        return self._sdk

    def tts(self, **options: Unpack[TextToSpeechOptions]) -> TextToSpeech:
        return TextToSpeech(self, **options)

    def stt(self, **options: Unpack[SpeechToTextOptions]) -> SpeechToText:
        return SpeechToText(self, **options)

    async def aclose(self) -> None:
        if self._owns_sdk:
            await self._sdk.close()


def _resolve_sdk_client(
    api_key: str | None, sdk_client: AsyncOpenAI | None
) -> AsyncOpenAI:
    if sdk_client is None:
        return _create_sdk_client(api_key)
    if api_key is not None:
        raise ValueError("Pass either 'api_key' or 'sdk_client', not both.")
    return sdk_client


def _create_sdk_client(api_key: str | None) -> AsyncOpenAI:
    if api_key is None:
        api_key = Credentials().api_key.get_secret_value()
    http_client = DefaultAsyncHttpxClient(
        limits=httpx2.Limits(
            max_connections=1000,
            max_keepalive_connections=100,
            keepalive_expiry=KEEPALIVE_SECONDS,
        )
    )
    return AsyncOpenAI(api_key=api_key, http_client=http_client)
