from typing import Unpack

import httpx2

from vocalbin.connections import KEEPALIVE_SECONDS
from vocalbin.elevenlabs.credentials import Credentials
from vocalbin.elevenlabs.stt import SpeechToText, SpeechToTextOptions
from vocalbin.elevenlabs.tts import TextToSpeech, TextToSpeechOptions
from vocalbin.ports import AsyncClosable


class Client(AsyncClosable):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        self._owns_http = http_client is None
        self._http = _resolve_http_client(api_key, http_client)

    @property
    def http(self) -> httpx2.AsyncClient:
        return self._http

    def tts(self, **options: Unpack[TextToSpeechOptions]) -> TextToSpeech:
        return TextToSpeech(self, **options)

    def stt(self, **options: Unpack[SpeechToTextOptions]) -> SpeechToText:
        return SpeechToText(self, **options)

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()


def _resolve_http_client(
    api_key: str | None, http_client: httpx2.AsyncClient | None
) -> httpx2.AsyncClient:
    if http_client is None:
        return _create_http_client(api_key)
    if api_key is not None:
        raise ValueError(
            "Pass either 'api_key' or an authenticated 'http_client', not both."
        )
    return http_client


def _create_http_client(api_key: str | None) -> httpx2.AsyncClient:
    credentials = Credentials() if api_key is None else Credentials(api_key=api_key)
    return httpx2.AsyncClient(
        headers={"xi-api-key": credentials.api_key.get_secret_value()},
        timeout=httpx2.Timeout(120, connect=10),
        limits=httpx2.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=KEEPALIVE_SECONDS,
        ),
    )
