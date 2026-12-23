from __future__ import annotations

from typing import TYPE_CHECKING, Unpack

from vocalbin.connections import KEEPALIVE_SECONDS
from vocalbin.deepgram.credentials import Credentials
from vocalbin.deepgram.stt import (
    SpeechToText,
    SpeechToTextOptions,
    StreamingSpeechToText,
    StreamingSpeechToTextOptions,
)
from vocalbin.deepgram.tts import TextToSpeech, TextToSpeechOptions
from vocalbin.deepgram.tts.connection import SocketPool
from vocalbin.ports import AsyncClosable

if TYPE_CHECKING:
    import httpx
    from deepgram import AsyncDeepgramClient


class Client(AsyncClosable):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        sdk_client: AsyncDeepgramClient | None = None,
    ) -> None:
        sdk, http_client = _resolve_sdk_client(api_key, sdk_client)
        self._sdk = sdk
        self._http_client = http_client
        self._tts_sockets = SocketPool(self._sdk)

    @property
    def sdk(self) -> AsyncDeepgramClient:
        return self._sdk

    def tts(self, **options: Unpack[TextToSpeechOptions]) -> TextToSpeech:
        return TextToSpeech(self, **options)

    def stt(self, **options: Unpack[SpeechToTextOptions]) -> SpeechToText:
        return SpeechToText(self, **options)

    def streaming_stt(
        self, **options: Unpack[StreamingSpeechToTextOptions]
    ) -> StreamingSpeechToText:
        return StreamingSpeechToText(self, **options)

    async def aclose(self) -> None:
        try:
            await self._tts_sockets.aclose()
        finally:
            if self._http_client is not None:
                await self._http_client.aclose()
                self._http_client = None


def _resolve_sdk_client(
    api_key: str | None, sdk_client: AsyncDeepgramClient | None
) -> tuple[AsyncDeepgramClient, httpx.AsyncClient | None]:
    if sdk_client is None:
        return _create_sdk_client(api_key)
    if api_key is not None:
        raise ValueError("Pass either 'api_key' or 'sdk_client', not both.")
    return sdk_client, None


def _create_sdk_client(
    api_key: str | None,
) -> tuple[AsyncDeepgramClient, httpx.AsyncClient]:
    if api_key is None:
        api_key = Credentials().api_key.get_secret_value()
    try:
        import httpx
        from deepgram import AsyncDeepgramClient
    except ImportError as exc:
        raise ImportError("Deepgram support requires `vocalbin[deepgram]`.") from exc
    http_client = httpx.AsyncClient(
        timeout=60.0,
        follow_redirects=True,
        limits=httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=KEEPALIVE_SECONDS,
        ),
    )
    return AsyncDeepgramClient(api_key=api_key, httpx_client=http_client), http_client
