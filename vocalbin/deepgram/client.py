from __future__ import annotations

from typing import TYPE_CHECKING, Unpack

from vocalbin.deepgram.credentials import Credentials
from vocalbin.deepgram.stt.client import SpeechToText
from vocalbin.deepgram.stt.models import (
    SpeechToTextOptions,
    StreamingSpeechToTextOptions,
)
from vocalbin.deepgram.stt.streaming import StreamingSpeechToText
from vocalbin.deepgram.tts._connection import _SocketPool
from vocalbin.deepgram.tts.client import TextToSpeech
from vocalbin.deepgram.tts.models import TextToSpeechOptions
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
        if api_key is not None and sdk_client is not None:
            raise ValueError("Pass either 'api_key' or 'sdk_client', not both.")
        # The SDK exposes no close(); owning the transport keeps teardown explicit.
        self._http_client: httpx.AsyncClient | None = None
        if sdk_client is None:
            resolved_api_key = (
                api_key
                if api_key is not None
                else Credentials().api_key.get_secret_value()
            )
            sdk_client, self._http_client = _create_sdk_client(resolved_api_key)
        self._sdk = sdk_client
        self._tts_sockets = _SocketPool(sdk_client)

    @property
    def sdk(self) -> AsyncDeepgramClient:
        return self._sdk

    def tts(self, **options: Unpack[TextToSpeechOptions]) -> TextToSpeech:
        return TextToSpeech(self, **options)

    def stt(self, **options: Unpack[SpeechToTextOptions]) -> SpeechToText:
        """Transcribe complete recordings with the Nova models."""
        return SpeechToText(self, **options)

    def streaming_stt(
        self, **options: Unpack[StreamingSpeechToTextOptions]
    ) -> StreamingSpeechToText:
        """Follow a live conversation turn by turn with the Flux models."""
        return StreamingSpeechToText(self, **options)

    async def aclose(self) -> None:
        try:
            await self._tts_sockets.aclose()
        finally:
            if self._http_client is not None:
                await self._http_client.aclose()
                self._http_client = None


def _create_sdk_client(api_key: str) -> tuple[AsyncDeepgramClient, httpx.AsyncClient]:
    try:
        import httpx
        from deepgram import AsyncDeepgramClient
    except ImportError as exc:
        raise ImportError("Deepgram support requires `vocalbin[deepgram]`.") from exc
    http_client = httpx.AsyncClient(timeout=60.0, follow_redirects=True)
    return AsyncDeepgramClient(api_key=api_key, httpx_client=http_client), http_client
