from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Unpack

from vocalbin.cartesia.credentials import Credentials
from vocalbin.cartesia.errors import translate_errors
from vocalbin.cartesia.stt import SpeechToText, SpeechToTextOptions
from vocalbin.cartesia.tts import TextToSpeech, TextToSpeechOptions
from vocalbin.connections import KEEPALIVE_SECONDS
from vocalbin.errors import TextToSpeechError, translate_network_errors
from vocalbin.ports import AsyncClosable, Connectable

if TYPE_CHECKING:
    from cartesia import AsyncCartesia
    from cartesia.resources.tts import (
        AsyncTTSResourceConnection,
        AsyncTTSResourceConnectionManager,
    )


class Client(AsyncClosable, Connectable):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        sdk_client: AsyncCartesia | None = None,
    ) -> None:
        self._owns_sdk = sdk_client is None
        self._sdk: AsyncCartesia = _resolve_sdk_client(api_key, sdk_client)
        self._tts_socket: AsyncTTSResourceConnection | None = None
        self._tts_socket_manager: AsyncTTSResourceConnectionManager | None = None
        self._tts_socket_lock = asyncio.Lock()
        self._closed = False

    @property
    def sdk(self) -> AsyncCartesia:
        return self._sdk

    def tts(self, **options: Unpack[TextToSpeechOptions]) -> TextToSpeech:
        return TextToSpeech(self, **options)

    def stt(self, **options: Unpack[SpeechToTextOptions]) -> SpeechToText:
        return SpeechToText(self, **options)

    async def connect(self) -> None:
        await self._open_tts_socket()

    async def aclose(self) -> None:
        try:
            async with self._tts_socket_lock:
                self._closed = True
                await self._close_tts_socket()
        finally:
            if self._owns_sdk:
                await self._sdk.close()

    async def _open_tts_socket(self) -> AsyncTTSResourceConnection:
        async with self._tts_socket_lock:
            if self._closed:
                raise RuntimeError("The Cartesia client has been closed.")
            if (
                self._tts_socket is not None
                and self._tts_socket._connection.state.name != "OPEN"
            ):
                await self._close_tts_socket()
            if self._tts_socket is None:
                manager = self._sdk.tts.websocket_connect()
                with (
                    translate_errors(TextToSpeechError),
                    translate_network_errors(TextToSpeechError, provider="cartesia"),
                ):
                    self._tts_socket = await manager.__aenter__()
                self._tts_socket_manager = manager
            return self._tts_socket

    async def _discard_tts_socket(self, socket: AsyncTTSResourceConnection) -> None:
        async with self._tts_socket_lock:
            if self._tts_socket is socket:
                await self._close_tts_socket()

    async def _close_tts_socket(self) -> None:
        manager = self._tts_socket_manager
        self._tts_socket = None
        self._tts_socket_manager = None
        if manager is not None:
            await manager.__aexit__(None, None, None)


def _resolve_sdk_client(
    api_key: str | None, sdk_client: AsyncCartesia | None
) -> AsyncCartesia:
    if sdk_client is None:
        return _create_sdk_client(api_key)
    if api_key is not None:
        raise ValueError("Pass either 'api_key' or 'sdk_client', not both.")
    return sdk_client


def _create_sdk_client(api_key: str | None) -> AsyncCartesia:
    if api_key is None:
        api_key = Credentials().api_key.get_secret_value()
    try:
        import httpx
        from cartesia import AsyncCartesia, DefaultAsyncHttpxClient
    except ImportError as exc:
        raise ImportError("Cartesia support requires `vocalbin[cartesia]`.") from exc
    http_client = DefaultAsyncHttpxClient(
        limits=httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=KEEPALIVE_SECONDS,
        )
    )
    return AsyncCartesia(api_key=api_key, http_client=http_client)
