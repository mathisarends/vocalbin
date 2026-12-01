from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Unpack

from vocalbin.cartesia._errors import translate_errors
from vocalbin.cartesia.credentials import Credentials
from vocalbin.cartesia.stt.client import SpeechToText
from vocalbin.cartesia.stt.models import SpeechToTextOptions
from vocalbin.cartesia.tts.client import TextToSpeech
from vocalbin.cartesia.tts.models import TextToSpeechOptions
from vocalbin.errors import TextToSpeechError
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
        if api_key is not None and sdk_client is not None:
            raise ValueError("Pass either 'api_key' or 'sdk_client', not both.")
        self._owns_sdk = sdk_client is None
        if sdk_client is None:
            resolved_api_key = (
                api_key
                if api_key is not None
                else Credentials().api_key.get_secret_value()
            )
            sdk_client = _create_sdk_client(resolved_api_key)
        self._sdk = sdk_client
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
        """Open the text-to-speech WebSocket that every stream shares."""
        await self._open_tts_socket()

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
                with translate_errors(TextToSpeechError):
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

    async def aclose(self) -> None:
        try:
            async with self._tts_socket_lock:
                self._closed = True
                await self._close_tts_socket()
        finally:
            if self._owns_sdk:
                await self._sdk.close()


def _create_sdk_client(api_key: str) -> AsyncCartesia:
    try:
        from cartesia import AsyncCartesia
    except ImportError as exc:
        raise ImportError("Cartesia support requires `vocalbin[cartesia]`.") from exc
    return AsyncCartesia(api_key=api_key)
