from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Self

from vocalbin.cartesia.credentials import Credentials
from vocalbin.cartesia.errors import translate_errors
from vocalbin.connections import KEEPALIVE_SECONDS
from vocalbin.errors import translate_network_errors

if TYPE_CHECKING:
    from cartesia import AsyncCartesia
    from cartesia.resources.tts import (
        AsyncTTSResourceConnection,
        AsyncTTSResourceConnectionManager,
    )


class SharedSocket:
    def __init__(self, sdk: AsyncCartesia) -> None:
        self._sdk = sdk
        self._connection: AsyncTTSResourceConnection | None = None
        self._manager: AsyncTTSResourceConnectionManager | None = None
        self._lock = asyncio.Lock()
        self._closed = False

    async def open(self) -> AsyncTTSResourceConnection:
        async with self._lock:
            if self._closed:
                raise RuntimeError("This Cartesia voice has been closed.")
            if (
                self._connection is not None
                and self._connection._connection.state.name != "OPEN"
            ):
                await self._release()
            if self._connection is None:
                manager = self._sdk.tts.websocket_connect()
                with translate_errors(), translate_network_errors(provider="cartesia"):
                    self._connection = await manager.__aenter__()
                self._manager = manager
            return self._connection

    async def discard(self, connection: AsyncTTSResourceConnection) -> None:
        async with self._lock:
            if self._connection is connection:
                await self._release()

    async def aclose(self) -> None:
        async with self._lock:
            self._closed = True
            await self._release()

    async def _release(self) -> None:
        manager = self._manager
        self._connection = None
        self._manager = None
        if manager is not None:
            await manager.__aexit__(None, None, None)


class Connection:
    def __init__(
        self,
        sdk: AsyncCartesia,
        socket: SharedSocket,
        *,
        owns_sdk: bool = False,
        is_borrowed: bool = False,
    ) -> None:
        self.sdk = sdk
        self.socket = socket
        self._owns_sdk = owns_sdk
        self._is_borrowed = is_borrowed

    @classmethod
    def open(cls, api_key: str | None, sdk: AsyncCartesia | None) -> Self:
        if sdk is None:
            sdk = _create_sdk(api_key)
            return cls(sdk, SharedSocket(sdk), owns_sdk=True)
        if api_key is not None:
            raise ValueError("Pass either 'api_key' or 'sdk', not both.")
        return cls(sdk, SharedSocket(sdk))

    def borrow(self) -> Self:
        return type(self)(self.sdk, self.socket, is_borrowed=True)

    async def aclose(self) -> None:
        if self._is_borrowed:
            return
        try:
            await self.socket.aclose()
        finally:
            if self._owns_sdk:
                await self.sdk.close()


def _create_sdk(api_key: str | None) -> AsyncCartesia:
    if api_key is None:
        api_key = Credentials().api_key.get_secret_value()
    try:
        import httpx
        from cartesia import AsyncCartesia, DefaultAsyncHttpxClient
    except ImportError as exc:
        raise ImportError("Cartesia support requires `vocalbin[cartesia]`.") from exc
    http = DefaultAsyncHttpxClient(
        limits=httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=KEEPALIVE_SECONDS,
        )
    )
    return AsyncCartesia(api_key=api_key, http_client=http)
