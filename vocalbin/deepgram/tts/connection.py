from __future__ import annotations

import asyncio
from asyncio import sleep
from collections import deque
from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deepgram import AsyncDeepgramClient
    from deepgram.speak.v1.socket_client import AsyncV1SocketClient

type _Key = tuple[tuple[str, str], ...]


class _FlushLimiter:
    def __init__(self) -> None:
        self._sent: deque[float] = deque()

    async def acquire(self) -> None:
        while True:
            now = monotonic()
            while self._sent and now - self._sent[0] >= 60:
                self._sent.popleft()
            if len(self._sent) < 20:
                self._sent.append(now)
                return
            await sleep(60 - (now - self._sent[0]))


@dataclass
class _Lease:
    connection: AsyncV1SocketClient
    limiter: _FlushLimiter
    complete: bool = False
    pending_flushes: int = 0

    async def flush(self) -> None:
        await self.limiter.acquire()
        # A response can arrive while send_flush() is still awaiting the socket.
        self.pending_flushes += 1
        await self.connection.send_flush()


@dataclass
class _WarmSocket:
    params: dict[str, str]
    # Speak v1 has no context IDs, so one socket carries one request at a time.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    connection: AsyncV1SocketClient | None = None
    manager: AbstractAsyncContextManager[AsyncV1SocketClient] | None = None

    async def close(self) -> None:
        manager = self.manager
        self.manager = None
        self.connection = None
        if manager is not None:
            await manager.__aexit__(None, None, None)


class _SocketPool:
    """Speak sockets of one client.

    Deepgram fixes the voice and audio format per socket, so a socket is kept
    warm only for options that were connected explicitly; every other request
    opens its own socket and closes it afterwards.
    """

    def __init__(self, sdk: AsyncDeepgramClient) -> None:
        self._sdk = sdk
        self._warm: dict[_Key, _WarmSocket] = {}
        self._lifecycle_lock = asyncio.Lock()
        self._temporary: set[AsyncExitStack] = set()
        self._flush_limiter = _FlushLimiter()
        self._closed = False

    async def connect(self, params: dict[str, str]) -> None:
        self._check_open()
        socket = self._warm.setdefault(_key(params), _WarmSocket(params))
        async with socket.lock:
            await self._open(socket)

    @asynccontextmanager
    async def acquire(self, params: dict[str, str]) -> AsyncGenerator[_Lease]:
        warm = self._warm.get(_key(params))
        if warm is None:
            async with AsyncExitStack() as socket:
                async with self._lifecycle_lock:
                    self._check_open()
                    manager = self._sdk.speak.v1.connect(**params)
                    connection = await socket.enter_async_context(manager)
                    self._temporary.add(socket)
                try:
                    yield _Lease(connection, self._flush_limiter)
                finally:
                    self._temporary.remove(socket)
            return

        async with warm.lock:
            lease = _Lease(await self._open(warm), self._flush_limiter)
            try:
                yield lease
            finally:
                if not lease.complete:
                    async with self._lifecycle_lock:
                        await warm.close()

    async def aclose(self) -> None:
        async with self._lifecycle_lock:
            self._closed = True
            async with AsyncExitStack() as cleanup:
                for temporary in self._temporary:
                    cleanup.push_async_callback(temporary.aclose)
                for warm in self._warm.values():
                    cleanup.push_async_callback(warm.close)
            self._warm.clear()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("The Deepgram client has been closed.")

    async def _open(self, socket: _WarmSocket) -> AsyncV1SocketClient:
        async with self._lifecycle_lock:
            self._check_open()
            if socket.connection is not None:
                # The SDK keeps the connection object after its peer closes it.
                websocket = getattr(socket.connection, "_websocket", None)
                if websocket is not None and websocket.state.name != "OPEN":
                    await socket.close()
            if socket.connection is None:
                manager = self._sdk.speak.v1.connect(**socket.params)
                socket.connection = await manager.__aenter__()
                socket.manager = manager
            return socket.connection


def _key(params: dict[str, str]) -> _Key:
    return tuple(sorted(params.items()))
