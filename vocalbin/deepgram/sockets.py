from __future__ import annotations

import asyncio
import logging
from asyncio import sleep
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterable, Callable
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    aclosing,
    asynccontextmanager,
    suppress,
)
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel

from vocalbin.deepgram.errors import translate_errors
from vocalbin.deepgram.speech import VoiceConfig
from vocalbin.errors import ProviderError, translate_network_errors
from vocalbin.tasks import stop_task
from vocalbin.text import text_chunks

if TYPE_CHECKING:
    from deepgram import AsyncDeepgramClient
    from deepgram.speak.v1.socket_client import AsyncV1SocketClient
    from deepgram.speak.v2.socket_client import AsyncV2SocketClient

logger = logging.getLogger(__name__)

_FLUSHES_PER_WINDOW = 20
_FLUSH_WINDOW_SECONDS = 60
_INTERRUPT_TIMEOUT_SECONDS = 1

type _Connection = AsyncV1SocketClient | AsyncV2SocketClient
type _Key = tuple[tuple[str, str | int | float], ...]


class SocketLease:
    def __init__(
        self,
        connection: _Connection,
        await_flush_turn: _AwaitFlushTurn,
        *,
        is_flux: bool,
    ) -> None:
        self._connection = connection
        self._await_flush_turn = await_flush_turn
        self._is_flux = is_flux
        self._complete = False
        self._pending_flushes = 0
        self._sent_text = False

    @property
    def is_complete(self) -> bool:
        return self._complete

    async def synthesize(self, text: str | AsyncIterable[str]) -> AsyncGenerator[bytes]:
        sender = asyncio.create_task(self._send(text))
        responses = self._connection.__aiter__()
        receiver = asyncio.ensure_future(anext(responses))
        sender_pending = True

        try:
            while True:
                if not sender_pending and not self._pending_flushes:
                    self._complete = True
                    break
                pending: set[asyncio.Future[Any]] = {receiver}
                if sender_pending:
                    pending.add(sender)
                done, _ = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )

                if sender in done:
                    sender_pending = False
                    sender.result()

                if receiver not in done:
                    continue
                try:
                    with translate_errors():
                        message = receiver.result()
                except StopAsyncIteration:
                    raise ProviderError(
                        "Deepgram closed the socket before synthesis was confirmed.",
                        provider="deepgram",
                    ) from None

                if isinstance(message, bytes):
                    yield message
                else:
                    self._acknowledge(message)

                receiver = asyncio.ensure_future(anext(responses))
        finally:
            await stop_task(receiver)
            await stop_task(sender)
            if self._is_flux and self._sent_text and not self._complete:
                await self._interrupt()

    async def _send(self, text: str | AsyncIterable[str]) -> None:
        async with aclosing(text_chunks(text)) as chunks:
            async for chunk in chunks:
                self._sent_text = True
                await self._send_chunk(chunk)
        if not self._is_flux:
            await self._await_flush_turn()
        self._pending_flushes += 1
        with translate_errors():
            await self._connection.send_flush()

    async def _send_chunk(self, text: str) -> None:
        if self._is_flux:
            from deepgram.speak.v2 import SpeakV2Speak

            flux = cast("AsyncV2SocketClient", self._connection)
            with translate_errors():
                await flux.send_speak(SpeakV2Speak(text=text))
        else:
            from deepgram.speak.v1.types import SpeakV1Text

            aura = cast("AsyncV1SocketClient", self._connection)
            with translate_errors():
                await aura.send_text(SpeakV1Text(text=text))

    def _acknowledge(self, message: BaseModel | dict[str, Any]) -> None:
        payload = message if isinstance(message, dict) else message.model_dump()
        audio_delivered = "SpeechMetadata" if self._is_flux else "Flushed"
        match payload.get("type"):
            case "Warning" if self._is_flux:
                logger.warning(
                    "Deepgram Flux TTS %s: %s", payload["code"], payload["description"]
                )
            case "Error" | "Warning":
                raise ProviderError(
                    payload["description"],
                    provider="deepgram",
                    error_code=payload["code"],
                )
            case message_type if (
                message_type == audio_delivered and self._pending_flushes
            ):
                self._pending_flushes -= 1

    async def _interrupt(self) -> None:
        from websockets.exceptions import ConnectionClosed

        connection = cast("AsyncV2SocketClient", self._connection)
        with suppress(ConnectionClosed, TimeoutError):
            async with asyncio.timeout(_INTERRUPT_TIMEOUT_SECONDS):
                await connection.send_interrupt()


class SocketPool:
    def __init__(self, sdk: AsyncDeepgramClient) -> None:
        self._sdk = sdk
        self._warm: dict[_Key, _Socket] = {}
        self._temporary: set[_Socket] = set()
        self._await_flush_turn = _AwaitFlushTurn()
        self._closed = False

    async def warm_up(self, config: VoiceConfig) -> None:
        self._check_open()
        socket = self._warm.setdefault(
            _key(config), _Socket(partial(self._manager, config))
        )
        async with socket.turn_lock:
            await self._open(socket)

    def is_warm(self, config: VoiceConfig) -> bool:
        return _key(config) in self._warm

    @asynccontextmanager
    async def acquire(self, config: VoiceConfig) -> AsyncGenerator[SocketLease]:
        warm = self._warm.get(_key(config))
        if warm is None:
            socket = _Socket(partial(self._manager, config))
            self._temporary.add(socket)
            try:
                connection = await self._open(socket)
                yield self._lease(connection, config)
            finally:
                try:
                    await socket.close()
                finally:
                    self._temporary.remove(socket)
            return

        async with warm.turn_lock:
            connection = await self._open(warm)
            lease = self._lease(connection, config)
            try:
                yield lease
            finally:
                if not lease.is_complete:
                    await warm.close()

    async def aclose(self) -> None:
        self._closed = True
        async with AsyncExitStack() as cleanup:
            for socket in (*self._temporary, *self._warm.values()):
                cleanup.push_async_callback(socket.close)
        self._warm.clear()

    async def _open(self, socket: _Socket) -> _Connection:
        async with socket.lifecycle_lock:
            self._check_open()
            with translate_errors(), translate_network_errors(provider="deepgram"):
                return await socket.open()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("This Deepgram voice has been closed.")

    def _manager(self, config: VoiceConfig) -> AbstractAsyncContextManager[_Connection]:
        speak = self._sdk.speak.v2 if config.is_flux else self._sdk.speak.v1
        return speak.connect(**config.socket_params())

    def _lease(self, connection: _Connection, config: VoiceConfig) -> SocketLease:
        return SocketLease(connection, self._await_flush_turn, is_flux=config.is_flux)


class _Socket:
    def __init__(
        self, connect: Callable[[], AbstractAsyncContextManager[_Connection]]
    ) -> None:
        self.turn_lock = asyncio.Lock()
        self.lifecycle_lock = asyncio.Lock()
        self._connect = connect
        self._connection: _Connection | None = None
        self._manager: AbstractAsyncContextManager[_Connection] | None = None

    async def open(self) -> _Connection:
        if _is_closed_by_peer(self._connection):
            await self._release()
        if self._connection is None:
            manager = self._connect()
            self._connection = await manager.__aenter__()
            self._manager = manager
        return self._connection

    async def close(self) -> None:
        async with self.lifecycle_lock:
            await self._release()

    async def _release(self) -> None:
        manager = self._manager
        self._manager = None
        self._connection = None
        if manager is not None:
            await manager.__aexit__(None, None, None)


class _AwaitFlushTurn:
    def __init__(self) -> None:
        self._spent: deque[float] = deque()

    async def __call__(self) -> None:
        while not self._take():  # noqa: ASYNC110 -- No event marks the end of a window.
            await sleep(_FLUSH_WINDOW_SECONDS - (monotonic() - self._spent[0]))

    def _take(self) -> bool:
        now = monotonic()
        while self._spent and now - self._spent[0] >= _FLUSH_WINDOW_SECONDS:
            self._spent.popleft()
        if len(self._spent) >= _FLUSHES_PER_WINDOW:
            return False
        self._spent.append(now)
        return True


def _is_closed_by_peer(connection: _Connection | None) -> bool:
    websocket = getattr(connection, "_websocket", None)
    return websocket is not None and websocket.state.name != "OPEN"


def _key(config: VoiceConfig) -> _Key:
    return tuple(sorted(config.socket_params().items()))
