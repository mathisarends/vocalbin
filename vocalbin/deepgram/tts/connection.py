from __future__ import annotations

import asyncio
import logging
from asyncio import sleep
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterable, Callable
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
    suppress,
)
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel

from vocalbin.deepgram.tts.models import FlushMode, TextToSpeechConfig
from vocalbin.errors import TextToSpeechError
from vocalbin.streams import Flush
from vocalbin.tasks import stop_task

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
        wait_for_flush_slot: _WaitForFlushSlot,
        *,
        is_flux: bool,
    ) -> None:
        self._connection = connection
        self._wait_for_flush_slot = wait_for_flush_slot
        self._is_flux = is_flux
        self._complete = False
        self._pending_flushes = 0
        self._sent_text = False

    @property
    def is_complete(self) -> bool:
        return self._complete

    async def synthesize(
        self, text: AsyncIterable[str | Flush], flush_on: FlushMode
    ) -> AsyncGenerator[bytes]:
        sender = asyncio.create_task(self._send(text, flush_on))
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
                    message = receiver.result()
                except StopAsyncIteration:
                    raise TextToSpeechError(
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

    async def _send(
        self, text: AsyncIterable[str | Flush], flush_on: FlushMode
    ) -> None:
        unflushed_text = False
        async for chunk in text:
            if isinstance(chunk, Flush):
                if unflushed_text:
                    await self._flush()
                    unflushed_text = False
                continue
            if not chunk:
                continue
            first_chunk = not self._sent_text
            self._sent_text = True
            await self._send_chunk(chunk)
            unflushed_text = True
            if flush_on == FlushMode.CHUNK or (
                flush_on == FlushMode.FIRST_CHUNK and first_chunk
            ):
                await self._flush()
                unflushed_text = False
        if not self._sent_text:
            raise ValueError(
                "The text stream must contain at least one non-empty chunk."
            )
        if unflushed_text:
            await self._flush()

    async def _send_chunk(self, text: str) -> None:
        if self._is_flux:
            from deepgram.speak.v2 import SpeakV2Speak

            flux = cast("AsyncV2SocketClient", self._connection)
            await flux.send_speak(SpeakV2Speak(text=text))
        else:
            from deepgram.speak.v1.types import SpeakV1Text

            aura = cast("AsyncV1SocketClient", self._connection)
            await aura.send_text(SpeakV1Text(text=text))

    async def _flush(self) -> None:
        if not self._is_flux:
            await self._wait_for_flush_slot()
        self._pending_flushes += 1
        await self._connection.send_flush()

    def _acknowledge(self, message: BaseModel | dict[str, Any]) -> None:
        payload = message if isinstance(message, dict) else message.model_dump()
        audio_delivered = "SpeechMetadata" if self._is_flux else "Flushed"
        match payload.get("type"):
            case "Warning" if self._is_flux:
                logger.warning(
                    "Deepgram Flux TTS %s: %s", payload["code"], payload["description"]
                )
            case "Error" | "Warning":
                raise TextToSpeechError(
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
        self._warm: dict[_Key, _WarmSocket] = {}
        self._lifecycle_lock = asyncio.Lock()
        self._temporary: set[AsyncExitStack] = set()
        self._wait_for_flush_slot = _WaitForFlushSlot()
        self._closed = False

    async def connect(self, config: TextToSpeechConfig) -> None:
        self._check_open()
        socket = self._warm.setdefault(
            _key(config.socket_params()), _WarmSocket(partial(self._manager, config))
        )
        async with socket.lock:
            await self._open(socket)

    @asynccontextmanager
    async def acquire(self, config: TextToSpeechConfig) -> AsyncGenerator[SocketLease]:
        warm = self._warm.get(_key(config.socket_params()))
        if warm is None:
            async with AsyncExitStack() as socket:
                async with self._lifecycle_lock:
                    self._check_open()
                    manager = self._manager(config)
                    connection = await socket.enter_async_context(manager)
                    self._temporary.add(socket)
                try:
                    yield self._lease(connection, config)
                finally:
                    self._temporary.remove(socket)
            return

        async with warm.lock:
            connection = await self._open(warm)
            lease = self._lease(connection, config)
            try:
                yield lease
            finally:
                if not lease.is_complete:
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

    async def _open(self, socket: _WarmSocket) -> _Connection:
        async with self._lifecycle_lock:
            self._check_open()
            return await socket.open()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("The Deepgram client has been closed.")

    def _manager(
        self, config: TextToSpeechConfig
    ) -> AbstractAsyncContextManager[_Connection]:
        speak = self._sdk.speak.v2 if config.is_flux else self._sdk.speak.v1
        return speak.connect(**config.socket_params())

    def _lease(
        self, connection: _Connection, config: TextToSpeechConfig
    ) -> SocketLease:
        return SocketLease(
            connection, self._wait_for_flush_slot, is_flux=config.is_flux
        )


class _WarmSocket:
    def __init__(
        self, connect: Callable[[], AbstractAsyncContextManager[_Connection]]
    ) -> None:
        self.lock = asyncio.Lock()
        self._connect = connect
        self._connection: _Connection | None = None
        self._manager: AbstractAsyncContextManager[_Connection] | None = None

    async def open(self) -> _Connection:
        if _is_closed_by_peer(self._connection):
            await self.close()
        if self._connection is None:
            manager = self._connect()
            self._connection = await manager.__aenter__()
            self._manager = manager
        return self._connection

    async def close(self) -> None:
        manager = self._manager
        self._manager = None
        self._connection = None
        if manager is not None:
            await manager.__aexit__(None, None, None)


class _WaitForFlushSlot:
    def __init__(self) -> None:
        self._sent: deque[float] = deque()

    async def __call__(self) -> None:
        while True:
            now = monotonic()
            while self._sent and now - self._sent[0] >= _FLUSH_WINDOW_SECONDS:
                self._sent.popleft()
            if len(self._sent) < _FLUSHES_PER_WINDOW:
                self._sent.append(now)
                return
            await sleep(_FLUSH_WINDOW_SECONDS - (now - self._sent[0]))


def _is_closed_by_peer(connection: _Connection | None) -> bool:
    websocket = getattr(connection, "_websocket", None)
    return websocket is not None and websocket.state.name != "OPEN"


def _key(params: dict[str, Any]) -> _Key:
    return tuple(sorted(params.items()))
