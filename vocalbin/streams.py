import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import suppress
from enum import Enum
from types import TracebackType
from typing import Any, Self

from vocalbin.audio import Audio, AudioFormat


class Flush(Enum):
    NOW = "now"


FLUSH = Flush.NOW


class Stream[T]:
    """An async iterator that releases its provider resources deterministically.

    Leaving ``async with`` or calling ``cancel()`` ends the request at once;
    plain iteration also works and cleans up when the stream is exhausted.
    """

    def __init__(self, source: AsyncGenerator[T]) -> None:
        self._source = source
        self._cancelled = False
        self._started = False
        self._consumer: asyncio.Task[Any] | None = None
        self._idle = asyncio.Event()
        self._idle.set()
        self._closing: asyncio.Task[None] | None = None
        self._close_lock = asyncio.Lock()
        self._interrupted = False
        self._cancelling = 0

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> T:
        if self._cancelled:
            await self.aclose()
            raise StopAsyncIteration
        if not self._idle.is_set():
            raise RuntimeError("Another task is already reading this stream.")
        task = asyncio.current_task()
        self._started = True
        self._consumer = task
        self._idle.clear()
        try:
            item = await anext(self._source)
            if self._cancelled:
                raise asyncio.CancelledError
            return item
        except asyncio.CancelledError:
            # cancel() interrupts the waiting consumer the way asyncio.timeout()
            # does; a cancellation requested by anyone else still propagates.
            if (
                self._interrupted
                and task is not None
                and task.uncancel() <= self._cancelling
            ):
                raise StopAsyncIteration from None
            raise
        finally:
            self._consumer = None
            self._idle.set()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    def cancel(self) -> None:
        """Stop the stream from any task, discarding output not yet consumed."""
        if self._cancelled:
            return
        self._cancelled = True
        self._interrupt()
        if self._started:
            self._closing = asyncio.create_task(self._close_source())
            self._closing.add_done_callback(_retrieve_close_error)

    async def aclose(self) -> None:
        if not self._idle.is_set():
            self.cancel()
            if self._consumer is asyncio.current_task():
                return
        elif not self._cancelled:
            self._cancelled = True
            self._interrupt()
        if self._closing is None:
            await self._close_source()
        else:
            await asyncio.shield(self._closing)

    def _interrupt(self) -> None:
        consumer = self._consumer
        if consumer is not None:
            self._interrupted = True
            self._cancelling = consumer.cancelling()
            consumer.cancel()

    async def _close_source(self) -> None:
        await self._idle.wait()
        async with self._close_lock:
            await self._source.aclose()


class SpeechStream(Stream[bytes]):
    def __init__(self, source: AsyncGenerator[bytes], format: AudioFormat) -> None:
        super().__init__(source)
        self.format = format

    async def read(self) -> Audio:
        async with self:
            chunks = [chunk async for chunk in self]
        return Audio(b"".join(chunks), self.format)


class SpeechSession(SpeechStream):
    """A duplex synthesis request: text goes in while audio comes out.

    Entering the session starts the request, so text is forwarded as soon as it
    is sent instead of when the first audio chunk is awaited.
    """

    def __init__(
        self,
        synthesize: Callable[[AsyncIterator[str | Flush]], AsyncGenerator[bytes]],
        format: AudioFormat,
    ) -> None:
        self._input: asyncio.Queue[str | Flush | None] = asyncio.Queue()
        self._finished = False
        self._ahead: asyncio.Future[bytes] | None = None
        super().__init__(synthesize(self._drain_input()), format)

    async def _drain_input(self) -> AsyncIterator[str | Flush]:
        while (item := await self._input.get()) is not None:
            yield item

    async def send(self, text: str) -> None:
        self._put(text)

    async def flush(self) -> None:
        """Ask the provider to synthesize the text sent so far."""
        self._put(FLUSH)

    async def finish(self) -> None:
        """Signal the end of the text; audio keeps arriving until it is drained."""
        if not self._finished:
            self._finished = True
            self._input.put_nowait(None)

    def _put(self, item: str | Flush) -> None:
        if self._finished or self._cancelled:
            raise RuntimeError("The session no longer accepts text.")
        self._input.put_nowait(item)

    def _read_ahead(self) -> asyncio.Future[bytes]:
        if self._ahead is None:
            self._started = True
            self._ahead = asyncio.ensure_future(anext(self._source))
        return self._ahead

    async def __aenter__(self) -> Self:
        if not self._cancelled:
            self._read_ahead()
        return self

    async def __anext__(self) -> bytes:
        if self._cancelled:
            await self.aclose()
            raise StopAsyncIteration
        try:
            chunk = await self._read_ahead()
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if self._cancelled and (task is None or not task.cancelling()):
                raise StopAsyncIteration from None
            raise
        if self._cancelled:
            raise StopAsyncIteration
        self._ahead = None
        self._read_ahead()
        return chunk

    def _interrupt(self) -> None:
        if self._ahead is not None:
            self._ahead.cancel()

    async def _close_source(self) -> None:
        ahead = self._ahead
        if ahead is not None:
            await asyncio.wait({ahead})
            if not ahead.cancelled():
                # Marks a failure nobody awaited as retrieved.
                ahead.exception()
        await super()._close_source()


def _retrieve_close_error(task: asyncio.Task[None]) -> None:
    with suppress(asyncio.CancelledError):
        task.exception()
