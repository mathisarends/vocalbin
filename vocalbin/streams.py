import asyncio
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
)
from contextlib import suppress
from enum import Enum
from types import TracebackType
from typing import Any, Self

from vocalbin.audio import Audio, AudioFormat
from vocalbin.events import Event, TurnEnd
from vocalbin.transcript import Transcript


class Flush(Enum):
    NOW = "now"


FLUSH = Flush.NOW


class Stream[T]:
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
            if self._consume_own_interrupt(task):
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

    def cancel(self) -> None:
        if self._cancelled:
            return
        self._cancelled = True
        self._interrupt()
        if self._started:
            self._closing = asyncio.create_task(self._close_source())
            self._closing.add_done_callback(_mark_failure_retrieved)

    def _interrupt(self) -> None:
        consumer = self._consumer
        if consumer is not None:
            self._interrupted = True
            self._cancelling = consumer.cancelling()
            consumer.cancel()

    def _consume_own_interrupt(self, task: asyncio.Task[Any] | None) -> bool:
        return (
            self._interrupted
            and task is not None
            and task.uncancel() <= self._cancelling
        )

    async def _close_source(self) -> None:
        await self._idle.wait()
        async with self._close_lock:
            await self._source.aclose()


class Speech(Stream[bytes]):
    def __init__(self, source: AsyncGenerator[bytes], format: AudioFormat) -> None:
        super().__init__(source)
        self.format = format

    def __await__(self) -> Generator[Any, None, Audio]:
        return self._read().__await__()

    async def _read(self) -> Audio:
        async with self:
            chunks = [chunk async for chunk in self]
        return Audio(b"".join(chunks), self.format)


class Transcription(Stream[Event]):
    def __await__(self) -> Generator[Any, None, Transcript]:
        return self._first_turn().__await__()

    async def _first_turn(self) -> Transcript:
        async with self:
            async for event in self:
                if isinstance(event, TurnEnd):
                    return Transcript(
                        text=event.transcript, raw=event.model_dump(mode="json")
                    )
        return Transcript(text="", raw="")


class RecordingTranscription[TranscriptT: Transcript](Transcription):
    def __init__(self, request: Callable[[], Awaitable[TranscriptT]]) -> None:
        self._request = request
        self._transcript: TranscriptT | None = None
        super().__init__(self._single_turn())

    def __await__(self) -> Generator[Any, None, TranscriptT]:
        return self._complete().__await__()

    async def _single_turn(self) -> AsyncGenerator[Event]:
        self._transcript = await self._request()
        yield TurnEnd(transcript=self._transcript.text)

    async def _complete(self) -> TranscriptT:
        async with self:
            await anext(self, None)
        if self._transcript is None:
            raise RuntimeError("The transcription was cancelled before it finished.")
        return self._transcript


class SpeechStream(Speech):
    async def read(self) -> Audio:
        return await self


class SpeechSession(SpeechStream):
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
        self._put(FLUSH)

    async def finish(self) -> None:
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
            _mark_failure_retrieved(ahead)
        await super()._close_source()


def _mark_failure_retrieved(future: asyncio.Future[Any]) -> None:
    with suppress(asyncio.CancelledError):
        future.exception()
