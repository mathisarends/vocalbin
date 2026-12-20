import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextvars import ContextVar

import pytest

from vocalbin import AudioFormat, Encoding, SpeechSession, SpeechStream, Stream
from vocalbin.streams import FLUSH, Flush

PCM = AudioFormat(Encoding.PCM_S16LE, 16000)


class Source:
    def __init__(self, *items: bytes, block: bool = False) -> None:
        self.items = items
        self.block = block
        self.closed = False
        self.waiting = asyncio.Event()

    async def generate(self) -> AsyncGenerator[bytes]:
        try:
            for item in self.items:
                yield item
            if self.block:
                self.waiting.set()
                await asyncio.Event().wait()
        finally:
            self.closed = True


async def test_stream_yields_items_and_closes_when_exhausted() -> None:
    source = Source(b"a", b"b")

    assert [item async for item in Stream(source.generate())] == [b"a", b"b"]
    assert source.closed


async def test_stream_context_closes_the_source_on_early_exit() -> None:
    source = Source(b"a", b"b")

    async with Stream(source.generate()) as stream:
        async for item in stream:
            assert item == b"a"
            break

    assert source.closed


async def test_context_exit_closes_the_source_in_its_reading_context() -> None:
    scope = ContextVar("scope", default="outside")

    async def source() -> AsyncGenerator[bytes]:
        token = scope.set("inside")
        try:
            yield b"audio"
        finally:
            scope.reset(token)

    async with Stream(source()) as stream:
        assert await anext(stream) == b"audio"
        assert scope.get() == "inside"

    assert scope.get() == "outside"


async def test_cancel_before_the_next_item_ends_the_stream() -> None:
    source = Source(b"a", b"b")
    stream = Stream(source.generate())

    assert await anext(stream) == b"a"
    stream.cancel()
    stream.cancel()

    assert [item async for item in stream] == []
    assert source.closed


async def test_cancel_closes_the_request_while_playback_is_paused() -> None:
    playing = asyncio.Event()
    finish_playback = asyncio.Event()
    closed = asyncio.Event()

    async def source() -> AsyncGenerator[bytes]:
        try:
            yield b"first"
            yield b"second"
        finally:
            closed.set()

    async def play() -> list[bytes]:
        async with stream:
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)
                playing.set()
                await finish_playback.wait()
        return chunks

    stream = SpeechStream(source(), PCM)
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        playback = tasks.create_task(play())
        await playing.wait()
        stream.cancel()
        await closed.wait()
        assert not playback.done()
        finish_playback.set()

    assert playback.result() == [b"first"]


async def test_concurrent_reader_cannot_steal_the_active_read() -> None:
    source = Source(block=True)
    stream = Stream(source.generate())
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        reader = tasks.create_task(anext(stream, None))
        await source.waiting.wait()
        with pytest.raises(RuntimeError, match="already reading"):
            await anext(stream)
        await stream.aclose()
        assert source.closed
    assert reader.result() is None


async def test_cancel_discards_a_chunk_returned_during_interruption() -> None:
    reading = asyncio.Event()
    closed = asyncio.Event()

    async def source() -> AsyncGenerator[bytes]:
        try:
            reading.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield b"late data"
        finally:
            closed.set()

    stream = Stream(source())
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        reader = tasks.create_task(anext(stream, None))
        await reading.wait()
        await stream.aclose()
        assert closed.is_set()
    assert reader.result() is None


async def test_source_can_close_its_own_stream() -> None:
    async def source() -> AsyncGenerator[bytes]:
        await stream.aclose()
        await asyncio.sleep(0)
        yield b"late data"

    stream = Stream(source())
    async with asyncio.timeout(5):
        assert await anext(stream, None) is None
        await stream.aclose()


async def test_cancel_from_another_task_ends_a_waiting_consumer_cleanly() -> None:
    source = Source(b"a", block=True)
    stream = Stream(source.generate())

    async def consume() -> list[bytes]:
        return [item async for item in stream]

    consumer = asyncio.create_task(consume())
    await asyncio.wait_for(source.waiting.wait(), timeout=5)
    stream.cancel()

    assert await asyncio.wait_for(consumer, timeout=5) == [b"a"]
    assert source.closed
    assert not consumer.cancelled()


async def test_aclose_from_another_task_interrupts_the_consumer() -> None:
    source = Source(block=True)
    stream = Stream(source.generate())
    consumer = asyncio.create_task(anext(stream, None))
    await asyncio.wait_for(source.waiting.wait(), timeout=5)

    await stream.aclose()

    assert await asyncio.wait_for(consumer, timeout=5) is None
    assert source.closed


async def test_consumer_cancellation_still_propagates() -> None:
    source = Source(block=True)
    stream = Stream(source.generate())
    consumer = asyncio.create_task(anext(stream))
    await asyncio.wait_for(source.waiting.wait(), timeout=5)

    consumer.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(consumer, timeout=5)
    assert source.closed


async def test_consumer_cancellation_wins_over_a_simultaneous_stream_cancel() -> None:
    source = Source(block=True)
    stream = Stream(source.generate())
    consumer = asyncio.create_task(anext(stream))
    await asyncio.wait_for(source.waiting.wait(), timeout=5)

    stream.cancel()
    consumer.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(consumer, timeout=5)


async def test_speech_stream_reads_the_remaining_audio_with_its_format() -> None:
    stream = SpeechStream(Source(b"ab", b"cd").generate(), PCM)

    audio = await stream.read()

    assert audio.data == b"abcd"
    assert audio.format is PCM
    assert stream.format is PCM


class Synthesizer:
    def __init__(self, *, fail: bool = False) -> None:
        self.received: list[str | Flush] = []
        self.fail = fail
        self.closed = False
        self.started = asyncio.Event()

    async def __call__(self, text: AsyncIterator[str | Flush]) -> AsyncGenerator[bytes]:
        try:
            self.started.set()
            if self.fail:
                raise RuntimeError("synthesis failed")
            async for item in text:
                self.received.append(item)
                if isinstance(item, str):
                    yield item.encode()
        finally:
            self.closed = True


async def test_session_forwards_text_and_flushes_in_order() -> None:
    synthesizer = Synthesizer()

    async with SpeechSession(synthesizer, PCM) as session:
        await session.send("one")
        await session.flush()
        await session.send("two")
        await session.finish()
        await session.finish()
        audio = [chunk async for chunk in session]

    assert audio == [b"one", b"two"]
    assert synthesizer.received == ["one", FLUSH, "two"]
    assert synthesizer.closed


async def test_entering_a_session_starts_the_request_before_audio_is_awaited() -> None:
    synthesizer = Synthesizer()

    async with SpeechSession(synthesizer, PCM) as session:
        await session.send("early")
        async with asyncio.timeout(1):
            await synthesizer.started.wait()
            while not synthesizer.received:
                await asyncio.sleep(0)
        assert synthesizer.received == ["early"]

    assert synthesizer.closed


async def test_session_rejects_text_after_it_finished_or_was_cancelled() -> None:
    finished = SpeechSession(Synthesizer(), PCM)
    await finished.finish()
    with pytest.raises(RuntimeError, match="no longer accepts text"):
        await finished.send("late")

    cancelled = SpeechSession(Synthesizer(), PCM)
    cancelled.cancel()
    async with cancelled:
        with pytest.raises(RuntimeError, match="no longer accepts text"):
            await cancelled.flush()
        assert [chunk async for chunk in cancelled] == []


async def test_session_without_context_starts_on_first_read() -> None:
    synthesizer = Synthesizer()
    session = SpeechSession(synthesizer, PCM)
    await session.send("lazy")
    await session.finish()

    assert not synthesizer.started.is_set()
    assert (await session.read()).data == b"lazy"


async def test_session_cancel_from_another_task_ends_the_consumer() -> None:
    synthesizer = Synthesizer()

    async with SpeechSession(synthesizer, PCM) as session:
        await session.send("one")

        async def consume() -> list[bytes]:
            return [chunk async for chunk in session]

        consumer = asyncio.create_task(consume())
        async with asyncio.timeout(5):
            while not synthesizer.received:
                await asyncio.sleep(0)
        await asyncio.sleep(0)
        session.cancel()

        assert await asyncio.wait_for(consumer, timeout=5) == [b"one"]

    assert synthesizer.closed


async def test_session_consumer_cancellation_propagates() -> None:
    synthesizer = Synthesizer()

    async with SpeechSession(synthesizer, PCM) as session:
        consumer = asyncio.create_task(anext(session))
        await asyncio.wait_for(synthesizer.started.wait(), timeout=5)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(consumer, timeout=5)


async def test_session_cancel_discards_audio_ready_to_be_delivered() -> None:
    closed = asyncio.Event()

    async def synthesize(text: AsyncIterator[str | Flush]) -> AsyncGenerator[bytes]:
        try:
            assert await anext(text) == "hello"
            asyncio.get_running_loop().call_soon(session.cancel)
            yield b"buffered audio"
        finally:
            closed.set()

    async with asyncio.timeout(5), SpeechSession(synthesize, PCM) as session:
        await session.send("hello")
        assert await anext(session, None) is None
        await closed.wait()


async def test_session_raises_provider_failures_to_the_consumer() -> None:
    async with SpeechSession(Synthesizer(fail=True), PCM) as session:
        with pytest.raises(RuntimeError, match="synthesis failed"):
            await anext(session)


async def test_closing_a_session_discards_a_failure_nobody_awaited() -> None:
    synthesizer = Synthesizer(fail=True)

    async with SpeechSession(synthesizer, PCM):
        await synthesizer.started.wait()
        await asyncio.sleep(0)

    assert synthesizer.closed
