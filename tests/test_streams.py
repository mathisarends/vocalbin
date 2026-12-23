import asyncio
from collections.abc import AsyncGenerator
from contextvars import ContextVar

import pytest

from vocalbin import AudioFormat, Encoding, Speech
from vocalbin.streams import Stream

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

    stream = Speech(source(), PCM)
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
