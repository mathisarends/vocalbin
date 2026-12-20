import asyncio
import sys
import threading
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from types import SimpleNamespace
from typing import Any

import pytest

from vocalbin.openai.realtime import AudioStreamInput, MicrophoneInput


async def chunks(*values: bytes) -> AsyncIterator[bytes]:
    for value in values:
        yield value


async def collect(stream: AsyncIterator[bytes]) -> list[bytes]:
    return [chunk async for chunk in stream]


async def test_audio_stream_input_obeys_lifecycle() -> None:
    audio_input = AudioStreamInput(chunks(b"one", b"two"))

    assert audio_input.is_active is False
    await audio_input.start()
    assert [chunk async for chunk in audio_input.stream_chunks()] == [b"one", b"two"]

    await audio_input.stop()
    assert audio_input.is_active is False


async def test_audio_stream_input_stops_source_iteration() -> None:
    audio_input = AudioStreamInput(chunks(b"ignored"))
    await audio_input.start()
    await audio_input.stop()

    assert [chunk async for chunk in audio_input.stream_chunks()] == []


async def test_microphone_input_reports_missing_audio_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    microphone = MicrophoneInput()

    with pytest.raises(ImportError, match=r"vocalbin\[audio\]"):
        await microphone.start()


class FakeRawInputStream:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def read(self, chunk_size: int) -> tuple[bytearray, bool]:
        return bytearray(b"pcm"), False

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


async def test_microphone_input_streams_and_closes_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    streams: list[FakeRawInputStream] = []

    def create_stream(**kwargs: Any) -> FakeRawInputStream:
        stream = FakeRawInputStream(**kwargs)
        streams.append(stream)
        return stream

    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(RawInputStream=create_stream),
    )
    microphone = MicrophoneInput(device_index=3, sample_rate=24000, chunk_size=4800)

    await microphone.start()
    await microphone.start()
    iterator = microphone.stream_chunks()
    assert await anext(iterator) == b"pcm"
    assert microphone.overflow_count == 0
    monkeypatch.setattr(streams[0], "read", lambda size: (b"remaining", True))
    assert await anext(iterator) == b"remaining"
    assert microphone.overflow_count == 1
    assert microphone.is_active is True
    assert streams[0].kwargs == {
        "samplerate": 24000,
        "blocksize": 4800,
        "channels": 1,
        "dtype": "int16",
        "device": 3,
    }

    await microphone.stop()
    await microphone.stop()
    with pytest.raises(StopAsyncIteration):
        await anext(iterator)

    assert streams[0].started is True
    assert streams[0].stopped is True
    assert streams[0].closed is True


async def test_microphone_stream_ends_when_stopped_before_the_pending_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = FakeRawInputStream()
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(RawInputStream=lambda **kwargs: device),
    )
    device_is_free = threading.Event()
    reads = ThreadPoolExecutor(max_workers=1)
    reads.submit(device_is_free.wait, 5)
    asyncio.get_running_loop().set_default_executor(reads)
    microphone = MicrophoneInput()
    await microphone.start()

    reading = asyncio.create_task(collect(microphone.stream_chunks()))
    await asyncio.sleep(0)
    stopping = asyncio.create_task(microphone.stop())
    await asyncio.sleep(0)
    device_is_free.set()

    async with asyncio.timeout(10):
        assert await reading == []
        await stopping
    assert device.closed is True
    assert await collect(microphone.stream_chunks()) == []
    await microphone.stop()


@pytest.mark.parametrize(
    ("sample_rate", "duration", "frames"),
    [
        (24000, 20, 480),
        (24000, 40, 960),
        (16000, 40, 640),
        (22050, 20, 441),
        (24000, 20.01, 480),
    ],
)
async def test_microphone_duration_configures_the_actual_read_size(
    monkeypatch: pytest.MonkeyPatch, sample_rate: int, duration: float, frames: int
) -> None:
    streams: list[FakeRawInputStream] = []

    def create_stream(**kwargs: Any) -> FakeRawInputStream:
        stream = FakeRawInputStream(**kwargs)
        streams.append(stream)
        return stream

    monkeypatch.setitem(
        sys.modules, "sounddevice", SimpleNamespace(RawInputStream=create_stream)
    )
    microphone = MicrophoneInput(sample_rate=sample_rate, chunk_duration_ms=duration)
    assert microphone.sample_rate == sample_rate
    assert microphone.chunk_size == frames
    assert microphone.chunk_duration_ms == frames * 1000 / sample_rate
    await microphone.start()
    async with aclosing(microphone.stream_chunks()) as iterator:
        assert await anext(iterator) == b"pcm"
    await microphone.stop()
    assert streams[0].kwargs["blocksize"] == frames


def test_microphone_preserves_the_existing_default_and_positional_arguments() -> None:
    assert MicrophoneInput().chunk_size == 4800
    assert MicrophoneInput().chunk_duration_ms == 200
    assert MicrophoneInput(None, 16000).chunk_size == 4800
    assert MicrophoneInput(None, 16000, 1600).chunk_duration_ms == 100


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"sample_rate": 0}, id="zero-rate"),
        pytest.param({"sample_rate": -1}, id="negative-rate"),
        pytest.param({"sample_rate": 16000.5}, id="fractional-rate"),
        pytest.param({"chunk_size": 0}, id="zero-size"),
        pytest.param({"chunk_size": -1}, id="negative-size"),
        pytest.param({"chunk_size": 2.5}, id="fractional-size"),
        pytest.param({"chunk_duration_ms": 0}, id="zero-duration"),
        pytest.param({"chunk_duration_ms": -1}, id="negative-duration"),
        pytest.param({"chunk_duration_ms": float("nan")}, id="nan-duration"),
        pytest.param({"chunk_duration_ms": float("inf")}, id="infinite-duration"),
        pytest.param({"chunk_duration_ms": 0.001}, id="duration-below-one-sample"),
        pytest.param(
            {"chunk_size": 480, "chunk_duration_ms": 20}, id="size-and-duration"
        ),
    ],
)
def test_microphone_rejects_invalid_or_conflicting_chunk_settings(
    kwargs: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        MicrophoneInput(**kwargs)
