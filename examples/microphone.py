import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import sounddevice

from vocalbin import LiveAudio

SAMPLE_RATE = 24_000
CHUNK_SAMPLES = SAMPLE_RATE // 25


def microphone() -> LiveAudio:
    return LiveAudio(record(), sample_rate=SAMPLE_RATE)


async def record() -> AsyncGenerator[bytes]:
    loop = asyncio.get_running_loop()
    chunks: asyncio.Queue[bytes] = asyncio.Queue()

    def deliver(data: Any, _frames: int, _time: Any, _status: Any) -> None:
        loop.call_soon_threadsafe(chunks.put_nowait, bytes(data))

    with sounddevice.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=CHUNK_SAMPLES,
        channels=1,
        dtype="int16",
        callback=deliver,
    ):
        while True:
            yield await chunks.get()
