import asyncio
import json
from collections.abc import AsyncIterator

import httpx2
import pytest
from openai import AsyncOpenAI

from vocalbin import AudioFormat, Encoding, SpeechStream
from vocalbin.openai import Client, TextToSpeechFormat


class GatedAudio(httpx2.AsyncByteStream):
    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.closed = False
        self.waiting = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"first"
        self.waiting.set()
        await self.release.wait()
        yield b"second"

    async def aclose(self) -> None:
        self.closed = True


async def test_openai_tts_stream_yields_before_the_response_finishes() -> None:
    audio = GatedAudio()
    requests: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, stream=audio)

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        tts = Client(sdk_client=client).tts(instructions="Calm", speed=1.2)
        async with tts.stream(
            "Hallo", response_format=TextToSpeechFormat.PCM, instructions=None
        ) as stream:
            assert stream.format == AudioFormat(Encoding.PCM_S16LE, 24000)
            assert await asyncio.wait_for(anext(stream), 10) == b"first"
            assert not audio.release.is_set()
            assert not audio.closed
            audio.release.set()
            assert [chunk async for chunk in stream] == [b"second"]
        assert audio.closed
        body = json.loads(requests[0].content)
        assert body == {
            "input": "Hallo",
            "model": "gpt-4o-mini-tts",
            "voice": "marin",
            "response_format": "pcm",
            "speed": 1.2,
        }


@pytest.fixture
async def gated_stream() -> AsyncIterator[tuple[GatedAudio, SpeechStream]]:
    audio = GatedAudio()
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, stream=audio))
    async with AsyncOpenAI(
        api_key="test", http_client=httpx2.AsyncClient(transport=transport)
    ) as client:
        stream = Client(sdk_client=client).tts().stream("Hallo")
        yield audio, stream
        audio.release.set()
        await stream.aclose()


async def test_openai_tts_stream_closes_response_on_early_exit(
    gated_stream: tuple[GatedAudio, SpeechStream],
) -> None:
    audio, stream = gated_stream
    assert await anext(stream) == b"first"

    await stream.aclose()

    assert audio.closed


async def test_openai_tts_stream_closes_response_when_the_reader_is_cancelled(
    gated_stream: tuple[GatedAudio, SpeechStream],
) -> None:
    audio, stream = gated_stream
    assert await anext(stream) == b"first"

    task = asyncio.create_task(anext(stream))
    await asyncio.wait_for(audio.waiting.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)

    assert audio.closed


@pytest.mark.parametrize("text", ["  ", "x" * 4097])
async def test_openai_tts_stream_validates_text_before_requesting(text: str) -> None:
    async with AsyncOpenAI(api_key="test") as client:
        with pytest.raises(ValueError):
            Client(sdk_client=client).tts().stream(text)


async def test_openai_tts_stream_cancel_releases_the_response() -> None:
    audio = GatedAudio()
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, stream=audio))
    async with AsyncOpenAI(
        api_key="test", http_client=httpx2.AsyncClient(transport=transport)
    ) as client:
        stream = Client(sdk_client=client).tts().stream("Hallo")

        async def play() -> list[bytes]:
            return [chunk async for chunk in stream]

        playback = asyncio.create_task(play())
        await asyncio.wait_for(audio.waiting.wait(), timeout=5)
        stream.cancel()

        assert await asyncio.wait_for(playback, timeout=5) == [b"first"]
        assert audio.closed
