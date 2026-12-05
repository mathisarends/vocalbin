"""Runs the adapters through the real SDK, which the fakes cannot vouch for."""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from vocalbin import (
    Audio,
    AudioFormat,
    Container,
    Encoding,
    SpeechToTextError,
    TextToSpeechError,
)
from vocalbin.deepgram import Client, events

deepgram = pytest.importorskip("deepgram")
websockets_server = pytest.importorskip("websockets.asyncio.server")

type Handler = Callable[[Any], Awaitable[None]]


@asynccontextmanager
async def deepgram_server(handler: Handler) -> AsyncIterator[Client]:
    async with websockets_server.serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()
        url = f"ws://{host}:{port}"
        environment = deepgram.DeepgramClientEnvironment(
            base=url, production=url, agent=url, agent_rest=url
        )
        sdk = deepgram.AsyncDeepgramClient(api_key="test", environment=environment)
        async with Client(sdk_client=sdk) as client:
            yield client


async def audio() -> AsyncIterator[bytes]:
    yield b"audio"


async def test_deepgram_sdk_carries_a_flux_conversation() -> None:
    received: list[Any] = []

    async def handler(socket: Any) -> None:
        received.append(parse_qs(urlsplit(socket.request.path).query))
        received.append(await socket.recv())
        received.append(json.loads(await socket.recv()))
        for message in (
            {"type": "Connected", "request_id": "id", "sequence_id": 0},
            {
                "type": "Warning",
                "request_id": "id",
                "sequence_id": 1,
                "code": "SLOW",
                "description": "Audio is late",
            },
            {
                "type": "TurnInfo",
                "request_id": "id",
                "sequence_id": 2,
                "event": "EndOfTurn",
                "turn_index": 0,
                "audio_window_start": 0.0,
                "audio_window_end": 1.0,
                "transcript": "Moin",
                "words": [
                    {"word": "Moin", "confidence": 0.9, "start": 0.2, "end": 0.5}
                ],
                "end_of_turn_confidence": 0.9,
                "languages": ["de"],
                "languages_hinted": ["de", "en"],
            },
        ):
            await socket.send(json.dumps(message))

    async with deepgram_server(handler) as client:
        stt = client.streaming_stt(
            model="flux-general-multi", language_hints=["de", "en"]
        )
        async with stt.listen(audio()) as turns:
            connected, warning, turn = [event async for event in turns]

    assert received == [
        {
            "model": ["flux-general-multi"],
            "encoding": ["linear16"],
            "sample_rate": ["16000"],
            "language_hint": ["de", "en"],
        },
        b"audio",
        {"type": "CloseStream"},
    ]
    assert connected.request_id == "id"
    assert warning == events.StreamWarning(
        request_id="id", code="SLOW", description="Audio is late"
    )
    assert isinstance(turn, events.TurnEnd)
    assert turn.words == [events.Word(word="Moin", confidence=0.9, start=0.2, end=0.5)]
    assert turn.languages == ["de"]
    assert turn.languages_hinted == ["de", "en"]


@pytest.mark.parametrize(
    ("message", "error", "match"),
    [
        (
            {
                "type": "Error",
                "sequence_id": 0,
                "code": "INVALID",
                "description": "Bad audio",
            },
            SpeechToTextError,
            "Bad audio",
        ),
        ({"type": "NewMessage"}, ValueError, "message type: NewMessage"),
    ],
)
async def test_deepgram_sdk_reports_flux_failures(
    message: dict[str, Any], error: type[Exception], match: str
) -> None:
    async def handler(socket: Any) -> None:
        await socket.recv()
        await socket.send(json.dumps(message))

    async with deepgram_server(handler) as client:
        with pytest.raises(error, match=match):
            async with client.streaming_stt().listen(audio()) as turns:
                await anext(turns)


async def test_deepgram_sdk_carries_aura_speech() -> None:
    received: list[Any] = []

    async def handler(socket: Any) -> None:
        received.extend([json.loads(await socket.recv()) for _ in range(2)])
        for message in (
            {"type": "Metadata", "request_id": "id"},
            {"type": "NewMessage"},
            {"type": "Flushed", "sequence_id": 0},
        ):
            if message["type"] == "Flushed":
                await socket.send(b"audio")
            await socket.send(json.dumps(message))
        await socket.wait_closed()

    async with deepgram_server(handler) as client:
        async with client.tts().stream("Moin") as speech:
            chunks = [chunk async for chunk in speech]

    assert chunks == [b"audio"]
    assert received == [{"type": "Speak", "text": "Moin"}, {"type": "Flush"}]


async def test_deepgram_sdk_drains_flux_turns_and_reuses_the_socket() -> None:
    paths: list[str] = []

    async def handler(socket: Any) -> None:
        paths.append(socket.request.path)
        async for message in socket:
            speak = json.loads(message)
            assert speak["type"] == "Speak"
            assert json.loads(await socket.recv()) == {"type": "Flush"}
            text = speak["text"]
            await socket.send(json.dumps({"type": "SpeechStarted", "speech_id": text}))
            await socket.send(json.dumps({"type": "Flushed", "speech_id": text}))
            await socket.send(text.encode())
            await socket.send(
                json.dumps(
                    {
                        "type": "SpeechMetadata",
                        "speech_id": text,
                        "audio_duration_ms": 10,
                        "input_character_count": len(text),
                        "billable_character_count": len(text),
                        "controls_applied": {
                            "pronunciations_applied": 0,
                            "breaks_applied": 0,
                            "pronunciation_warnings": 0,
                        },
                    }
                )
            )

    async def text_chunks() -> AsyncIterator[str]:
        yield "one"
        yield "two"

    async with asyncio.timeout(5), deepgram_server(handler) as client:
        tts = client.tts(
            model="flux-haley-en",
            sample_rate=44100,
            speed=1.15,
            expressivity=0,
            normalize_volume=False,
        )
        await tts.connect()
        async with tts.stream(text_chunks(), flush_on="chunk") as speech:
            chunks = [chunk async for chunk in speech]
        async with tts.session() as session:
            await session.send("three")
            await session.finish()
            next_turn = [chunk async for chunk in session]

    assert chunks == [b"one", b"two"]
    assert speech.format == AudioFormat(Encoding.PCM_S16LE, 44100)
    assert next_turn == [b"three"]
    (path,) = paths
    assert urlsplit(path).path == "/v2/speak"
    assert parse_qs(urlsplit(path).query) == {
        "model": ["flux-haley-en"],
        "encoding": ["linear16"],
        "sample_rate": ["44100"],
        "speed": ["1.15"],
        "expressivity": ["0"],
        "normalize_volume": ["false"],
    }


async def test_deepgram_sdk_interrupts_flux_and_discards_the_warm_socket() -> None:
    interrupted: list[dict[str, Any]] = []
    closed = asyncio.Event()

    async def handler(socket: Any) -> None:
        assert json.loads(await socket.recv()) == {"type": "Speak", "text": "Hello"}
        assert json.loads(await socket.recv()) == {"type": "Flush"}
        await socket.send(b"partial")
        interrupted.append(json.loads(await socket.recv()))
        await socket.wait_closed()
        closed.set()

    async with asyncio.timeout(5), deepgram_server(handler) as client:
        tts = client.tts(model="flux-haley-en")
        await tts.connect()
        for _ in range(2):
            closed.clear()
            async with tts.stream("Hello") as speech:
                assert await anext(speech) == b"partial"
                speech.cancel()
                assert [chunk async for chunk in speech] == []
            await closed.wait()

    assert interrupted == [{"type": "Interrupt"}, {"type": "Interrupt"}]


async def test_deepgram_sdk_logs_flux_warnings_and_raises_on_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def handler(socket: Any) -> None:
        await socket.recv()
        await socket.recv()
        for message in (
            {
                "type": "Warning",
                "code": "SYNTHESIS_RETRYING",
                "description": "Retrying",
            },
            {"type": "Error", "code": "DATA-0002", "description": "Invalid control"},
        ):
            await socket.send(json.dumps(message))
        await socket.close()

    async with asyncio.timeout(5), deepgram_server(handler) as client:
        with pytest.raises(TextToSpeechError, match="Invalid control") as error:
            await client.tts(model="flux-haley-en").stream("Hello").read()

    assert error.value.error_code == "DATA-0002"
    assert "SYNTHESIS_RETRYING: Retrying" in caplog.text


async def test_deepgram_sdk_uses_flux_batch_for_generate() -> None:
    import httpx

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v2/speak"
        assert dict(request.url.params) == {
            "model": "flux-haley-en",
            "encoding": "linear16",
            "sample_rate": "24000",
            "normalize_volume": "false",
        }
        assert json.loads(request.content) == {"text": "Hello"}
        return httpx.Response(200, content=b"wav")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        sdk = deepgram.AsyncDeepgramClient(api_key="test", httpx_client=http)
        async with Client(sdk_client=sdk) as client:
            audio = await client.tts(
                model="flux-haley-en", normalize_volume=False
            ).generate("Hello")

    assert audio == Audio(
        b"wav", AudioFormat(Encoding.PCM_S16LE, 24000, container=Container.WAV)
    )


async def test_deepgram_reopens_a_warm_socket_after_the_peer_closes_it() -> None:
    disconnected = asyncio.Event()
    requests: list[str] = []

    async def handler(socket: Any) -> None:
        speak = json.loads(await socket.recv())
        assert json.loads(await socket.recv()) == {"type": "Flush"}
        requests.append(speak["text"])
        await socket.send(b"audio")
        await socket.send(json.dumps({"type": "Flushed", "sequence_id": 0}))
        if len(requests) == 1:
            await socket.close()
            disconnected.set()
        else:
            await socket.wait_closed()

    async with asyncio.timeout(5), deepgram_server(handler) as client:
        tts = client.tts()
        await tts.connect()
        first = await tts.stream("one").read()
        await disconnected.wait()
        second = await tts.stream("two").read()

    assert requests == ["one", "two"]
    assert first.data == second.data == b"audio"


async def test_deepgram_sdk_reports_aura_warnings() -> None:
    async def handler(socket: Any) -> None:
        await socket.recv()
        warning = {"type": "Warning", "description": "Too long", "code": "TEXT"}
        await socket.send(json.dumps(warning))
        await socket.wait_closed()

    async with deepgram_server(handler) as client:
        with pytest.raises(TextToSpeechError, match="Too long") as error:
            async with client.tts().stream("Moin") as speech:
                await anext(speech)

    assert error.value.error_code == "TEXT"


async def test_deepgram_sdk_transport_timeouts_use_speech_errors() -> None:
    import httpx

    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Read timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as http:
        sdk = deepgram.AsyncDeepgramClient(api_key="test", httpx_client=http)
        async with Client(sdk_client=sdk) as client:
            with pytest.raises(TextToSpeechError, match="Read timed out") as tts_error:
                await client.tts().generate("Hello")
            with pytest.raises(SpeechToTextError, match="Read timed out") as stt_error:
                await client.stt().transcribe(b"audio")
    assert tts_error.value.provider == stt_error.value.provider == "deepgram"
