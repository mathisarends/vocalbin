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
    Encoding,
    LiveAudio,
    ProviderError,
    deepgram,
)
from vocalbin.deepgram import Transcriber, Voice

deepgram_sdk = pytest.importorskip("deepgram")
httpx = pytest.importorskip("httpx")
websockets_server = pytest.importorskip("websockets.asyncio.server")

type Handler = Callable[[Any], Awaitable[None]]


@asynccontextmanager
async def deepgram_server(handler: Handler) -> AsyncIterator[Any]:
    async with websockets_server.serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()
        url = f"ws://{host}:{port}"
        environment = deepgram_sdk.DeepgramClientEnvironment(
            base=url, production=url, agent=url, agent_rest=url
        )
        yield deepgram_sdk.AsyncDeepgramClient(api_key="test", environment=environment)


def live_audio() -> LiveAudio:
    async def microphone() -> AsyncIterator[bytes]:
        yield b"audio"

    return LiveAudio(microphone(), sample_rate=16000)


async def phrases(*chunks: str) -> AsyncIterator[str]:
    for chunk in chunks:
        yield chunk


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

    async with deepgram_server(handler) as sdk:
        transcriber = Transcriber(sdk=sdk, language=["de", "en"])
        async with transcriber.listen(live_audio()) as turns:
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
    assert warning == deepgram.events.StreamWarning(
        request_id="id", code="SLOW", description="Audio is late"
    )
    assert isinstance(turn, deepgram.events.TurnEnd)
    assert turn.words == (
        deepgram.events.Word(word="Moin", confidence=0.9, start=0.2, end=0.5),
    )
    assert turn.languages == ("de",)
    assert turn.languages_hinted == ("de", "en")


async def test_deepgram_sdk_reports_flux_failures_after_unknown_messages() -> None:
    async def handler(socket: Any) -> None:
        await socket.recv()
        await socket.send(json.dumps({"type": "NewMessage"}))
        failure = {
            "type": "Error",
            "sequence_id": 0,
            "code": "INVALID",
            "description": "Bad audio",
        }
        await socket.send(json.dumps(failure))

    async with deepgram_server(handler) as sdk:
        with pytest.raises(ProviderError, match="Bad audio"):
            await Transcriber(sdk=sdk).listen(live_audio())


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

    async with (
        deepgram_server(handler) as sdk,
        Voice(sdk=sdk).speak(phrases("Moin")) as speech,
    ):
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

    async with asyncio.timeout(5), deepgram_server(handler) as sdk:
        voice = Voice(
            "flux-haley-en",
            sdk=sdk,
            format=AudioFormat(Encoding.PCM_S16LE, 44100),
            speed=1.15,
            expressivity=0,
            normalize_volume=False,
        )
        async with voice:
            await voice.warm_up()
            first = await voice.speak(phrases("one. "))
            second = await voice.speak("two")

    assert first == Audio(b"one. ", AudioFormat(Encoding.PCM_S16LE, 44100))
    assert second.data == b"two"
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

    async with asyncio.timeout(5), deepgram_server(handler) as sdk:
        voice = Voice("flux-haley-en", sdk=sdk)
        await voice.warm_up()
        for _ in range(2):
            closed.clear()
            async with voice.speak("Hello") as speech:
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

    async with asyncio.timeout(5), deepgram_server(handler) as sdk:
        with pytest.raises(ProviderError, match="Invalid control") as error:
            await Voice("flux-haley-en", sdk=sdk).speak(phrases("Hello"))

    assert error.value.error_code == "DATA-0002"
    assert "SYNTHESIS_RETRYING: Retrying" in caplog.text


async def test_deepgram_sdk_speaks_a_complete_flux_text_over_http() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v2/speak"
        assert dict(request.url.params) == {
            "model": "flux-haley-en",
            "encoding": "linear16",
            "sample_rate": "24000",
            "normalize_volume": "false",
            "container": "none",
        }
        assert json.loads(request.content) == {"text": "Hello"}
        return httpx.Response(200, content=b"pcm")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        sdk = deepgram_sdk.AsyncDeepgramClient(api_key="test", httpx_client=http)
        voice = Voice("flux-haley-en", sdk=sdk, normalize_volume=False)
        audio = await voice.speak("Hello")

    assert audio == Audio(b"pcm", AudioFormat(Encoding.PCM_S16LE, 24000))


@pytest.mark.parametrize("encoding", [Encoding.MULAW, Encoding.ALAW])
async def test_deepgram_sdk_describes_headerless_phone_audio(
    encoding: Encoding,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/listen"
        assert dict(request.url.params) == {
            "model": "nova-3",
            "encoding": encoding.value,
            "sample_rate": "8000",
        }
        assert request.content == b"call"
        channel = {"alternatives": [{"transcript": "Hello"}]}
        return httpx.Response(
            200,
            json={
                "metadata": {"request_id": "id"},
                "results": {"channels": [channel]},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        sdk = deepgram_sdk.AsyncDeepgramClient(api_key="test", httpx_client=http)
        recording = Audio(b"call", AudioFormat(encoding, 8000))
        transcript = await Transcriber(sdk=sdk).listen(recording)

    assert transcript.text == "Hello"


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

    async with (
        asyncio.timeout(5),
        deepgram_server(handler) as sdk,
        Voice(sdk=sdk) as voice,
    ):
        await voice.warm_up()
        first = await voice.speak("one")
        await disconnected.wait()
        second = await voice.speak("two")

    assert requests == ["one", "two"]
    assert first.data == second.data == b"audio"


async def test_deepgram_sdk_reports_aura_warnings() -> None:
    async def handler(socket: Any) -> None:
        await socket.recv()
        warning = {"type": "Warning", "description": "Too long", "code": "TEXT"}
        await socket.send(json.dumps(warning))
        await socket.wait_closed()

    async with deepgram_server(handler) as sdk:
        with pytest.raises(ProviderError, match="Too long") as error:
            await Voice(sdk=sdk).speak(phrases("Moin"))

    assert error.value.error_code == "TEXT"


async def test_deepgram_sdk_transport_timeouts_are_provider_errors() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Read timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as http:
        sdk = deepgram_sdk.AsyncDeepgramClient(api_key="test", httpx_client=http)
        recording = Audio(b"audio", AudioFormat(Encoding.MP3))
        with pytest.raises(ProviderError, match="Read timed out") as speaking:
            await Voice(sdk=sdk).speak("Hello")
        with pytest.raises(ProviderError, match="Read timed out") as listening:
            await Transcriber(sdk=sdk).listen(recording)
    assert speaking.value.provider == listening.value.provider == "deepgram"
