"""Runs the adapters through the real SDK, which the fakes cannot vouch for."""

import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from vocalbin import SpeechToTextError, TextToSpeechError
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
