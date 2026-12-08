import asyncio
import base64
import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import pytest
from websockets.asyncio.server import ServerConnection, serve

from vocalbin import events, openai
from vocalbin.errors import SpeechToTextError
from vocalbin.openai.realtime import Provider, SemanticVadConfig


@asynccontextmanager
async def local_provider(
    handler: Callable[[ServerConnection], Awaitable[None]],
) -> AsyncGenerator[Provider]:
    async with asyncio.timeout(5), serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        yield Provider("test-key", base_url=f"ws://127.0.0.1:{port}")


async def send(connection: ServerConnection, kind: str, **fields: Any) -> None:
    await connection.send(json.dumps({"type": kind, **fields}))


async def pcm() -> AsyncIterator[bytes]:
    yield b"\x00\x01" * 3200


async def test_openai_streaming_stt_completes_one_turn_from_live_16khz_audio() -> None:
    source_stopped = asyncio.Event()
    socket_closed = asyncio.Event()
    session_updates: list[dict[str, Any]] = []
    sent_pcm = bytearray()

    async def microphone() -> AsyncIterator[bytes]:
        try:
            yield b"\x00\x01" * 3200
            await asyncio.Event().wait()
        finally:
            source_stopped.set()

    async def handle(connection: ServerConnection) -> None:
        session_updates.append(json.loads(await connection.recv()))
        audio = json.loads(await connection.recv())
        assert audio["type"] == "input_audio_buffer.append"
        sent_pcm.extend(base64.b64decode(audio["audio"]))
        await send(
            connection,
            "input_audio_buffer.speech_started",
            item_id="first",
            audio_start_ms=0,
        )
        await send(connection, "input_audio_buffer.committed", item_id="first")
        await send(
            connection,
            "input_audio_buffer.speech_started",
            item_id="second",
            audio_start_ms=200,
        )
        await send(connection, "input_audio_buffer.committed", item_id="second")
        await send(
            connection,
            "conversation.item.input_audio_transcription.completed",
            item_id="second",
            transcript="Another turn",
        )
        for delta in ("Spiel ", "Musik"):
            await send(
                connection,
                "conversation.item.input_audio_transcription.delta",
                item_id="first",
                delta=delta,
            )
        await send(
            connection,
            "conversation.item.input_audio_transcription.completed",
            item_id="first",
            transcript=" Spiel Musik. ",
        )
        await connection.wait_closed()
        socket_closed.set()

    async with local_provider(handle) as provider:
        stt = openai.StreamingSpeechToText(
            sample_rate=16000,
            language="de",
            turn_detection=SemanticVadConfig(eagerness="auto"),
            prompt="Default context.",
            provider=provider,
        )
        async with stt.listen(microphone(), prompt="Cara asked about Sonos.") as turns:
            assert [
                await anext(turns),
                await anext(turns),
                await anext(turns),
                await anext(turns),
                await anext(turns),
            ] == [
                events.Connected(),
                events.TurnStart(),
                events.TurnUpdate(transcript="Spiel "),
                events.TurnUpdate(transcript="Spiel Musik"),
                events.TurnEnd(transcript="Spiel Musik."),
            ]
            await asyncio.wait_for(socket_closed.wait(), timeout=1)
            assert source_stopped.is_set()
            with pytest.raises(StopAsyncIteration):
                await anext(turns)

    assert len(sent_pcm) > 6400
    assert stt.options.prompt == "Default context."
    assert len(session_updates) == 1
    assert session_updates[0]["type"] == "session.update"
    audio_input = session_updates[0]["session"]["audio"]["input"]
    assert audio_input["format"] == {"type": "audio/pcm", "rate": 24000}
    assert audio_input["transcription"] == {
        "model": "gpt-transcribe",
        "language": "de",
        "prompt": "Cara asked about Sonos.",
    }
    assert audio_input["turn_detection"] == {
        "type": "semantic_vad",
        "eagerness": "auto",
    }


@pytest.mark.parametrize("speech_detected", [True, False])
async def test_openai_streaming_stt_drains_finite_audio(speech_detected: bool) -> None:
    async def handle(connection: ServerConnection) -> None:
        await connection.recv()
        assert (
            json.loads(await connection.recv())["type"] == "input_audio_buffer.append"
        )
        if speech_detected:
            await send(
                connection,
                "input_audio_buffer.speech_started",
                item_id="vad-item",
                audio_start_ms=0,
            )
        assert (
            json.loads(await connection.recv())["type"] == "input_audio_buffer.commit"
        )
        await send(connection, "input_audio_buffer.committed", item_id="manual-item")
        assert json.loads(await connection.recv())["type"] == "input_audio_buffer.clear"
        await send(connection, "input_audio_buffer.cleared")
        await send(
            connection,
            "conversation.item.input_audio_transcription.delta",
            item_id="manual-item",
            delta="Hallo",
        )
        await send(
            connection,
            "conversation.item.input_audio_transcription.completed",
            item_id="manual-item",
            transcript="Hallo",
        )

    async with local_provider(handle) as provider:
        stt = openai.StreamingSpeechToText(provider=provider)
        async with stt.listen(pcm()) as stream:
            received = [event async for event in stream]

    expected: list[events.Event] = [events.Connected()]
    if speech_detected:
        expected.extend(
            [
                events.TurnStart(),
                events.TurnUpdate(transcript="Hallo"),
                events.TurnEnd(transcript="Hallo"),
            ]
        )
    assert received == expected


async def test_openai_streaming_stt_raises_provider_errors() -> None:
    async def handle(connection: ServerConnection) -> None:
        await connection.recv()
        await send(
            connection,
            "error",
            error={
                "type": "invalid_request_error",
                "code": "invalid_value",
                "message": "Unsupported language",
            },
        )
        await connection.wait_closed()

    async with local_provider(handle) as provider:
        stt = openai.StreamingSpeechToText(provider=provider)
        async with stt.listen(pcm()) as stream:
            assert await anext(stream) == events.Connected()
            with pytest.raises(
                SpeechToTextError, match="Unsupported language"
            ) as raised:
                await anext(stream)
    assert raised.value.provider == "openai"
    assert raised.value.error_code == "invalid_value"


def test_openai_streaming_stt_requires_vad(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    stt = openai.StreamingSpeechToText()
    with pytest.raises(ValueError, match="requires turn detection"):
        stt.listen(pcm(), turn_detection=None)
