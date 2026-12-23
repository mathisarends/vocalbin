import asyncio
import json
import socket
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosedError

from vocalbin import (
    Audio,
    AudioFormat,
    Encoding,
    LiveAudio,
    ProviderError,
    cartesia,
    deepgram,
    openai,
)
from vocalbin.streams import Stream

cartesia_sdk = pytest.importorskip("cartesia")
deepgram_sdk = pytest.importorskip("deepgram")

type OpenStream = Callable[[str, AsyncIterator[bytes]], Stream[Any]]


def openai_listen(url: str, audio: AsyncIterator[bytes]) -> Stream[Any]:
    sdk = AsyncOpenAI(api_key="test", base_url=url.replace("ws://", "http://"))
    return openai.Transcriber(sdk=sdk).listen(LiveAudio(audio, sample_rate=16_000))


async def spoken_text() -> AsyncIterator[str]:
    yield "Moin"


def cartesia_connection(url: str) -> Any:
    return cartesia_sdk.AsyncCartesia(api_key="test", websocket_base_url=url)


def cartesia_listen(url: str, audio: AsyncIterator[bytes]) -> Stream[Any]:
    transcriber = cartesia.Transcriber(sdk=cartesia_connection(url))
    return transcriber.listen(LiveAudio(audio, sample_rate=16_000))


def cartesia_speak(url: str, audio: AsyncIterator[bytes]) -> Stream[Any]:
    return cartesia.Voice("voice", sdk=cartesia_connection(url)).speak("Moin")


def deepgram_connection(url: str) -> Any:
    environment = deepgram_sdk.DeepgramClientEnvironment(
        base=url, production=url, agent=url, agent_rest=url
    )
    return deepgram_sdk.AsyncDeepgramClient(api_key="test", environment=environment)


def deepgram_listen(url: str, audio: AsyncIterator[bytes]) -> Stream[Any]:
    transcriber = deepgram.Transcriber(sdk=deepgram_connection(url))
    return transcriber.listen(LiveAudio(audio, sample_rate=16_000))


def deepgram_speak(url: str, audio: AsyncIterator[bytes]) -> Stream[Any]:
    return deepgram.Voice(sdk=deepgram_connection(url)).speak(spoken_text())


LISTENERS = [
    pytest.param(openai_listen, id="openai"),
    pytest.param(cartesia_listen, id="cartesia"),
    pytest.param(deepgram_listen, id="deepgram"),
]
STREAMS = [
    *LISTENERS,
    pytest.param(cartesia_speak, id="cartesia-tts"),
    pytest.param(deepgram_speak, id="deepgram-tts"),
]


async def live_audio() -> AsyncIterator[bytes]:
    while True:
        yield b"\x00\x01" * 160
        await asyncio.sleep(0.01)


async def drain(stream: Stream[Any]) -> list[Any]:
    async with asyncio.timeout(10), stream:
        return [item async for item in stream]


@asynccontextmanager
async def websocket_server(
    handler: Callable[[ServerConnection], Awaitable[None]], **options: Any
) -> AsyncGenerator[str]:
    async with serve(handler, "127.0.0.1", 0, **options) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        yield f"ws://127.0.0.1:{port}"


async def drop_connection(connection: ServerConnection) -> None:
    await connection.recv()
    connection.transport.abort()


@pytest.mark.parametrize("open_stream", STREAMS)
async def test_refused_connections_are_provider_errors(open_stream: OpenStream) -> None:
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]

    with pytest.raises(ProviderError) as error:
        await drain(open_stream(f"ws://127.0.0.1:{port}", live_audio()))

    assert isinstance(error.value.__cause__, OSError)


@pytest.mark.parametrize("open_stream", STREAMS)
async def test_rejected_handshakes_report_the_status_code(
    open_stream: OpenStream,
) -> None:
    def reject(connection: ServerConnection, request: Any) -> Any:
        return connection.respond(HTTPStatus.UNAUTHORIZED, "invalid key")

    async with websocket_server(drop_connection, process_request=reject) as url:
        with pytest.raises(ProviderError) as error:
            await drain(open_stream(url, live_audio()))

    assert error.value.status_code == 401


@pytest.mark.parametrize("open_stream", STREAMS)
async def test_dropped_connections_are_provider_errors(open_stream: OpenStream) -> None:
    async with websocket_server(drop_connection) as url:
        with pytest.raises(ProviderError) as error:
            await drain(open_stream(url, live_audio()))

    assert error.value.error_code is None


@pytest.mark.parametrize("open_stream", LISTENERS)
async def test_errors_of_the_audio_source_are_not_blamed_on_the_provider(
    open_stream: OpenStream,
) -> None:
    source_error = OSError("microphone disconnected")

    async def broken_microphone() -> AsyncIterator[bytes]:
        yield b"\x00\x01" * 160
        raise source_error

    async def receive(connection: ServerConnection) -> None:
        async for _ in connection:
            pass

    async with websocket_server(receive) as url:
        with pytest.raises(OSError, match="microphone disconnected") as error:
            await drain(open_stream(url, broken_microphone()))

    assert error.value is source_error


@pytest.mark.parametrize("open_stream", [openai_listen, cartesia_listen])
async def test_a_closed_source_websocket_is_not_blamed_on_the_provider(
    open_stream: OpenStream,
) -> None:
    source_error = ConnectionClosedError(None, None)

    async def browser_audio() -> AsyncIterator[bytes]:
        yield b"\x00\x01" * 160
        raise source_error

    async def receive(connection: ServerConnection) -> None:
        async for _ in connection:
            pass

    async with websocket_server(receive) as url:
        with pytest.raises(ConnectionClosedError) as error:
            await drain(open_stream(url, browser_audio()))

    assert error.value is source_error


async def test_openai_failed_transcriptions_are_provider_errors() -> None:
    async def fail(connection: ServerConnection) -> None:
        await connection.recv()
        failure = {
            "type": "conversation.item.input_audio_transcription.failed",
            "item_id": "item",
            "error": {"message": "Audio is unintelligible", "code": "bad_audio"},
        }
        await connection.send(json.dumps(failure))
        await connection.wait_closed()

    async with websocket_server(fail) as url:
        with pytest.raises(ProviderError, match="unintelligible") as error:
            await drain(openai_listen(url, live_audio()))

    assert error.value.provider == "openai"
    assert error.value.error_code == "bad_audio"


async def test_openai_listen_explains_the_missing_websockets_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "websockets.asyncio.client", None)
    monkeypatch.setitem(sys.modules, "websockets.exceptions", None)

    with pytest.raises(ImportError, match=r"vocalbin\[realtime\]"):
        await drain(openai_listen("ws://127.0.0.1:1", live_audio()))


async def test_an_openai_answer_interrupted_mid_body_is_a_provider_error() -> None:
    class BrokenBody(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"{"
            raise httpx2.RemoteProtocolError("peer closed connection")

    recording = Audio(b"audio", AudioFormat(Encoding.MP3))

    def respond(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, stream=BrokenBody())

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        sdk = AsyncOpenAI(api_key="test", http_client=http, max_retries=0)
        with pytest.raises(ProviderError, match="Connection error") as error:
            await openai.Transcriber(sdk=sdk).listen(recording)

    assert error.value.provider == "openai"
