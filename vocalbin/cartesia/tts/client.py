from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from typing import TYPE_CHECKING, Any, Self, Unpack

from vocalbin import ports
from vocalbin.audio import Audio
from vocalbin.cartesia.errors import translate_errors
from vocalbin.cartesia.tts.models import TextToSpeechConfig, TextToSpeechOptions
from vocalbin.errors import TextToSpeechError
from vocalbin.handles import OptionsHandle
from vocalbin.streams import Flush, SpeechSession, SpeechStream
from vocalbin.tasks import stop_task
from vocalbin.text import validate_text

if TYPE_CHECKING:
    from cartesia import AsyncCartesia
    from cartesia.resources.tts import AsyncWebSocketContext

    from vocalbin.cartesia.client import Client


class TextToSpeech(
    OptionsHandle["Client", TextToSpeechConfig],
    ports.IncrementalTextToSpeech,
    ports.Connectable,
):
    def __init__(self, client: Client, **options: Unpack[TextToSpeechOptions]) -> None:
        super().__init__(client, TextToSpeechConfig, options)

    def with_options(self, **overrides: Unpack[TextToSpeechOptions]) -> Self:
        return self._derive(overrides)

    async def connect(self) -> None:
        await self._client.connect()

    async def generate(
        self, text: str, **overrides: Unpack[TextToSpeechOptions]
    ) -> Audio:
        config = self._resolve(overrides)
        validate_text(text)
        with translate_errors(TextToSpeechError):
            result = await self._sdk.tts.generate(
                transcript=text, **config.request_params()
            )
            data = await result.read()
        return Audio(data, config.audio_format)

    def stream(
        self,
        text: str | AsyncIterable[str],
        **overrides: Unpack[TextToSpeechOptions],
    ) -> SpeechStream:
        config = _streaming_config(self._resolve(overrides))
        if isinstance(text, str):
            text = _single_chunk(validate_text(text))
        return SpeechStream(self._synthesize(config, text), config.audio_format)

    def session(self, **overrides: Unpack[TextToSpeechOptions]) -> SpeechSession:
        config = _streaming_config(self._resolve(overrides))
        return SpeechSession(
            lambda text: self._synthesize(config, text), config.audio_format
        )

    @property
    def _sdk(self) -> AsyncCartesia:
        return self._client.sdk

    async def _synthesize(
        self, config: TextToSpeechConfig, text: AsyncIterable[str | Flush]
    ) -> AsyncGenerator[bytes]:
        connection = await self._client._open_tts_socket()
        context = connection.context(
            timeout=config.timeout_seconds,
            max_buffer_delay_ms=config.max_buffer_delay_ms,
            **config.request_params(),
        )
        socket = connection._connection
        disconnected = asyncio.create_task(socket.wait_closed())
        sender = asyncio.create_task(_send_text(context, text))
        responses = context.receive().__aiter__()
        receiver = asyncio.ensure_future(anext(responses))
        sender_pending = True
        generation_ended = False

        try:
            while True:
                pending: set[asyncio.Future[Any]] = {receiver, disconnected}
                if sender_pending:
                    pending.add(sender)
                done, _ = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )

                if sender in done:
                    sender_pending = False
                    sender.result()

                if receiver not in done:
                    if disconnected in done:
                        raise TextToSpeechError(
                            "Cartesia TTS websocket disconnected.",
                            provider="cartesia",
                        )
                    continue
                try:
                    event = receiver.result()
                except StopAsyncIteration:
                    raise TextToSpeechError(
                        "Cartesia TTS stream ended without a terminal response.",
                        provider="cartesia",
                    ) from None

                if event.type == "chunk":
                    if audio := event.audio:
                        yield audio
                elif event.type in ("done", "error"):
                    generation_ended = True
                    await _let_sdk_unregister_context(responses)
                    if event.type == "done":
                        break
                    raise TextToSpeechError(
                        event.message or event.title or "Cartesia TTS failed",
                        provider="cartesia",
                        error_code=event.error_code,
                        status_code=event.status_code,
                    )

                receiver = asyncio.ensure_future(anext(responses))
        finally:
            await stop_task(receiver)
            await stop_task(sender)
            await stop_task(disconnected)
            if socket.state.name != "OPEN":
                await self._client._discard_tts_socket(connection)
            elif not generation_ended:
                await context.cancel()


async def _send_text(
    context: AsyncWebSocketContext, text: AsyncIterable[str | Flush]
) -> None:
    sent_text = False
    async for chunk in text:
        if isinstance(chunk, Flush):
            with translate_errors(TextToSpeechError):
                await context.push("", flush=True)
        elif chunk:
            with translate_errors(TextToSpeechError):
                await context.push(chunk)
            sent_text = True
    if not sent_text:
        raise ValueError("The text stream must contain at least one non-empty chunk.")
    with translate_errors(TextToSpeechError):
        await context.no_more_inputs()


async def _let_sdk_unregister_context(responses: AsyncIterator[Any]) -> None:
    await anext(responses, None)


async def _single_chunk(text: str) -> AsyncIterator[str]:
    yield text


def _streaming_config(config: TextToSpeechConfig) -> TextToSpeechConfig:
    if config.output_format.container != "raw":
        raise ValueError("Cartesia WebSocket streaming requires raw output.")
    return config
