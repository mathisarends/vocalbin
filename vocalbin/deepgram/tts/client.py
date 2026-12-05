from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from typing import TYPE_CHECKING, Any, Self, Unpack, cast

from pydantic import BaseModel

from vocalbin import ports
from vocalbin.audio import Audio
from vocalbin.deepgram.errors import translate_errors
from vocalbin.deepgram.tts.connection import _Lease
from vocalbin.deepgram.tts.models import (
    AudioContainer,
    AudioEncoding,
    FlushMode,
    TextToSpeechConfig,
    TextToSpeechOptions,
)
from vocalbin.errors import TextToSpeechError
from vocalbin.handles import OptionsHandle
from vocalbin.streams import Flush, SpeechSession, SpeechStream
from vocalbin.tasks import stop_task
from vocalbin.text import validate_text

if TYPE_CHECKING:
    from deepgram.speak.v1.socket_client import AsyncV1SocketClient
    from deepgram.speak.v2.socket_client import AsyncV2SocketClient

    from vocalbin.deepgram.client import Client

_logger = logging.getLogger(__name__)
_MAX_TEXT_LENGTH = 2000
_STREAMING_ENCODINGS = {
    AudioEncoding.LINEAR16,
    AudioEncoding.MULAW,
    AudioEncoding.ALAW,
}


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
        """Keep a WebSocket open for this handle's voice and audio format.

        Streams with exactly these options then reuse it one after another;
        without it every stream opens and closes its own socket.
        """
        config = _streaming_config(self._config)
        with translate_errors(TextToSpeechError):
            await self._client._tts_sockets.connect(config)

    async def generate(
        self, text: str, **overrides: Unpack[TextToSpeechOptions]
    ) -> Audio:
        config = self._resolve(overrides)
        validate_text(text, max_length=_MAX_TEXT_LENGTH)
        audio = bytearray()
        speak = self._client.sdk.speak
        endpoint = speak.v2 if config.is_flux else speak.v1
        with translate_errors(TextToSpeechError):
            async for chunk in endpoint.audio.generate(
                text=text, **config.request_params()
            ):
                audio.extend(chunk)
        return Audio(bytes(audio), config.audio_format)

    def stream(
        self,
        text: str | AsyncIterable[str],
        **overrides: Unpack[TextToSpeechOptions],
    ) -> SpeechStream:
        """Stream audio for a text, or for text chunks as they become available.

        ``flush_on`` decides when Deepgram starts synthesizing text chunks.
        """
        config = _streaming_config(self._resolve(overrides))
        if isinstance(text, str):
            text = _single_chunk(validate_text(text, max_length=_MAX_TEXT_LENGTH))
        return SpeechStream(
            self._synthesize(config, text, config.flush_on), config.stream_format
        )

    def session(self, **overrides: Unpack[TextToSpeechOptions]) -> SpeechSession:
        """Synthesize exactly where ``flush()`` and ``finish()`` ask for it.

        ``flush_on`` does not apply here.
        """
        config = _streaming_config(self._resolve(overrides))
        return SpeechSession(
            lambda text: self._synthesize(config, text, "end"), config.stream_format
        )

    async def _synthesize(
        self,
        config: TextToSpeechConfig,
        text: AsyncIterable[str | Flush],
        flush_on: FlushMode,
    ) -> AsyncGenerator[bytes]:
        with translate_errors(TextToSpeechError):
            async with self._client._tts_sockets.acquire(config) as lease:
                sender = asyncio.create_task(_send_text(lease, text, flush_on))
                responses = lease.connection.__aiter__()
                receiver = asyncio.ensure_future(anext(responses))
                sender_pending = True

                try:
                    while True:
                        if not sender_pending and lease.pending_flushes == 0:
                            lease.complete = True
                            break
                        pending: set[asyncio.Future[Any]] = {receiver}
                        if sender_pending:
                            pending.add(sender)
                        done, _ = await asyncio.wait(
                            pending, return_when=asyncio.FIRST_COMPLETED
                        )

                        if sender in done:
                            sender_pending = False
                            sender.result()

                        if receiver not in done:
                            continue
                        try:
                            message = receiver.result()
                        except StopAsyncIteration:
                            raise TextToSpeechError(
                                "Deepgram closed the socket before synthesis "
                                "was confirmed.",
                                provider="deepgram",
                            ) from None

                        if isinstance(message, bytes):
                            yield message
                        else:
                            _acknowledge(lease, message)

                        receiver = asyncio.ensure_future(anext(responses))
                finally:
                    await stop_task(receiver)
                    await stop_task(sender)
                    if lease.is_flux and lease.sent_text and not lease.complete:
                        await lease.interrupt()


def _acknowledge(lease: _Lease, message: BaseModel | dict[str, Any]) -> None:
    # The SDK hands out message types it does not know as plain dictionaries.
    payload = message if isinstance(message, dict) else message.model_dump()
    # Flux acknowledges Flush before all of the turn's audio has arrived.
    completed = "SpeechMetadata" if lease.is_flux else "Flushed"
    match payload.get("type"):
        case "Warning" if lease.is_flux:
            _logger.warning(
                "Deepgram Flux TTS %s: %s", payload["code"], payload["description"]
            )
        case "Error" | "Warning":
            raise TextToSpeechError(
                payload["description"],
                provider="deepgram",
                error_code=payload["code"],
            )
        case message_type if message_type == completed and lease.pending_flushes:
            lease.pending_flushes -= 1


async def _send_text(
    lease: _Lease, text: AsyncIterable[str | Flush], flush_on: FlushMode
) -> None:
    unflushed_text = False
    async for chunk in text:
        if isinstance(chunk, Flush):
            if unflushed_text:
                await lease.flush()
                unflushed_text = False
            continue
        if not chunk:
            continue
        first_chunk = not lease.sent_text
        lease.sent_text = True
        await _send_chunk(lease, chunk)
        unflushed_text = True
        if flush_on == "chunk" or (flush_on == "first_chunk" and first_chunk):
            await lease.flush()
            unflushed_text = False
    if not lease.sent_text:
        raise ValueError("The text stream must contain at least one non-empty chunk.")
    if unflushed_text:
        await lease.flush()


async def _send_chunk(lease: _Lease, text: str) -> None:
    if lease.is_flux:
        from deepgram.speak.v2 import SpeakV2Speak

        connection = cast("AsyncV2SocketClient", lease.connection)
        await connection.send_speak(SpeakV2Speak(text=text))
    else:
        connection_v1 = cast("AsyncV1SocketClient", lease.connection)
        await connection_v1.send_text(_text_message(text))


async def _single_chunk(text: str) -> AsyncIterator[str]:
    yield text


def _streaming_config(config: TextToSpeechConfig) -> TextToSpeechConfig:
    if config.encoding not in _STREAMING_ENCODINGS:
        raise ValueError(
            "Deepgram WebSocket streaming requires linear16, mulaw, or alaw."
        )
    if config.container not in (None, AudioContainer.NONE):
        raise ValueError("Deepgram WebSocket streaming requires no container.")
    return config


def _text_message(text: str) -> Any:
    from deepgram.speak.v1.types import SpeakV1Text

    return SpeakV1Text(text=text)
