from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from typing import TYPE_CHECKING, Any, Self, Unpack

from vocalbin import ports
from vocalbin._handles import OptionsHandle
from vocalbin._tasks import stop_task
from vocalbin.audio import Audio
from vocalbin.deepgram._errors import translate_errors
from vocalbin.deepgram.tts._connection import _Lease
from vocalbin.deepgram.tts.models import (
    AudioContainer,
    AudioEncoding,
    FlushMode,
    TextToSpeechConfig,
    TextToSpeechOptions,
)
from vocalbin.errors import TextToSpeechError
from vocalbin.streams import Flush, SpeechSession, SpeechStream

if TYPE_CHECKING:
    from vocalbin.deepgram.client import Client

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
            await self._client._tts_sockets.connect(config.socket_params())

    async def generate(
        self, text: str, **overrides: Unpack[TextToSpeechOptions]
    ) -> Audio:
        config = self._resolve(overrides)
        _require_valid_text(text)
        audio = bytearray()
        with translate_errors(TextToSpeechError):
            async for chunk in self._client.sdk.speak.v1.audio.generate(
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
            text = _single_chunk(_require_valid_text(text))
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
            async with self._client._tts_sockets.acquire(
                config.socket_params()
            ) as lease:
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
                        elif message.type == "Warning":
                            raise TextToSpeechError(
                                message.warn_msg,
                                provider="deepgram",
                                error_code=message.warn_code,
                            )
                        elif message.type == "Flushed" and lease.pending_flushes:
                            lease.pending_flushes -= 1

                        receiver = asyncio.ensure_future(anext(responses))
                finally:
                    await stop_task(receiver)
                    await stop_task(sender)


async def _send_text(
    lease: _Lease, text: AsyncIterable[str | Flush], flush_on: FlushMode
) -> None:
    sent_text = False
    unflushed_text = False
    async for chunk in text:
        if isinstance(chunk, Flush):
            # Flushes are rate limited, so one without new text is not sent.
            if unflushed_text:
                await lease.flush(_flush_message())
                unflushed_text = False
            continue
        if not chunk:
            continue
        await lease.connection.send_text(_text_message(chunk))
        unflushed_text = True
        if flush_on == "chunk" or (flush_on == "first_chunk" and not sent_text):
            await lease.flush(_flush_message())
            unflushed_text = False
        sent_text = True
    if not sent_text:
        raise ValueError("The text stream must contain at least one non-empty chunk.")
    if unflushed_text:
        await lease.flush(_flush_message())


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
    from deepgram.extensions.types.sockets import SpeakV1TextMessage

    return SpeakV1TextMessage(type="Speak", text=text)


def _flush_message() -> Any:
    from deepgram.extensions.types.sockets import SpeakV1ControlMessage

    return SpeakV1ControlMessage(type="Flush")


def _require_valid_text(text: str) -> str:
    if not text.strip():
        raise ValueError("text must not be blank")
    if len(text) > _MAX_TEXT_LENGTH:
        raise ValueError(f"text must not exceed {_MAX_TEXT_LENGTH} characters")
    return text
