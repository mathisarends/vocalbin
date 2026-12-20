from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from contextlib import aclosing
from typing import TYPE_CHECKING, Self, Unpack

from vocalbin import ports
from vocalbin.audio import Audio
from vocalbin.deepgram.errors import translate_errors
from vocalbin.deepgram.tts.connection import SocketPool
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
from vocalbin.text import validate_text

if TYPE_CHECKING:
    from deepgram import AsyncDeepgramClient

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
        config = _streaming_config(self._config)
        with translate_errors(TextToSpeechError):
            await self._sockets.connect(config)

    async def generate(
        self, text: str, **overrides: Unpack[TextToSpeechOptions]
    ) -> Audio:
        config = self._resolve(overrides)
        validate_text(text, max_length=_MAX_TEXT_LENGTH)
        audio = bytearray()
        speak = self._sdk.speak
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
        config = _streaming_config(self._resolve(overrides))
        if isinstance(text, str):
            text = _single_chunk(validate_text(text, max_length=_MAX_TEXT_LENGTH))
        return SpeechStream(
            self._synthesize(config, text, config.flush_on), config.stream_format
        )

    def session(self, **overrides: Unpack[TextToSpeechOptions]) -> SpeechSession:
        config = _streaming_config(self._resolve(overrides))
        return SpeechSession(
            lambda text: self._synthesize(config, text, FlushMode.END),
            config.stream_format,
        )

    @property
    def _sdk(self) -> AsyncDeepgramClient:
        return self._client.sdk

    @property
    def _sockets(self) -> SocketPool:
        return self._client._tts_sockets

    async def _synthesize(
        self,
        config: TextToSpeechConfig,
        text: AsyncIterable[str | Flush],
        flush_on: FlushMode,
    ) -> AsyncGenerator[bytes]:
        with translate_errors(TextToSpeechError):
            async with self._sockets.acquire(config) as lease:
                async with aclosing(lease.synthesize(text, flush_on)) as audio:
                    async for chunk in audio:
                        yield chunk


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
