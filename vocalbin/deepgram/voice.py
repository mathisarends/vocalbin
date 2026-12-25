from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable
from contextlib import aclosing
from typing import TYPE_CHECKING, Self, Unpack, cast

from vocalbin import ports
from vocalbin.deepgram.connection import Connection
from vocalbin.deepgram.errors import translate_errors
from vocalbin.deepgram.sockets import SocketPool
from vocalbin.deepgram.speech import VoiceConfig, VoiceName, VoiceOptions
from vocalbin.options import change_voice, derive
from vocalbin.streams import Speech
from vocalbin.text import collect_text, reject_unspeakable

if TYPE_CHECKING:
    from deepgram import AsyncDeepgramClient

_MAX_TEXT_LENGTH = 2000


class Voice(ports.Voice):
    def __init__(
        self,
        voice: VoiceName | str = "aura-2-thalia-en",
        *,
        api_key: str | None = None,
        sdk: AsyncDeepgramClient | None = None,
        **options: Unpack[VoiceOptions],
    ) -> None:
        self._config = VoiceConfig(voice=voice, **options)
        self._connection = Connection.open(api_key, sdk)

    @property
    def options(self) -> VoiceConfig:
        return self._config

    @property
    def sdk(self) -> AsyncDeepgramClient:
        return self._connection.sdk

    def with_options(
        self, voice: VoiceName | str | None = None, **options: Unpack[VoiceOptions]
    ) -> Self:
        return derive(
            self,
            {
                "_config": change_voice(self._config, voice, options),
                "_connection": self._connection.borrow(),
            },
        )

    def speak(self, text: str | AsyncIterable[str]) -> Speech:
        reject_unspeakable(text, max_length=_MAX_TEXT_LENGTH)
        return Speech(self._synthesize(text), self._config.format)

    async def warm_up(self) -> None:
        if self._config.fits_a_socket:
            await self._sockets.warm_up(self._config)

    async def aclose(self) -> None:
        await self._connection.aclose()

    @property
    def _sockets(self) -> SocketPool:
        return self._connection.sockets

    def _synthesize(self, text: str | AsyncIterable[str]) -> AsyncGenerator[bytes]:
        gains_from_a_socket = not isinstance(text, str) or self._sockets.is_warm(
            self._config
        )
        if self._config.fits_a_socket and gains_from_a_socket:
            return self._synthesize_over_socket(text)
        return self._synthesize_over_http(text)

    async def _synthesize_over_socket(
        self, text: str | AsyncIterable[str]
    ) -> AsyncGenerator[bytes]:
        async with (
            self._sockets.acquire(self._config) as lease,
            aclosing(lease.synthesize(text)) as audio,
        ):
            async for chunk in audio:
                yield chunk

    async def _synthesize_over_http(
        self, text: str | AsyncIterable[str]
    ) -> AsyncGenerator[bytes]:
        complete_text = await collect_text(text, max_length=_MAX_TEXT_LENGTH)
        speak = self.sdk.speak.v2 if self._config.is_flux else self.sdk.speak.v1
        response = speak.audio.generate(
            text=complete_text, **self._config.request_params()
        )
        async with aclosing(cast(AsyncGenerator[bytes], response)) as audio:
            with translate_errors():
                async for chunk in audio:
                    yield chunk
