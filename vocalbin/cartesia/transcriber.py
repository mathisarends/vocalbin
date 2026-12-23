from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, Self, TypedDict, Unpack

from vocalbin import ports
from vocalbin.audio import LiveAudio
from vocalbin.cartesia.connection import Connection
from vocalbin.cartesia.live import LiveConfig, TurnDetection, stream_turns
from vocalbin.options import change, derive
from vocalbin.streams import Transcription

if TYPE_CHECKING:
    from cartesia import AsyncCartesia


class TranscriberOptions(TypedDict, total=False):
    model: Literal["ink-2"] | str
    keyterms: Sequence[str] | None
    turn_detection: TurnDetection | None


class Transcriber(ports.Transcriber[LiveAudio]):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        sdk: AsyncCartesia | None = None,
        **options: Unpack[TranscriberOptions],
    ) -> None:
        self._config = LiveConfig.model_validate(options)
        self._connection = Connection.open(api_key, sdk)

    @property
    def options(self) -> LiveConfig:
        return self._config

    @property
    def sdk(self) -> AsyncCartesia:
        return self._connection.sdk

    def with_options(self, **options: Unpack[TranscriberOptions]) -> Self:
        return derive(
            self,
            {
                "_config": change(self._config, options),
                "_connection": self._connection.borrow(),
            },
        )

    def listen(self, audio: LiveAudio) -> Transcription:
        return Transcription(stream_turns(self.sdk, self._config, audio))

    async def aclose(self) -> None:
        await self._connection.aclose()
