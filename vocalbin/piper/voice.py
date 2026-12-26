from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, Self, TypedDict, Unpack

from pydantic import BaseModel, ConfigDict, Field

from vocalbin import ports
from vocalbin.options import change, derive
from vocalbin.piper.background import iterate_in_thread
from vocalbin.piper.model import Model
from vocalbin.streams import Speech
from vocalbin.text import collect_text, reject_unspeakable

if TYPE_CHECKING:
    from piper import PiperVoice
    from piper.config import SynthesisConfig


class VoiceOptions(TypedDict, total=False):
    speaker_id: int | None
    length_scale: float | None
    noise_scale: float | None
    noise_w_scale: float | None
    max_buffer_chunks: int


class VoiceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    speaker_id: int | None = Field(default=None, ge=0)
    length_scale: float | None = Field(default=None, gt=0)
    noise_scale: float | None = Field(default=None, ge=0)
    noise_w_scale: float | None = Field(default=None, ge=0)
    max_buffer_chunks: int = Field(default=2, ge=1)


class Voice(ports.Voice):
    def __init__(
        self,
        model: str | Path | PiperVoice | None = None,
        *,
        config_path: str | Path | None = None,
        **options: Unpack[VoiceOptions],
    ) -> None:
        self._config = VoiceConfig(**options)
        self._model = Model(model, config_path)

    @property
    def options(self) -> VoiceConfig:
        return self._config

    def with_options(self, **options: Unpack[VoiceOptions]) -> Self:
        return derive(self, {"_config": change(self._config, options)})

    def speak(self, text: str | AsyncIterable[str]) -> Speech:
        reject_unspeakable(text)
        return Speech(self._synthesize(text), self._model.audio_format)

    async def warm_up(self) -> None:
        await self._model.load()

    async def aclose(self) -> None:
        return None

    async def _synthesize(
        self, text: str | AsyncIterable[str]
    ) -> AsyncGenerator[bytes]:
        complete_text = await collect_text(text)
        voice = await self._model.load()
        settings = _to_sdk(self._config)
        chunks = (
            chunk.audio_int16_bytes
            for chunk in voice.synthesize(complete_text, syn_config=settings)
        )
        async with aclosing(
            iterate_in_thread(chunks, max_buffer=self._config.max_buffer_chunks)
        ) as audio:
            async for chunk in audio:
                yield chunk


def _to_sdk(config: VoiceConfig) -> SynthesisConfig:
    try:
        from piper.config import SynthesisConfig
    except ImportError as exc:
        raise ImportError("Piper support requires `vocalbin[piper]`.") from exc
    return SynthesisConfig(
        speaker_id=config.speaker_id,
        length_scale=config.length_scale,
        noise_scale=config.noise_scale,
        noise_w_scale=config.noise_w_scale,
    )
