from __future__ import annotations

import io
import wave
from collections.abc import AsyncIterable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path


class Encoding(StrEnum):
    PCM_S16LE = "pcm_s16le"
    PCM_S32LE = "pcm_s32le"
    PCM_F32LE = "pcm_f32le"
    MULAW = "mulaw"
    ALAW = "alaw"
    MP3 = "mp3"
    OPUS = "opus"
    AAC = "aac"
    FLAC = "flac"


class Container(StrEnum):
    WAV = "wav"
    OGG = "ogg"


_CONTAINER_CONTENT_TYPES: dict[str, str] = {
    Container.WAV: "audio/wav",
    Container.OGG: "audio/ogg",
}

_ENCODING_CONTENT_TYPES: dict[str, str] = {
    Encoding.PCM_S16LE: "audio/pcm",
    Encoding.PCM_S32LE: "audio/pcm",
    Encoding.PCM_F32LE: "audio/pcm",
    Encoding.MULAW: "audio/basic",
    Encoding.ALAW: "audio/alaw",
    Encoding.MP3: "audio/mpeg",
    Encoding.OPUS: "audio/opus",
    Encoding.AAC: "audio/aac",
    Encoding.FLAC: "audio/flac",
}

_UNKNOWN_CONTENT_TYPE = "application/octet-stream"

_SUFFIX_ENCODINGS: dict[str, str] = {
    ".mp3": Encoding.MP3,
    ".aac": Encoding.AAC,
    ".flac": Encoding.FLAC,
    ".opus": Encoding.OPUS,
    ".ogg": Encoding.OPUS,
}

_PCM_SAMPLE_WIDTHS: dict[str, int] = {
    Encoding.PCM_S16LE: 2,
    Encoding.PCM_S32LE: 4,
}


@dataclass(frozen=True, slots=True)
class AudioFormat:
    encoding: Encoding | str
    sample_rate: int | None = None
    channels: int = 1
    container: Container | str | None = None
    bit_rate: int | None = None

    @property
    def content_type(self) -> str:
        if self.container is not None:
            return _CONTAINER_CONTENT_TYPES.get(self.container, _UNKNOWN_CONTENT_TYPE)
        return _ENCODING_CONTENT_TYPES.get(self.encoding, _UNKNOWN_CONTENT_TYPE)


@dataclass(frozen=True, slots=True)
class Audio:
    data: bytes = field(repr=False)
    format: AudioFormat

    @property
    def content_type(self) -> str:
        return self.format.content_type

    def save(self, path: str | Path) -> None:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".wav":
            path.write_bytes(self.to_wav().data)
        elif self._matches_suffix(suffix):
            path.write_bytes(self.data)
        else:
            raise ValueError(
                f"{self.format.encoding} audio cannot be saved as '{path.name}'"
            )

    def to_wav(self) -> Audio:
        if self.format.container == Container.WAV:
            return self
        sample_width = _PCM_SAMPLE_WIDTHS.get(self.format.encoding)
        if sample_width is None or self.format.sample_rate is None:
            raise ValueError(
                "A WAV file needs integer PCM audio with a known sample rate"
            )
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as file:
            file.setnchannels(self.format.channels)
            file.setsampwidth(sample_width)
            file.setframerate(self.format.sample_rate)
            file.writeframes(self.data)
        return Audio(buffer.getvalue(), replace(self.format, container=Container.WAV))

    def _matches_suffix(self, suffix: str) -> bool:
        if suffix == ".pcm":
            return (
                self.format.container is None
                and self.format.encoding in _PCM_SAMPLE_WIDTHS
            )
        return _SUFFIX_ENCODINGS.get(suffix) == self.format.encoding


type Recording = Audio | Path


class LiveAudio:
    def __init__(
        self,
        chunks: AsyncIterable[bytes],
        *,
        sample_rate: int,
        encoding: Encoding | str = Encoding.PCM_S16LE,
    ) -> None:
        if sample_rate < 1:
            raise ValueError("sample_rate must be a positive integer")
        self.chunks = chunks
        self.format = AudioFormat(encoding, sample_rate)
