from dataclasses import dataclass, field
from enum import StrEnum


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


@dataclass(frozen=True, slots=True)
class AudioFormat:
    encoding: Encoding | str
    # None when a provider does not document the rate of a compressed codec.
    sample_rate: int | None = None
    channels: int = 1
    # None means headerless audio that can be consumed chunk by chunk.
    container: Container | str | None = None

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
