from enum import StrEnum
from typing import TypedDict

from pydantic import BaseModel, ConfigDict, Field

from vocalbin.audio import AudioFormat, Container, Encoding


class OutputFormat(StrEnum):
    MP3_44100_128 = "mp3_44100_128"
    PCM_16000 = "pcm_16000"
    PCM_24000 = "pcm_24000"
    ULAW_8000 = "ulaw_8000"


class TextToSpeechOptions(TypedDict, total=False):
    voice_id: str
    model: str
    output_format: OutputFormat | str


class TextToSpeechConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    voice_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    model: str = Field(default="eleven_multilingual_v2", min_length=1)
    # Formats ElevenLabs adds later are forwarded as plain strings.
    output_format: OutputFormat | str = Field(
        default=OutputFormat.MP3_44100_128, pattern=r"^[a-z0-9]+(_[0-9]+)*$"
    )

    @property
    def audio_format(self) -> AudioFormat:
        codec, *numbers = self.output_format.split("_")
        sample_rate = int(numbers[0]) if numbers else None
        if codec == "wav":
            return AudioFormat(Encoding.PCM_S16LE, sample_rate, container=Container.WAV)
        return AudioFormat(_ENCODINGS.get(codec, codec), sample_rate)


_ENCODINGS: dict[str, Encoding] = {
    "mp3": Encoding.MP3,
    "pcm": Encoding.PCM_S16LE,
    "ulaw": Encoding.MULAW,
    "alaw": Encoding.ALAW,
    "opus": Encoding.OPUS,
}
