from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class OutputFormat(StrEnum):
    MP3_44100_128 = "mp3_44100_128"
    PCM_16000 = "pcm_16000"
    ULAW_8000 = "ulaw_8000"


class TextToSpeechConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    voice_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    model: str = Field(default="eleven_multilingual_v2", min_length=1)
    output_format: OutputFormat = OutputFormat.MP3_44100_128


class TextToSpeechResponse(BaseModel):
    audio: bytes
    content_type: str
    model: str
    voice_id: str
    output_format: OutputFormat
