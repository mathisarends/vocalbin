import asyncio
from pathlib import Path
from typing import Self, TypedDict, Unpack

import httpx2
from pydantic import BaseModel, ConfigDict, Field

from vocalbin import ports
from vocalbin.audio import Audio, Recording
from vocalbin.elevenlabs.connection import Connection
from vocalbin.elevenlabs.errors import translate_errors
from vocalbin.options import change, derive
from vocalbin.streams import RecordingTranscription
from vocalbin.transcript import Transcript

_URL = "https://api.elevenlabs.io/v1/speech-to-text"


class TranscriberOptions(TypedDict, total=False):
    model: str
    language: str | None


class TranscriberConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(default="scribe_v2", min_length=1)
    language: str | None = Field(default=None, pattern=r"^[a-z]{2,3}$")


class Transcriber(ports.Transcriber[Recording]):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        http: httpx2.AsyncClient | None = None,
        **options: Unpack[TranscriberOptions],
    ) -> None:
        self._config = TranscriberConfig(**options)
        self._connection = Connection.open(api_key, http)

    @property
    def options(self) -> TranscriberConfig:
        return self._config

    @property
    def http(self) -> httpx2.AsyncClient:
        return self._connection.http

    def with_options(self, **options: Unpack[TranscriberOptions]) -> Self:
        return derive(
            self,
            {
                "_config": change(self._config, options),
                "_connection": self._connection.borrow(),
            },
        )

    def listen(self, audio: Recording) -> RecordingTranscription[Transcript]:
        upload = _to_upload(audio) if isinstance(audio, Audio) else audio
        return RecordingTranscription(lambda: self._transcribe(upload))

    async def aclose(self) -> None:
        await self._connection.aclose()

    async def _transcribe(self, upload: tuple[str, bytes] | Path) -> Transcript:
        if isinstance(upload, Path):
            upload = upload.name, await asyncio.to_thread(_read, upload)
        fields = {"model_id": self._config.model}
        if self._config.language is not None:
            fields["language_code"] = self._config.language
        with translate_errors():
            response = await self.http.post(_URL, data=fields, files={"file": upload})
            response.raise_for_status()
        raw = response.json()
        return Transcript(text=raw["text"], raw=raw)


def _to_upload(audio: Audio) -> tuple[str, bytes]:
    if not audio.data:
        raise ValueError("audio must not be empty")
    if audio.format.container is None and audio.format.encoding.startswith("pcm"):
        audio = audio.to_wav()
    return "recording", audio.data


def _read(path: Path) -> bytes:
    if not path.is_file():
        raise ValueError(f"Audio file does not exist: {path}")
    if data := path.read_bytes():
        return data
    raise ValueError(f"Audio file is empty: {path}")
