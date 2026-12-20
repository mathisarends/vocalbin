from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Self, Unpack

import httpx2

from vocalbin import ports
from vocalbin.elevenlabs.errors import translate_errors
from vocalbin.elevenlabs.stt.models import SpeechToTextConfig, SpeechToTextOptions
from vocalbin.errors import SpeechToTextError
from vocalbin.handles import OptionsHandle
from vocalbin.transcript import Transcript

if TYPE_CHECKING:
    from vocalbin.elevenlabs.client import Client


class SpeechToText(OptionsHandle["Client", SpeechToTextConfig], ports.SpeechToText):
    def __init__(self, client: Client, **options: Unpack[SpeechToTextOptions]) -> None:
        super().__init__(client, SpeechToTextConfig, options)

    def with_options(self, **overrides: Unpack[SpeechToTextOptions]) -> Self:
        return self._derive(overrides)

    async def transcribe(
        self,
        audio: bytes | str | Path,
        *,
        filename: str | None = None,
        **overrides: Unpack[SpeechToTextOptions],
    ) -> Transcript:
        config = self._resolve(overrides)
        if not isinstance(audio, bytes):
            path = Path(audio)
            filename = filename or path.name
            audio = await asyncio.to_thread(path.read_bytes)
        if not audio:
            raise ValueError("audio must not be empty")
        fields: dict[str, str] = {"model_id": config.model}
        if config.language_code is not None:
            fields["language_code"] = config.language_code
        with translate_errors(SpeechToTextError):
            response = await self._http.post(
                "https://api.elevenlabs.io/v1/speech-to-text",
                data=fields,
                files={"file": (filename or "audio", audio)},
            )
            response.raise_for_status()
        raw = response.json()
        return Transcript(text=raw["text"], raw=raw)

    @property
    def _http(self) -> httpx2.AsyncClient:
        return self._client.http
