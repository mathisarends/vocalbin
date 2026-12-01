from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Self, Unpack, cast

from openai.types.audio import TranscriptionCreateResponse

from vocalbin import ports
from vocalbin.errors import SpeechToTextError
from vocalbin.handles import OptionsHandle
from vocalbin.openai.errors import translate_errors
from vocalbin.openai.stt.models import SpeechToTextConfig, SpeechToTextOptions
from vocalbin.openai.stt.upload import transcribe_file
from vocalbin.transcript import Transcript

if TYPE_CHECKING:
    from vocalbin.openai.client import Client

type TranscriptionResult = TranscriptionCreateResponse | str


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
        params = config.model_dump(exclude_none=True, mode="json")
        sdk = self._client.sdk
        if filename is not None and not filename.strip():
            raise ValueError("filename must not be blank")

        with translate_errors(SpeechToTextError):
            if isinstance(audio, bytes):
                if not audio:
                    raise ValueError("audio must not be empty")
                upload_name = filename if filename is not None else "utterance.wav"
                result = cast(
                    TranscriptionResult,
                    await sdk.audio.transcriptions.create(
                        file=(upload_name, audio), **params
                    ),
                )
            else:
                result = await transcribe_file(
                    sdk,
                    Path(audio),
                    params,
                    response_format=config.response_format,
                    filename=filename,
                )

        if isinstance(result, str):
            return Transcript(text=result, raw=result)
        return Transcript(text=result.text, raw=result.model_dump(mode="python"))
