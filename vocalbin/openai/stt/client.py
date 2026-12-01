from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Self, Unpack, cast

from openai.types.audio import TranscriptionCreateResponse

from vocalbin import ports
from vocalbin._handles import OptionsHandle
from vocalbin.errors import SpeechToTextError
from vocalbin.openai._errors import translate_errors
from vocalbin.openai.stt._upload import transcribe_file
from vocalbin.openai.stt.models import SpeechToTextConfig, SpeechToTextOptions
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
        filename: str = "utterance.wav",
        **overrides: Unpack[SpeechToTextOptions],
    ) -> Transcript:
        config = self._resolve(overrides)
        params = config.model_dump(exclude_none=True, mode="json")
        sdk = self._client.sdk

        with translate_errors(SpeechToTextError):
            if isinstance(audio, bytes):
                if not audio:
                    raise ValueError("audio must not be empty")
                if not filename.strip():
                    raise ValueError("filename must not be blank")
                result = cast(
                    TranscriptionResult,
                    await sdk.audio.transcriptions.create(
                        file=(filename, audio), **params
                    ),
                )
            else:
                result = await transcribe_file(
                    sdk, Path(audio), params, response_format=config.response_format
                )

        if isinstance(result, str):
            return Transcript(text=result, raw=result)
        return Transcript(text=result.text, raw=result.model_dump(mode="python"))
