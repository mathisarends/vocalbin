from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Self, TypedDict, Unpack, cast, overload

from vocalbin import ports
from vocalbin.audio import LiveAudio, Recording
from vocalbin.deepgram.connection import Connection
from vocalbin.deepgram.live import (
    LiveConfig,
    LiveModel,
    TurnDetection,
    stream_turns,
)
from vocalbin.deepgram.recording import (
    RecordingConfig,
    RecordingModel,
    Transcript,
    to_upload,
    transcribe,
)
from vocalbin.options import ListeningOptions, derive
from vocalbin.streams import RecordingTranscription, Transcription

if TYPE_CHECKING:
    from deepgram import AsyncDeepgramClient

_OPTIONS = ListeningOptions("Deepgram", RecordingConfig, LiveConfig)


class TranscriberOptions(TypedDict, total=False):
    model: RecordingModel | LiveModel | str | None
    language: str | Sequence[str] | None
    keyterms: Sequence[str] | None
    turn_detection: TurnDetection | None
    smart_format: bool | None
    punctuate: bool | None
    paragraphs: bool | None
    utterances: bool | None
    diarize: bool | None
    filler_words: bool | None
    numerals: bool | None
    profanity_filter: bool | None
    detect_language: bool | None


class Transcriber(ports.Transcriber[Recording | LiveAudio]):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        sdk: AsyncDeepgramClient | None = None,
        **options: Unpack[TranscriberOptions],
    ) -> None:
        self._options = _OPTIONS.validated(options)
        self._connection = Connection.open(api_key, sdk)

    @property
    def options(self) -> TranscriberOptions:
        return cast(TranscriberOptions, deepcopy(self._options))

    @property
    def sdk(self) -> AsyncDeepgramClient:
        return self._connection.sdk

    def with_options(self, **options: Unpack[TranscriberOptions]) -> Self:
        return derive(
            self,
            {
                "_options": _OPTIONS.validated({**self._options, **options}),
                "_connection": self._connection.borrow(),
            },
        )

    @overload
    def listen(self, audio: LiveAudio) -> Transcription: ...
    @overload
    def listen(self, audio: Recording) -> RecordingTranscription[Transcript]: ...
    def listen(self, audio: Recording | LiveAudio) -> Transcription:
        if isinstance(audio, LiveAudio):
            live_config = _OPTIONS.for_live_audio(self._options)
            return Transcription(stream_turns(self.sdk, live_config, audio))
        recording_config = _OPTIONS.for_recording(self._options)
        upload = to_upload(audio)
        return RecordingTranscription(
            lambda: transcribe(self.sdk, upload, recording_config)
        )

    async def aclose(self) -> None:
        await self._connection.aclose()
