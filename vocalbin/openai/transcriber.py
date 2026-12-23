from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Literal, Self, TypedDict, Unpack, cast, overload

from openai import AsyncOpenAI
from pydantic import JsonValue

from vocalbin import ports
from vocalbin.audio import Audio, Encoding, LiveAudio, Recording
from vocalbin.openai.connection import Connection
from vocalbin.openai.errors import translate_errors
from vocalbin.openai.live import (
    Delay,
    LiveConfig,
    LiveModel,
    LiveSession,
    NoiseReduction,
    TurnDetection,
)
from vocalbin.openai.recording import (
    RecordingConfig,
    RecordingModel,
    ResponseFormat,
    TimestampGranularity,
    TranscriptionResult,
    transcribe_file,
)
from vocalbin.options import ListeningOptions, derive
from vocalbin.streams import RecordingTranscription, Transcription
from vocalbin.transcript import Transcript

_FILE_NAMES: dict[str, str] = {
    Encoding.MP3: "recording.mp3",
    Encoding.OPUS: "recording.ogg",
    Encoding.AAC: "recording.aac",
    Encoding.FLAC: "recording.flac",
}

_OPTIONS = ListeningOptions("OpenAI", RecordingConfig, LiveConfig)


class TranscriberOptions(TypedDict, total=False):
    model: RecordingModel | LiveModel | str
    language: str | Sequence[str] | None
    prompt: str | None
    response_format: ResponseFormat
    temperature: float | None
    timestamp_granularities: Sequence[TimestampGranularity] | None
    include: Sequence[Literal["logprobs"]] | None
    chunking_strategy: Literal["auto"] | dict[str, JsonValue] | None
    extra_body: dict[str, JsonValue] | None
    keyterms: Sequence[str] | None
    turn_detection: TurnDetection | None
    delay: Delay | None
    noise_reduction: NoiseReduction | None
    include_logprobs: bool


class LiveTranscription(Transcription):
    def __init__(self, session: LiveSession) -> None:
        super().__init__(session.stream())
        self._session = session

    async def end_turn(self) -> None:
        await self._session.end_turn()


class Transcriber(ports.Transcriber[Recording | LiveAudio]):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        sdk: AsyncOpenAI | None = None,
        **options: Unpack[TranscriberOptions],
    ) -> None:
        self._options = _OPTIONS.validated(options)
        self._connection = Connection.open(api_key, sdk)

    @property
    def options(self) -> TranscriberOptions:
        return cast(TranscriberOptions, deepcopy(self._options))

    @property
    def sdk(self) -> AsyncOpenAI:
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
    def listen(self, audio: LiveAudio) -> LiveTranscription: ...
    @overload
    def listen(self, audio: Recording) -> Transcription: ...
    def listen(self, audio: Recording | LiveAudio) -> Transcription:
        if isinstance(audio, LiveAudio):
            config = _OPTIONS.for_live_audio(self._options)
            return LiveTranscription(LiveSession(self.sdk, config, audio))
        recording_config = _OPTIONS.for_recording(self._options)
        if isinstance(audio, Audio):
            if not audio.data:
                raise ValueError("audio must not be empty")
            upload = _to_upload(audio)
            return RecordingTranscription(
                lambda: self._transcribe_upload(upload, recording_config)
            )
        return RecordingTranscription(
            lambda: self._transcribe_path(audio, recording_config)
        )

    async def aclose(self) -> None:
        await self._connection.aclose()

    async def _transcribe_upload(
        self, upload: tuple[str, bytes], config: RecordingConfig
    ) -> Transcript:
        with translate_errors():
            response = await self.sdk.audio.transcriptions.create(
                file=upload, **config.request_params()
            )
        return _to_transcript(cast(TranscriptionResult, response))

    async def _transcribe_path(self, path: Path, config: RecordingConfig) -> Transcript:
        with translate_errors():
            response = await transcribe_file(self.sdk, path, config)
        return _to_transcript(response)


def _to_upload(audio: Audio) -> tuple[str, bytes]:
    name = _FILE_NAMES.get(audio.format.encoding)
    if name is not None:
        return name, audio.data
    return "recording.wav", audio.to_wav().data


def _to_transcript(result: TranscriptionResult) -> Transcript:
    if isinstance(result, str):
        return Transcript(text=result, raw=result)
    return Transcript(text=result.text, raw=result.model_dump(mode="python"))
