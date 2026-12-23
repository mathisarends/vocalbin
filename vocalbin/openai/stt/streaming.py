from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Iterator,
)
from contextlib import contextmanager
from typing import Any, Unpack

from vocalbin import events, ports
from vocalbin.errors import SpeechToTextError
from vocalbin.handles import OptionsHandle
from vocalbin.openai import realtime
from vocalbin.streams import Stream


class StreamingSpeechToText(
    OptionsHandle[realtime.ports.Provider, realtime.TranscriptionConfig],
    ports.StreamingSpeechToText,
):
    def __init__(
        self,
        *,
        sample_rate: int = realtime.PCM_SAMPLE_RATE,
        provider: realtime.ports.Provider | None = None,
        **options: Unpack[realtime.TranscriptionOptions],
    ) -> None:
        self._sample_rate = sample_rate
        super().__init__(
            provider if provider is not None else realtime.OpenAIProvider(),
            realtime.TranscriptionConfig,
            {
                "model": "gpt-transcribe",
                "turn_detection": realtime.SemanticVadConfig(),
                **options,
            },
        )

    def listen(
        self,
        audio: AsyncIterable[bytes],
        **overrides: Unpack[realtime.TranscriptionOptions],
    ) -> Stream[events.Event]:
        config = self._resolve(overrides)
        if config.turn_detection is None:
            raise ValueError("StreamingSpeechToText requires turn detection")
        source = _AudioSource(audio)
        transcriber = realtime.Transcriber(
            audio_input=realtime.AudioStreamInput(
                source, sample_rate=self._sample_rate
            ),
            provider=self._client,
            single_turn=True,
            model=config.model,
            language=config.language,
            languages=config.languages,
            prompt=config.prompt,
            keywords=config.keywords,
            delay=config.delay,
            noise_reduction=config.noise_reduction,
            turn_detection=config.turn_detection,
            include_logprobs=config.include_logprobs,
        )
        return Stream(_listen(transcriber, source))


class _AudioSource(AsyncIterable[bytes]):
    def __init__(self, audio: AsyncIterable[bytes]) -> None:
        self._audio = audio
        self.error: Exception | None = None

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._audio:
                yield chunk
        except Exception as exc:
            self.error = exc
            raise


async def _listen(
    transcriber: realtime.Transcriber, source: _AudioSource
) -> AsyncGenerator[events.Event]:
    transcript: str | None = None
    with _translate_session_errors(source):
        async with transcriber:
            async for event in transcriber.stream():
                match event:
                    case realtime.events.SessionConnected():
                        yield events.Connected()
                    case realtime.events.SpeechStarted():
                        transcript = ""
                        yield events.TurnStart()
                    case realtime.events.TranscriptDelta(delta=delta) if (
                        transcript is not None
                    ):
                        transcript += delta
                        yield events.TurnUpdate(transcript=transcript)
                    case realtime.events.TranscriptCompleted(transcript=final):
                        if transcript is not None:
                            yield events.TurnEnd(transcript=final.strip())
                    case realtime.events.Error(error=error):
                        raise SpeechToTextError(
                            error.message, provider="openai", error_code=error.code
                        )


@contextmanager
def _translate_session_errors(source: _AudioSource) -> Iterator[None]:
    try:
        yield
    except _session_errors() as exc:
        if exc is source.error:
            raise
        raise _to_provider_error(exc) from exc


def _session_errors() -> tuple[type[Exception], ...]:
    try:
        from websockets.exceptions import WebSocketException
    except ImportError:
        return (OSError, realtime.TranscriptionFailedError)
    return (OSError, realtime.TranscriptionFailedError, WebSocketException)


def _to_provider_error(exc: Any) -> SpeechToTextError:
    response = getattr(exc, "response", None)
    return SpeechToTextError(
        str(exc) or type(exc).__name__,
        provider="openai",
        error_code=(
            exc.code if isinstance(exc, realtime.TranscriptionFailedError) else None
        ),
        status_code=getattr(response, "status_code", None),
    )
