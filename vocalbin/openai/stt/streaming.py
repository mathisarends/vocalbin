from collections.abc import AsyncGenerator, AsyncIterable
from typing import Unpack

from vocalbin import events, ports
from vocalbin.errors import SpeechToTextError
from vocalbin.handles import OptionsHandle
from vocalbin.openai import realtime
from vocalbin.openai.realtime.models import PCM_SAMPLE_RATE
from vocalbin.streams import Stream


class StreamingSpeechToText(
    OptionsHandle[realtime.ports.Provider, realtime.TranscriptionConfig],
    ports.StreamingSpeechToText,
):
    def __init__(
        self,
        *,
        sample_rate: int = PCM_SAMPLE_RATE,
        provider: realtime.ports.Provider | None = None,
        **options: Unpack[realtime.TranscriptionOptions],
    ) -> None:
        self._sample_rate = sample_rate
        super().__init__(
            provider if provider is not None else realtime.Provider(),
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
        transcriber = realtime.Transcriber(
            audio_input=realtime.AudioStreamInput(audio, sample_rate=self._sample_rate),
            provider=self._client,
            single_turn=True,
            **config.model_dump(),
        )
        return Stream(_listen(transcriber))


async def _listen(transcriber: realtime.Transcriber) -> AsyncGenerator[events.Event]:
    transcript: str | None = None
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
