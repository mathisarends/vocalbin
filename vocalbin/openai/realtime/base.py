from dataclasses import dataclass
from typing import Any, cast

from pydantic import TypeAdapter

from vocalbin.openai.realtime.events import (
    TranscriptCompleted,
    TranscriptionEvent,
    TranslationClosed,
    TranslationEvent,
)
from vocalbin.openai.realtime.messages import (
    RealtimeAudioAppend,
    RealtimeInputFinished,
    RealtimeMessageType,
    RealtimeTranscriptionAudioAppend,
    RealtimeTranscriptionAudioCommit,
    RealtimeTranscriptionServerEvent,
    RealtimeTranslationAudioAppend,
    RealtimeTranslationServerEvent,
    RealtimeTranslationSessionClose,
)
from vocalbin.openai.realtime.models import SessionType


@dataclass(frozen=True, slots=True)
class RealtimeSessionSpec[EventT: (TranscriptionEvent, TranslationEvent)]:
    session_type: SessionType
    audio_append: type[RealtimeAudioAppend]
    input_finished: type[RealtimeInputFinished]
    final_event: type[Any]
    final_event_requires_finished_input: bool
    exposed_event_types: frozenset[RealtimeMessageType]
    event_adapter: TypeAdapter[Any]

    def append_message(self, audio: bytes) -> RealtimeAudioAppend:
        return self.audio_append.from_audio(audio)

    def parse_event(self, payload: dict[str, Any]) -> EventT | None:
        if payload.get("type") not in self.exposed_event_types:
            return None
        return cast(EventT, self.event_adapter.validate_python(payload).to_event())

    def is_final_event(self, event: EventT, *, input_finished: bool) -> bool:
        if not isinstance(event, self.final_event):
            return False
        return input_finished or not self.final_event_requires_finished_input


TRANSCRIPTION_SPEC = RealtimeSessionSpec[TranscriptionEvent](
    session_type="transcription",
    audio_append=RealtimeTranscriptionAudioAppend,
    input_finished=RealtimeTranscriptionAudioCommit,
    final_event=TranscriptCompleted,
    final_event_requires_finished_input=True,
    exposed_event_types=frozenset(
        {
            RealtimeMessageType.TRANSCRIPT_DELTA,
            RealtimeMessageType.TRANSCRIPT_COMPLETED,
            RealtimeMessageType.SPEECH_STARTED,
            RealtimeMessageType.SPEECH_STOPPED,
            RealtimeMessageType.ERROR,
        }
    ),
    event_adapter=TypeAdapter(RealtimeTranscriptionServerEvent),
)

TRANSLATION_SPEC = RealtimeSessionSpec[TranslationEvent](
    session_type="translation",
    audio_append=RealtimeTranslationAudioAppend,
    input_finished=RealtimeTranslationSessionClose,
    final_event=TranslationClosed,
    final_event_requires_finished_input=False,
    exposed_event_types=frozenset(
        {
            RealtimeMessageType.SOURCE_TRANSCRIPT_DELTA,
            RealtimeMessageType.TRANSLATION_TRANSCRIPT_DELTA,
            RealtimeMessageType.TRANSLATION_AUDIO_DELTA,
            RealtimeMessageType.TRANSLATION_CLOSED,
            RealtimeMessageType.ERROR,
        }
    ),
    event_adapter=TypeAdapter(RealtimeTranslationServerEvent),
)
