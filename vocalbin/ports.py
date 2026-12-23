from abc import ABC, abstractmethod
from collections.abc import AsyncIterable
from pathlib import Path
from types import TracebackType
from typing import Generic, Self, TypeVar

from vocalbin.audio import Audio
from vocalbin.events import Event
from vocalbin.streams import (
    Speech,
    SpeechSession,
    SpeechStream,
    Stream,
    Transcription,
)
from vocalbin.transcript import Transcript

SourceT_contra = TypeVar("SourceT_contra", contravariant=True)


class AsyncClosable(ABC):
    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    @abstractmethod
    async def aclose(self) -> None:
        """Close what this object opened; objects passed in stay open."""


class Voice(AsyncClosable):
    @abstractmethod
    def speak(self, text: str | AsyncIterable[str]) -> Speech:
        """Speak a text, or text chunks as they arrive.

        Await the speech for the complete audio, or iterate it for chunks.
        """

    @abstractmethod
    async def warm_up(self) -> None:
        """Optionally prepare the first speech ahead of time."""


# smelt: ignore-next[typing/prefer-inline-type-parameters] -- mypy infers invariance.
class Transcriber(
    AsyncClosable,
    Generic[SourceT_contra],  # noqa: UP046 -- mypy infers invariance from Self
):
    @abstractmethod
    def listen(self, audio: SourceT_contra) -> Transcription:
        """Transcribe a recording, or live audio turn by turn.

        Await the transcription for one transcript, or iterate it for events.
        """


class Connectable(ABC):
    @abstractmethod
    async def connect(self) -> None:
        """Prepare the provider ahead of the first request.

        Generates no speech. Calling it again while connected changes nothing.
        """


class TextToSpeech(ABC):
    @abstractmethod
    async def generate(self, text: str) -> Audio:
        """Return the complete audio for a text.

        Raises ValueError for a blank text and TextToSpeechError when the
        provider fails.
        """

    @abstractmethod
    def stream(self, text: str) -> SpeechStream:
        """Return the audio as a stream that knows its format up front.

        The request starts when the stream is first read. Leaving the stream
        or cancelling it ends the request.
        """


class IncrementalTextToSpeech(TextToSpeech):
    @abstractmethod
    def stream(self, text: str | AsyncIterable[str]) -> SpeechStream:
        """Return the audio for a text, or for text chunks as they arrive.

        Text chunks are sent while audio is already being received. Reading
        raises ValueError when no chunk contains text.
        """

    @abstractmethod
    def session(self) -> SpeechSession:
        """Return a duplex request whose caller decides when text is synthesized.

        Entering the session starts the request.
        """


class SpeechToText(ABC):
    @abstractmethod
    async def transcribe(self, audio: bytes | str | Path) -> Transcript:
        """Transcribe a complete recording given as bytes or as a file path.

        Raises ValueError for empty audio and SpeechToTextError when the
        provider fails.
        """


class StreamingSpeechToText(ABC):
    @abstractmethod
    def listen(self, audio: AsyncIterable[bytes]) -> Stream[Event]:
        """Return the turn events of live audio sent at realtime speed.

        Leaving the stream ends the session and stops reading the audio.
        """
