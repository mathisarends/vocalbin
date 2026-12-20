from abc import ABC, abstractmethod
from collections.abc import AsyncIterable
from pathlib import Path
from types import TracebackType
from typing import Self

from vocalbin.audio import Audio
from vocalbin.events import Event
from vocalbin.streams import SpeechSession, SpeechStream, Stream
from vocalbin.transcript import Transcript


class Connectable(ABC):
    @abstractmethod
    async def connect(self) -> None:
        """Prepare the provider ahead of the first request.

        Generates no speech. Calling it again while connected changes nothing.
        """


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
        """Release the resources this object created.

        Objects the caller passed in stay open.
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
