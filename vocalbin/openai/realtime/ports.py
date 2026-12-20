from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from vocalbin.openai.realtime.events import TranscriptionEvent, TranslationEvent
from vocalbin.openai.realtime.models import PCM_SAMPLE_RATE, SessionType


class AudioInput(ABC):
    @property
    def sample_rate(self) -> int:
        return PCM_SAMPLE_RATE

    @property
    @abstractmethod
    def is_active(self) -> bool:
        """Tell whether the source is started and not yet stopped."""

    @abstractmethod
    async def start(self) -> None:
        """Begin capturing; the session calls it once it is configured."""

    @abstractmethod
    async def stop(self) -> None:
        """Release the source and end stream_chunks().

        Also called for a source that was never started.
        """

    @abstractmethod
    def stream_chunks(self) -> AsyncIterator[bytes]:
        """Yield mono PCM16 at sample_rate, with whole samples in every chunk.

        Ending the iteration tells the service that the audio is complete.
        """


class Provider(ABC):
    @abstractmethod
    def build_url(
        self,
        session_type: SessionType,
        model: str,
    ) -> str:
        """Return the WebSocket URL for a session type and model."""

    @abstractmethod
    def build_headers(self) -> dict[str, str]:
        """Return the headers of the WebSocket handshake, credentials included."""


class Transcription(ABC):
    @abstractmethod
    def stream(self) -> AsyncIterator[TranscriptionEvent]:
        """Start the session and yield its events until every turn is transcribed.

        A session is single-use: a second call raises RuntimeError.
        """

    @abstractmethod
    async def flush(self) -> None:
        """Commit the audio sent so far as one turn.

        Raises RuntimeError before stream() has started and after the session
        has closed.
        """

    @abstractmethod
    async def stop(self) -> None:
        """End the session and release its audio input; repeated calls are safe."""


class Translation(ABC):
    @abstractmethod
    def stream(self) -> AsyncIterator[TranslationEvent]:
        """Start the session and yield its events until the service closes it.

        A session is single-use: a second call raises RuntimeError.
        """

    @abstractmethod
    async def stop(self) -> None:
        """End the session and release its audio input; repeated calls are safe."""
