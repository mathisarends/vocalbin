from abc import ABC, abstractmethod
from collections.abc import AsyncIterable
from types import TracebackType
from typing import Generic, Self, TypeVar

from vocalbin.streams import Speech, Transcription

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
