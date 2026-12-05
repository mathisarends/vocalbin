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
    async def connect(self) -> None: ...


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
    async def aclose(self) -> None: ...


class TextToSpeech(ABC):
    def as_provider[HandleT: TextToSpeech](self, handle_type: type[HandleT]) -> HandleT:
        """Access this handle's provider API. A different provider raises TypeError."""
        if isinstance(self, handle_type):
            return self
        actual = type(self)
        raise TypeError(
            f"Expected {handle_type.__module__}.{handle_type.__qualname__}, "
            f"got {actual.__module__}.{actual.__qualname__}"
        )

    @abstractmethod
    async def generate(self, text: str) -> Audio: ...

    @abstractmethod
    def stream(self, text: str) -> SpeechStream: ...


class IncrementalTextToSpeech(TextToSpeech):
    @abstractmethod
    def stream(self, text: str | AsyncIterable[str]) -> SpeechStream: ...

    @abstractmethod
    def session(self) -> SpeechSession: ...


class SpeechToText(ABC):
    @abstractmethod
    async def transcribe(self, audio: bytes | str | Path) -> Transcript: ...


class StreamingSpeechToText(ABC):
    @abstractmethod
    def listen(self, audio: AsyncIterable[bytes]) -> Stream[Event]: ...
