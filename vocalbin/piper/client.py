from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, Unpack

from vocalbin.audio import AudioFormat, Encoding
from vocalbin.piper.config import Config
from vocalbin.piper.tts.client import TextToSpeech
from vocalbin.piper.tts.models import TextToSpeechOptions
from vocalbin.ports import AsyncClosable, Connectable

if TYPE_CHECKING:
    from piper import PiperVoice


class Client(AsyncClosable, Connectable):
    """A local Piper voice.

    Creating a client never loads the model: ``connect()`` or the first
    synthesis loads it once, off the event loop.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        config_path: str | Path | None = None,
        *,
        voice: PiperVoice | None = None,
    ) -> None:
        if model_path is not None and voice is not None:
            raise ValueError("Pass either 'model_path' or 'voice', not both.")
        self._voice = voice
        self._model_path: Path | None = None
        self._config_path = Path(config_path) if config_path is not None else None
        self._sample_rate: int | None = None
        self._load_lock = asyncio.Lock()
        if voice is not None:
            self._sample_rate = voice.config.sample_rate
        elif model_path is not None:
            self._model_path = Path(model_path)
        else:
            config = Config()
            self._model_path = config.model_path
            if self._config_path is None:
                self._config_path = config.config_path

    @property
    def audio_format(self) -> AudioFormat:
        """The raw 16-bit PCM this voice produces."""
        if self._sample_rate is None:
            # A stream announces its format before the model is loaded, so the
            # rate comes from the small JSON description next to the model.
            self._sample_rate = _read_sample_rate(self._voice_description_path())
        return AudioFormat(Encoding.PCM_S16LE, self._sample_rate)

    def tts(self, **options: Unpack[TextToSpeechOptions]) -> TextToSpeech:
        return TextToSpeech(self, **options)

    async def connect(self) -> None:
        """Load the voice model so the first synthesis does not wait for it."""
        await self._load_voice()

    async def _load_voice(self) -> PiperVoice:
        if self._voice is None:
            async with self._load_lock:
                if self._voice is None:
                    assert self._model_path is not None
                    voice = await asyncio.to_thread(
                        _create_voice, self._model_path, self._config_path
                    )
                    self._sample_rate = voice.config.sample_rate
                    self._voice = voice
        return self._voice

    def _voice_description_path(self) -> Path:
        if self._config_path is not None:
            return self._config_path
        return Path(f"{self._model_path}.json")

    async def aclose(self) -> None:
        return None


def _read_sample_rate(path: Path) -> int:
    with path.open(encoding="utf-8") as description:
        return int(json.load(description)["audio"]["sample_rate"])


def _create_voice(model_path: Path, config_path: Path | None) -> PiperVoice:
    try:
        from piper import PiperVoice
    except ImportError as exc:
        raise ImportError("Piper support requires `vocalbin[piper]`.") from exc
    return PiperVoice.load(
        str(model_path),
        config_path=str(config_path) if config_path is not None else None,
    )
