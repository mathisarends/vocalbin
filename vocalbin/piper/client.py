from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Unpack

from vocalbin.audio import AudioFormat, Encoding
from vocalbin.piper.config import Config
from vocalbin.piper.tts import TextToSpeech, TextToSpeechOptions
from vocalbin.ports import AsyncClosable, Connectable

if TYPE_CHECKING:
    from piper import PiperVoice


class Client(AsyncClosable, Connectable):
    def __init__(
        self,
        model_path: str | Path | None = None,
        config_path: str | Path | None = None,
        *,
        voice: PiperVoice | None = None,
    ) -> None:
        self._voice = _resolve_voice(model_path, config_path, voice)
        self._sample_rate = voice.config.sample_rate if voice is not None else None
        self._load_lock = asyncio.Lock()

    @property
    def audio_format(self) -> AudioFormat:
        if self._sample_rate is None and isinstance(self._voice, _VoiceFiles):
            self._sample_rate = self._voice.read_sample_rate()
        return AudioFormat(Encoding.PCM_S16LE, self._sample_rate)

    def tts(self, **options: Unpack[TextToSpeechOptions]) -> TextToSpeech:
        return TextToSpeech(self, **options)

    async def connect(self) -> None:
        await self._load_voice()

    async def aclose(self) -> None:
        return None

    async def _load_voice(self) -> PiperVoice:
        async with self._load_lock:
            if isinstance(self._voice, _VoiceFiles):
                voice = await asyncio.to_thread(_create_voice, self._voice)
                self._sample_rate = voice.config.sample_rate
                self._voice = voice
            return self._voice


@dataclass(frozen=True, slots=True)
class _VoiceFiles:
    model: Path
    config: Path | None

    def read_sample_rate(self) -> int:
        path = self.config if self.config is not None else Path(f"{self.model}.json")
        with path.open(encoding="utf-8") as description:
            return int(json.load(description)["audio"]["sample_rate"])


def _resolve_voice(
    model_path: str | Path | None,
    config_path: str | Path | None,
    voice: PiperVoice | None,
) -> _VoiceFiles | PiperVoice:
    if voice is not None:
        if model_path is not None:
            raise ValueError("Pass either 'model_path' or 'voice', not both.")
        return voice
    explicit_config = Path(config_path) if config_path is not None else None
    if model_path is not None:
        return _VoiceFiles(Path(model_path), explicit_config)
    environment = Config()
    if explicit_config is None:
        explicit_config = environment.config_path
    return _VoiceFiles(environment.model_path, explicit_config)


def _create_voice(files: _VoiceFiles) -> PiperVoice:
    try:
        from piper import PiperVoice
    except ImportError as exc:
        raise ImportError("Piper support requires `vocalbin[piper]`.") from exc
    return PiperVoice.load(
        str(files.model),
        config_path=str(files.config) if files.config is not None else None,
    )
