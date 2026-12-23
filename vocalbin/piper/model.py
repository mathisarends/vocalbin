from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from vocalbin.audio import AudioFormat, Encoding
from vocalbin.piper.config import Config

if TYPE_CHECKING:
    from piper import PiperVoice


@dataclass(frozen=True, slots=True)
class _ModelFiles:
    model: Path
    config: Path | None

    def read_sample_rate(self) -> int:
        path = self.config if self.config is not None else Path(f"{self.model}.json")
        with path.open(encoding="utf-8") as description:
            return int(json.load(description)["audio"]["sample_rate"])


class Model:
    def __init__(
        self, source: str | Path | PiperVoice | None, config_path: str | Path | None
    ) -> None:
        self._source = _resolve(source, config_path)
        self._load_lock = asyncio.Lock()

    @property
    def audio_format(self) -> AudioFormat:
        sample_rate = (
            self._source.read_sample_rate()
            if isinstance(self._source, _ModelFiles)
            else self._source.config.sample_rate
        )
        return AudioFormat(Encoding.PCM_S16LE, sample_rate)

    async def load(self) -> PiperVoice:
        async with self._load_lock:
            if isinstance(self._source, _ModelFiles):
                self._source = await asyncio.to_thread(_load, self._source)
            return self._source


def _resolve(
    source: str | Path | PiperVoice | None, config_path: str | Path | None
) -> _ModelFiles | PiperVoice:
    config = Path(config_path) if config_path is not None else None
    if source is None:
        environment = Config()
        return _ModelFiles(environment.model_path, config or environment.config_path)
    if isinstance(source, str | Path):
        return _ModelFiles(Path(source), config)
    if config is not None:
        raise ValueError("A loaded Piper voice takes no config_path.")
    return source


def _load(files: _ModelFiles) -> PiperVoice:
    try:
        from piper import PiperVoice
    except ImportError as exc:
        raise ImportError("Piper support requires `vocalbin[piper]`.") from exc
    return PiperVoice.load(
        str(files.model),
        config_path=str(files.config) if files.config is not None else None,
    )
