import asyncio
import json
import sys
import threading
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from vocalbin import Audio, AudioFormat, Encoding, Speech
from vocalbin.piper import Voice, VoiceConfig, VoiceOptions

PCM_22K = AudioFormat(Encoding.PCM_S16LE, 22050)


class FakePiperVoice:
    def __init__(
        self,
        *chunks: bytes,
        error: Exception | None = None,
        sample_rate: int = 22050,
    ) -> None:
        self.config = SimpleNamespace(sample_rate=sample_rate)
        self.chunks = chunks or (b"one", b"two")
        self.error = error
        self.calls: list[tuple[str, Any]] = []

    def synthesize(self, text: str, syn_config: Any = None) -> Iterator[Any]:
        self.calls.append((text, syn_config))
        for chunk in self.chunks:
            yield SimpleNamespace(audio_int16_bytes=chunk)
        if self.error is not None:
            raise self.error


class FakePiperSdk:
    def __init__(self) -> None:
        self.voice = FakePiperVoice(b"audio")
        self.loads: list[tuple[str, str | None]] = []
        self.loading_threads: list[int] = []

    def load(self, model: str, config_path: str | None = None) -> FakePiperVoice:
        self.loading_threads.append(threading.get_ident())
        self.loads.append((model, config_path))
        return self.voice


def chosen_settings(**settings: Any) -> dict[str, Any]:
    return {name: value for name, value in settings.items() if value is not None}


@pytest.fixture(autouse=True)
def piper_sdk(monkeypatch: pytest.MonkeyPatch) -> FakePiperSdk:
    sdk = FakePiperSdk()
    monkeypatch.setitem(sys.modules, "piper", SimpleNamespace(PiperVoice=sdk))
    monkeypatch.setitem(
        sys.modules, "piper.config", SimpleNamespace(SynthesisConfig=chosen_settings)
    )
    return sdk


def make_voice(loaded: FakePiperVoice, **options: Any) -> Voice:
    return Voice(cast(Any, loaded), **options)


async def phrases(*chunks: str) -> AsyncIterator[str]:
    for chunk in chunks:
        yield chunk


async def test_awaiting_returns_the_joined_audio() -> None:
    loaded = FakePiperVoice(b"one", b"two")
    options: VoiceOptions = {
        "speaker_id": 1,
        "length_scale": 1.1,
        "noise_scale": 0.5,
        "noise_w_scale": 0.6,
    }

    assert await make_voice(loaded, **options).speak("Hallo") == Audio(
        b"onetwo", PCM_22K
    )
    assert loaded.calls == [("Hallo", options)]


async def test_iterating_yields_audio_from_a_background_thread() -> None:
    loaded = FakePiperVoice(b"a", b"b", b"c")

    async with make_voice(loaded, max_buffer_chunks=4).speak("Hallo") as speech:
        assert speech.format == PCM_22K
        assert [chunk async for chunk in speech] == [b"a", b"b", b"c"]

    assert loaded.calls == [("Hallo", {})]


async def test_text_chunks_are_spoken_as_one_text() -> None:
    loaded = FakePiperVoice()
    await make_voice(loaded).speak(phrases("Hal", "lo"))
    assert loaded.calls == [("Hallo", {})]


def test_blank_text_is_rejected() -> None:
    with pytest.raises(ValueError, match="text must not be blank"):
        make_voice(FakePiperVoice()).speak(" ")


async def test_synthesis_failures_reach_the_reader() -> None:
    loaded = FakePiperVoice(b"a", error=RuntimeError("synthesis failed"))
    with pytest.raises(RuntimeError, match="synthesis failed"):
        await make_voice(loaded).speak("Hallo")


async def test_derived_voices_share_the_loaded_model(piper_sdk: FakePiperSdk) -> None:
    voice = Voice("voices/en.onnx", speaker_id=2, noise_scale=0.5)
    slow = voice.with_options(length_scale=1.1, speaker_id=None)

    await asyncio.gather(voice.warm_up(), slow.warm_up())
    await slow.speak("Hallo")

    assert len(piper_sdk.loads) == 1
    assert threading.get_ident() not in piper_sdk.loading_threads
    assert piper_sdk.voice.calls == [
        ("Hallo", {"noise_scale": 0.5, "length_scale": 1.1})
    ]
    assert voice.options.length_scale is None


async def test_the_first_speech_loads_the_model(piper_sdk: FakePiperSdk) -> None:
    piper_sdk.voice = FakePiperVoice(b"audio")
    async with Voice(Path("en.onnx"), config_path="en.json") as voice:
        assert piper_sdk.loads == []
        await voice.warm_up()
        assert await voice.speak("Hallo") == Audio(b"audio", PCM_22K)
    assert piper_sdk.loads == [("en.onnx", "en.json")]


@pytest.mark.parametrize(
    ("description_name", "config_name"),
    [
        pytest.param("en.onnx.json", None, id="beside-the-model"),
        pytest.param("custom.json", "custom.json", id="explicit-config"),
    ],
)
async def test_the_format_is_known_before_the_model_is_loaded(
    piper_sdk: FakePiperSdk,
    tmp_path: Path,
    description_name: str,
    config_name: str | None,
) -> None:
    description = json.dumps({"audio": {"sample_rate": 16000}})
    (tmp_path / description_name).write_text(description, "utf-8")
    piper_sdk.voice = FakePiperVoice(b"audio", sample_rate=16000)
    config_path = tmp_path / config_name if config_name else None

    speech = Voice(tmp_path / "en.onnx", config_path=config_path).speak("Hallo")

    assert speech.format == AudioFormat(Encoding.PCM_S16LE, 16000)
    assert piper_sdk.loads == []
    assert (await speech).data == b"audio"


@pytest.mark.parametrize(
    ("environment_config", "explicit_config", "expected"),
    [
        pytest.param(None, None, None, id="none"),
        pytest.param("environment.json", None, "environment.json", id="environment"),
        pytest.param(None, Path("explicit.json"), "explicit.json", id="explicit"),
        pytest.param("environment.json", "explicit.json", "explicit.json", id="both"),
    ],
)
async def test_the_environment_names_the_model(
    monkeypatch: pytest.MonkeyPatch,
    piper_sdk: FakePiperSdk,
    environment_config: str | None,
    explicit_config: str | Path | None,
    expected: str | None,
) -> None:
    monkeypatch.setenv("PIPER_MODEL_PATH", "environment.onnx")
    if environment_config is None:
        monkeypatch.delenv("PIPER_CONFIG_PATH", raising=False)
    else:
        monkeypatch.setenv("PIPER_CONFIG_PATH", environment_config)

    await Voice(config_path=explicit_config).warm_up()

    assert piper_sdk.loads == [("environment.onnx", expected)]


def test_a_voice_needs_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PIPER_MODEL_PATH", raising=False)
    with pytest.raises(ValidationError, match="model_path"):
        Voice()


def test_a_loaded_voice_takes_no_config_path() -> None:
    with pytest.raises(ValueError, match="takes no config_path"):
        make_voice(FakePiperVoice(), config_path="en.json")


@pytest.mark.parametrize("module", ["piper", "piper.config"])
async def test_the_missing_extra_is_explained(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, module: str
) -> None:
    description = json.dumps({"audio": {"sample_rate": 16000}})
    (tmp_path / "en.onnx.json").write_text(description, "utf-8")
    monkeypatch.setitem(sys.modules, module, None)

    with pytest.raises(ImportError, match=r"vocalbin\[piper\]"):
        await Voice(tmp_path / "en.onnx").speak("Hallo")


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"speaker_id": -1}, id="negative-speaker"),
        pytest.param({"length_scale": 0}, id="no-length"),
        pytest.param({"max_buffer_chunks": 0}, id="no-buffer"),
        pytest.param({"max_buffer_chunks": 1.5}, id="fractional-buffer"),
        pytest.param({"unknown": True}, id="unknown-option"),
    ],
)
def test_invalid_options_are_rejected(options: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        make_voice(FakePiperVoice(), **options)
    with pytest.raises(ValidationError, match="frozen"):
        VoiceConfig().speaker_id = 1  # type: ignore[misc]  # -- The test assigns to a frozen field.


class SlowPiperVoice(FakePiperVoice):
    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()
        self.closed = threading.Event()
        self.produced: list[bytes] = []

    def synthesize(self, text: str, syn_config: Any = None) -> Iterator[Any]:
        try:
            yield SimpleNamespace(audio_int16_bytes=b"first")
            self.release.wait(timeout=1)
            for chunk in (b"second", b"third"):
                self.produced.append(chunk)
                yield SimpleNamespace(audio_int16_bytes=chunk)
        finally:
            self.closed.set()


@dataclass
class SpeechReleasedByTheEventLoop:
    loaded: SlowPiperVoice
    speech: Speech
    callback_ran: list[bool] = field(default_factory=list)

    def unblock(self) -> None:
        self.callback_ran.append(True)
        self.loaded.release.set()


@pytest.fixture
async def slow_synthesis() -> AsyncIterator[SpeechReleasedByTheEventLoop]:
    loaded = SlowPiperVoice()
    synthesis = SpeechReleasedByTheEventLoop(loaded, make_voice(loaded).speak("Hello"))
    assert await anext(synthesis.speech) == b"first"
    handle = asyncio.get_running_loop().call_later(0.01, synthesis.unblock)
    yield synthesis
    handle.cancel()
    loaded.release.set()
    await asyncio.to_thread(loaded.closed.wait, 1)
    await synthesis.speech.aclose()


async def test_closing_does_not_block_the_event_loop(
    slow_synthesis: SpeechReleasedByTheEventLoop,
) -> None:
    await slow_synthesis.speech.aclose()
    assert slow_synthesis.callback_ran
    assert slow_synthesis.loaded.closed.is_set()
    assert b"third" not in slow_synthesis.loaded.produced


async def test_cancelling_a_reader_does_not_block_the_event_loop(
    slow_synthesis: SpeechReleasedByTheEventLoop,
) -> None:
    reader = asyncio.create_task(anext(slow_synthesis.speech))
    await asyncio.sleep(0)
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(reader, timeout=5)
    assert slow_synthesis.callback_ran
    assert slow_synthesis.loaded.closed.is_set()
    assert b"third" not in slow_synthesis.loaded.produced


@pytest.mark.parametrize("buffer_chunks", [1, 3])
async def test_synthesis_pauses_while_nobody_reads(buffer_chunks: int) -> None:
    produced: list[int] = []
    blocked = threading.Event()
    closed = threading.Event()

    class FastPiperVoice(FakePiperVoice):
        def synthesize(self, text: str, syn_config: Any = None) -> Iterator[Any]:
            try:
                for index in range(100):
                    produced.append(index)
                    if len(produced) == buffer_chunks + 2:
                        blocked.set()
                    yield SimpleNamespace(audio_int16_bytes=b"audio")
            finally:
                closed.set()

    voice = make_voice(FastPiperVoice(), max_buffer_chunks=buffer_chunks)
    async with asyncio.timeout(5), voice.speak("Hallo") as speech:
        assert await anext(speech) == b"audio"
        assert await asyncio.to_thread(blocked.wait, 5)
        assert len(produced) == buffer_chunks + 2
        await speech.aclose()
        assert closed.is_set()
        assert len(produced) == buffer_chunks + 2
