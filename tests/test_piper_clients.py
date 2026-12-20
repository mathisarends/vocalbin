import asyncio
import json
import sys
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from vocalbin import (
    Audio,
    AudioFormat,
    Connectable,
    Encoding,
    SpeechStream,
    ports,
)
from vocalbin.piper import Client, TextToSpeech

PCM_22K = AudioFormat(Encoding.PCM_S16LE, 22050)


class FakeVoiceConfig:
    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate


class FakeAudioChunk:
    def __init__(self, audio_int16_bytes: bytes) -> None:
        self.audio_int16_bytes = audio_int16_bytes


class FakeVoice:
    def __init__(
        self, chunks: list[bytes] | None = None, error: Exception | None = None
    ) -> None:
        self.config = FakeVoiceConfig(22050)
        self.chunks = chunks if chunks is not None else [b"one", b"two"]
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def synthesize(self, text: str, syn_config: Any = None):
        self.calls.append({"text": text, "syn_config": syn_config})
        for chunk in self.chunks:
            yield FakeAudioChunk(chunk)
        if self.error is not None:
            raise self.error


def make_tts(voice: FakeVoice, **options: Any) -> TextToSpeech:
    return Client(voice=cast(Any, voice)).tts(**options)


async def collect(stream):
    return [chunk async for chunk in stream]


class FakePiperSdk:
    def __init__(self) -> None:
        self.voice = FakeVoice()
        self.loads: list[tuple[str, str | None]] = []
        self.loading_threads: list[int] = []

    def load(self, model_path: str, config_path: str | None = None) -> FakeVoice:
        self.loading_threads.append(threading.get_ident())
        self.loads.append((model_path, config_path))
        return self.voice


@pytest.fixture(autouse=True)
def piper_sdk(monkeypatch: pytest.MonkeyPatch) -> FakePiperSdk:
    sdk = FakePiperSdk()
    monkeypatch.setitem(sys.modules, "piper", SimpleNamespace(PiperVoice=sdk))
    monkeypatch.setitem(
        sys.modules, "piper.config", SimpleNamespace(SynthesisConfig=dict)
    )
    return sdk


async def test_generate_returns_joined_audio() -> None:
    voice = FakeVoice([b"one", b"two"])
    tts = make_tts(voice)

    audio = await tts.generate(
        "Hallo",
        speaker_id=1,
        length_scale=1.1,
        noise_scale=0.5,
        noise_w_scale=0.6,
    )

    assert audio == Audio(b"onetwo", PCM_22K)
    assert audio.content_type == "audio/pcm"
    assert voice.calls == [
        {
            "text": "Hallo",
            "syn_config": {
                "speaker_id": 1,
                "length_scale": 1.1,
                "noise_scale": 0.5,
                "noise_w_scale": 0.6,
            },
        }
    ]


async def test_generate_uses_handle_options() -> None:
    voice = FakeVoice([b"one", b"two"])
    tts = make_tts(voice, speaker_id=2, max_buffer_chunks=4)

    audio = await tts.generate("Hallo")

    assert audio.data == b"onetwo"
    assert voice.calls == [{"text": "Hallo", "syn_config": {"speaker_id": 2}}]


async def test_generate_uses_builtin_defaults() -> None:
    voice = FakeVoice()

    await make_tts(voice).generate("Hallo")

    assert voice.calls == [{"text": "Hallo", "syn_config": {}}]


async def test_generate_rejects_blank_text() -> None:
    with pytest.raises(ValueError, match="text must not be blank"):
        await make_tts(FakeVoice()).generate("   ")


async def test_stream_yields_chunks_from_background_thread() -> None:
    voice = FakeVoice([b"a", b"b", b"c"])
    tts = make_tts(voice)

    async with tts.stream("Hallo", speaker_id=2) as speech:
        chunks = await collect(speech)

    assert chunks == [b"a", b"b", b"c"]
    assert speech.format == PCM_22K
    assert voice.calls == [{"text": "Hallo", "syn_config": {"speaker_id": 2}}]


async def test_stream_can_be_read_as_one_audio() -> None:
    tts = make_tts(FakeVoice([b"a", b"b"]))

    assert await tts.stream("Hallo").read() == Audio(b"ab", PCM_22K)


def test_stream_rejects_blank_text() -> None:
    with pytest.raises(ValueError, match="text must not be blank"):
        make_tts(FakeVoice()).stream(" ")


async def test_stream_propagates_generator_errors() -> None:
    voice = FakeVoice([b"a"], error=RuntimeError("synthesis failed"))

    with pytest.raises(RuntimeError, match="synthesis failed"):
        await collect(make_tts(voice).stream("Hallo"))


async def test_with_options_derives_an_independent_handle() -> None:
    voice = FakeVoice()
    tts = make_tts(voice, speaker_id=2, noise_scale=0.5)

    await tts.with_options(length_scale=1.1).generate("Hallo")

    assert voice.calls[0]["syn_config"] == {
        "speaker_id": 2,
        "noise_scale": 0.5,
        "length_scale": 1.1,
    }
    assert tts.options.length_scale is None


async def test_none_clears_a_handle_option_for_one_call() -> None:
    voice = FakeVoice()
    tts = make_tts(voice, speaker_id=2, noise_scale=0.5)

    await tts.generate("Hallo", speaker_id=None)

    assert voice.calls[-1]["syn_config"] == {"noise_scale": 0.5}
    assert tts.options.speaker_id == 2


def test_handles_implement_the_shared_ports() -> None:
    client = Client(voice=cast(Any, FakeVoice()))

    assert isinstance(client, Connectable)
    assert isinstance(client.tts(), ports.TextToSpeech)
    assert isinstance(client.tts(), Connectable)
    assert not isinstance(client.tts(), ports.IncrementalTextToSpeech)


def test_model_path_and_voice_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="either 'model_path' or 'voice'"):
        Client(model_path="voice.onnx", voice=cast(Any, FakeVoice()))


async def test_context_manager_returns_self_and_closes_cleanly() -> None:
    async with Client(voice=cast(Any, FakeVoice([b"audio"]))) as client:
        audio = await client.tts().generate("Hallo")

    assert audio.data == b"audio"


async def test_connect_loads_the_voice_through_the_official_sdk(
    piper_sdk: FakePiperSdk,
) -> None:
    await Client(Path("voice.onnx"), Path("voice.onnx.json")).connect()

    assert piper_sdk.loads == [("voice.onnx", "voice.onnx.json")]


async def test_connect_explains_the_missing_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "piper", None)

    with pytest.raises(ImportError, match=r"vocalbin\[piper\]"):
        await Client(Path("voice.onnx")).connect()


async def test_synthesis_settings_use_the_official_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules, "piper.config", SimpleNamespace(SynthesisConfig=SimpleNamespace)
    )
    voice = FakeVoice()

    await make_tts(voice).generate("Hallo", speaker_id=1)

    assert voice.calls[0]["syn_config"].speaker_id == 1


async def test_synthesis_explains_the_missing_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "piper.config", None)

    with pytest.raises(ImportError, match=r"vocalbin\[piper\]"):
        await make_tts(FakeVoice()).generate("Hallo")


async def test_creating_a_client_does_not_load_the_model(
    piper_sdk: FakePiperSdk,
) -> None:
    piper_sdk.voice = FakeVoice([b"audio"])
    client = Client(model_path="voices/en.onnx", config_path="voices/en.onnx.json")
    assert piper_sdk.loads == []

    await asyncio.gather(client.connect(), client.tts().connect())
    audio = await client.tts().generate("Hallo")

    assert piper_sdk.loads == [
        (str(Path("voices/en.onnx")), str(Path("voices/en.onnx.json")))
    ]
    assert threading.get_ident() not in piper_sdk.loading_threads
    assert audio == Audio(b"audio", PCM_22K)


async def test_first_synthesis_loads_the_model_on_demand(
    piper_sdk: FakePiperSdk,
) -> None:
    piper_sdk.voice = FakeVoice([b"audio"])

    audio = await Client(model_path="voices/en.onnx").tts().generate("Hallo")

    assert audio.data == b"audio"


@pytest.mark.parametrize(
    ("description_name", "config_name"),
    [
        pytest.param("en.onnx.json", None, id="beside-the-model"),
        pytest.param("custom.json", "custom.json", id="explicit-config"),
    ],
)
async def test_stream_knows_its_format_before_the_model_is_loaded(
    piper_sdk: FakePiperSdk,
    tmp_path: Path,
    description_name: str,
    config_name: str | None,
) -> None:
    model_path = tmp_path / "en.onnx"
    description = json.dumps({"audio": {"sample_rate": 16000}})
    (tmp_path / description_name).write_text(description, "utf-8")
    piper_sdk.voice = FakeVoice([b"audio"])
    piper_sdk.voice.config = FakeVoiceConfig(16000)
    client = Client(model_path, tmp_path / config_name if config_name else None)

    speech = client.tts().stream("Hallo")

    assert speech.format == AudioFormat(Encoding.PCM_S16LE, 16000)
    assert piper_sdk.loads == []
    assert await collect(speech) == [b"audio"]
    assert [model for model, _ in piper_sdk.loads] == [str(model_path)]


async def test_uses_environment_model_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, piper_sdk: FakePiperSdk
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PIPER_MODEL_PATH", "voices/de.onnx")
    monkeypatch.delenv("PIPER_CONFIG_PATH", raising=False)

    client = Client()
    await client.connect()

    assert piper_sdk.loads == [(str(Path("voices/de.onnx")), None)]
    assert client.audio_format == PCM_22K


def test_a_client_needs_a_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PIPER_MODEL_PATH", raising=False)

    with pytest.raises(ValidationError, match="model_path"):
        Client()


class SlowVoice(FakeVoice):
    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()
        self.closed = threading.Event()
        self.produced: list[bytes] = []

    def synthesize(self, text: str, syn_config: Any = None):
        try:
            yield FakeAudioChunk(b"first")
            self.release.wait(timeout=1)
            self.produced.append(b"second")
            yield FakeAudioChunk(b"second")
            self.produced.append(b"third")
            yield FakeAudioChunk(b"third")
        finally:
            self.closed.set()


@dataclass
class StreamReleasedByTheEventLoop:
    voice: SlowVoice
    stream: SpeechStream
    callback_ran: list[bool] = field(default_factory=list)

    def unblock(self) -> None:
        self.callback_ran.append(True)
        self.voice.release.set()


@pytest.fixture
async def slow_synthesis() -> AsyncIterator[StreamReleasedByTheEventLoop]:
    voice = SlowVoice()
    synthesis = StreamReleasedByTheEventLoop(voice, make_tts(voice).stream("Hello"))
    assert await anext(synthesis.stream) == b"first"
    handle = asyncio.get_running_loop().call_later(0.01, synthesis.unblock)
    yield synthesis
    handle.cancel()
    voice.release.set()
    await asyncio.to_thread(voice.closed.wait, 1)
    await synthesis.stream.aclose()


async def test_closing_piper_stream_keeps_event_loop_responsive(
    slow_synthesis: StreamReleasedByTheEventLoop,
) -> None:
    await slow_synthesis.stream.aclose()

    assert slow_synthesis.callback_ran
    assert slow_synthesis.voice.closed.is_set()
    assert b"third" not in slow_synthesis.voice.produced


async def test_cancelling_piper_stream_keeps_event_loop_responsive(
    slow_synthesis: StreamReleasedByTheEventLoop,
) -> None:
    task = asyncio.create_task(anext(slow_synthesis.stream))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)

    assert slow_synthesis.callback_ran
    assert slow_synthesis.voice.closed.is_set()
    assert b"third" not in slow_synthesis.voice.produced


@pytest.mark.parametrize("config_path", ["explicit.json", Path("explicit.json")])
@pytest.mark.parametrize("environment_config", [None, "environment.json"])
async def test_explicit_piper_config_overrides_environment_with_environment_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_path: str | Path,
    environment_config: str | None,
    piper_sdk: FakePiperSdk,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PIPER_MODEL_PATH", "environment.onnx")
    if environment_config is None:
        monkeypatch.delenv("PIPER_CONFIG_PATH", raising=False)
    else:
        monkeypatch.setenv("PIPER_CONFIG_PATH", environment_config)

    await Client(config_path=config_path).connect()

    assert piper_sdk.loads == [("environment.onnx", "explicit.json")]


async def test_environment_config_path_is_used_with_the_environment_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, piper_sdk: FakePiperSdk
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PIPER_MODEL_PATH", "environment.onnx")
    monkeypatch.setenv("PIPER_CONFIG_PATH", "environment.json")

    await Client().connect()

    assert piper_sdk.loads == [("environment.onnx", "environment.json")]


@pytest.mark.parametrize("buffer_chunks", [1, 3])
async def test_piper_backpressure_bounds_synthesis_and_close_unblocks_producer(
    buffer_chunks: int,
) -> None:
    produced: list[int] = []
    blocked = threading.Event()
    closed = threading.Event()

    class FastVoice(FakeVoice):
        def synthesize(self, text: str, syn_config: Any = None):
            try:
                for index in range(100):
                    produced.append(index)
                    if len(produced) == buffer_chunks + 2:
                        blocked.set()
                    yield FakeAudioChunk(b"audio")
            finally:
                closed.set()

    tts = make_tts(FastVoice(), max_buffer_chunks=buffer_chunks)
    async with tts.stream("Hallo") as stream:
        assert await anext(stream) == b"audio"
        assert await asyncio.to_thread(blocked.wait, 5)
        assert len(produced) == buffer_chunks + 2
        await asyncio.wait_for(stream.aclose(), 5)
        assert closed.is_set()
        assert len(produced) == buffer_chunks + 2


@pytest.mark.parametrize(
    "size",
    [
        pytest.param(0, id="zero"),
        pytest.param(-1, id="negative"),
        pytest.param(1.5, id="fraction"),
    ],
)
def test_piper_rejects_invalid_buffer_sizes(size: float) -> None:
    with pytest.raises(ValidationError, match="max_buffer_chunks"):
        make_tts(FakeVoice(), max_buffer_chunks=size)
