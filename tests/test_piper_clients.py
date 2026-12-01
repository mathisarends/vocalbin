import asyncio
import builtins
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from vocalbin import Audio, AudioFormat, Connectable, Encoding, ports
from vocalbin.piper import Client, TextToSpeech
from vocalbin.piper import client as piper_client
from vocalbin.piper.tts import client as piper_tts_client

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


@pytest.fixture(autouse=True)
def stub_syn_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(piper_tts_client, "_build_syn_config", lambda params: params)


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


def test_create_voice_uses_official_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "piper":
            return SimpleNamespace(
                PiperVoice=SimpleNamespace(
                    load=lambda model_path, config_path=None: SimpleNamespace(
                        model_path=model_path, config_path=config_path
                    )
                )
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    voice = cast(
        Any, piper_client._create_voice(Path("voice.onnx"), Path("voice.onnx.json"))
    )

    assert voice.model_path == "voice.onnx"
    assert voice.config_path == "voice.onnx.json"


def test_create_voice_explains_missing_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "piper":
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(ImportError, match=r"vocalbin\[piper\]"):
        piper_client._create_voice(Path("voice.onnx"), None)


def test_build_syn_config_uses_official_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    original_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "piper.config":
            return SimpleNamespace(
                SynthesisConfig=lambda **params: SimpleNamespace(**params)
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    syn_config = cast(Any, piper_tts_client._build_syn_config({"speaker_id": 1}))

    assert syn_config.speaker_id == 1


def test_build_syn_config_explains_missing_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()
    original_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "piper.config":
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(ImportError, match=r"vocalbin\[piper\]"):
        piper_tts_client._build_syn_config({})


async def test_creating_a_client_does_not_load_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voice = FakeVoice([b"audio"])
    main_thread = threading.get_ident()
    loads: list[tuple[Path, Path | None]] = []

    def create_voice(model_path: Path, config_path: Path | None) -> Any:
        assert threading.get_ident() != main_thread
        loads.append((model_path, config_path))
        return voice

    monkeypatch.setattr(piper_client, "_create_voice", create_voice)
    client = Client(model_path="voices/en.onnx", config_path="voices/en.onnx.json")
    assert loads == []

    await asyncio.gather(client.connect(), client.tts().connect())
    audio = await client.tts().generate("Hallo")

    assert loads == [(Path("voices/en.onnx"), Path("voices/en.onnx.json"))]
    assert audio == Audio(b"audio", PCM_22K)


async def test_first_synthesis_loads_the_model_on_demand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voice = FakeVoice([b"audio"])
    monkeypatch.setattr(piper_client, "_create_voice", lambda model, config: voice)

    audio = await Client(model_path="voices/en.onnx").tts().generate("Hallo")

    assert audio.data == b"audio"


@pytest.mark.parametrize("explicit_config", [False, True])
async def test_stream_knows_its_format_before_the_model_is_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, explicit_config: bool
) -> None:
    model_path = tmp_path / "en.onnx"
    description = tmp_path / ("custom.json" if explicit_config else "en.onnx.json")
    description.write_text(json.dumps({"audio": {"sample_rate": 16000}}), "utf-8")
    loads: list[Path] = []
    voice = FakeVoice([b"audio"])
    voice.config = FakeVoiceConfig(16000)

    def create_voice(model: Path, config: Path | None) -> Any:
        loads.append(model)
        return voice

    monkeypatch.setattr(piper_client, "_create_voice", create_voice)
    client = Client(model_path, description if explicit_config else None)

    speech = client.tts().stream("Hallo")

    assert speech.format == AudioFormat(Encoding.PCM_S16LE, 16000)
    assert loads == []
    assert await collect(speech) == [b"audio"]
    assert loads == [model_path]


async def test_uses_environment_model_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    voice = FakeVoice([b"audio"])
    monkeypatch.setenv("PIPER_MODEL_PATH", "voices/de.onnx")
    monkeypatch.delenv("PIPER_CONFIG_PATH", raising=False)

    def create_voice(model_path: Path, config_path: Path | None) -> Any:
        assert model_path == Path("voices/de.onnx")
        assert config_path is None
        return voice

    monkeypatch.setattr(piper_client, "_create_voice", create_voice)

    client = Client()
    await client.connect()

    assert client.audio_format == PCM_22K


def test_a_client_needs_a_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PIPER_MODEL_PATH", raising=False)

    with pytest.raises(ValidationError, match="model_path"):
        Client()


@pytest.mark.parametrize("cancel", [False, True])
async def test_stopping_piper_stream_keeps_event_loop_responsive(
    cancel: bool,
) -> None:
    release = threading.Event()
    closed = threading.Event()
    produced: list[bytes] = []

    class SlowVoice(FakeVoice):
        def synthesize(self, text: str, syn_config: Any = None):
            try:
                yield FakeAudioChunk(b"first")
                release.wait(timeout=1)
                produced.append(b"second")
                yield FakeAudioChunk(b"second")
                produced.append(b"third")
                yield FakeAudioChunk(b"third")
            finally:
                closed.set()

    stream = make_tts(SlowVoice()).stream("Hello")
    assert await anext(stream) == b"first"
    callback_ran = []

    def unblock() -> None:
        callback_ran.append(True)
        release.set()

    handle = asyncio.get_running_loop().call_later(0.01, unblock)
    try:
        if cancel:
            task = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
        else:
            await stream.aclose()
        assert callback_ran
        assert closed.is_set()
        assert b"third" not in produced
    finally:
        handle.cancel()
        release.set()
        await asyncio.to_thread(closed.wait, 1)
        await stream.aclose()


@pytest.mark.parametrize("config_path", ["explicit.json", Path("explicit.json")])
@pytest.mark.parametrize("environment_config", [None, "environment.json"])
async def test_explicit_piper_config_overrides_environment_with_environment_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_path: str | Path,
    environment_config: str | None,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PIPER_MODEL_PATH", "environment.onnx")
    if environment_config is None:
        monkeypatch.delenv("PIPER_CONFIG_PATH", raising=False)
    else:
        monkeypatch.setenv("PIPER_CONFIG_PATH", environment_config)
    loads: list[tuple[Path, Path | None]] = []

    def create_voice(model_path: Path, resolved_config: Path | None) -> Any:
        loads.append((model_path, resolved_config))
        return FakeVoice()

    monkeypatch.setattr(piper_client, "_create_voice", create_voice)

    await Client(config_path=config_path).connect()

    assert loads == [(Path("environment.onnx"), Path("explicit.json"))]


async def test_environment_config_path_is_used_with_the_environment_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PIPER_MODEL_PATH", "environment.onnx")
    monkeypatch.setenv("PIPER_CONFIG_PATH", "environment.json")
    loads: list[tuple[Path, Path | None]] = []

    def create_voice(model_path: Path, resolved_config: Path | None) -> Any:
        loads.append((model_path, resolved_config))
        return FakeVoice()

    monkeypatch.setattr(piper_client, "_create_voice", create_voice)

    await Client().connect()

    assert loads == [(Path("environment.onnx"), Path("environment.json"))]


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

    stream = make_tts(FastVoice(), max_buffer_chunks=buffer_chunks).stream("Hallo")
    try:
        assert await anext(stream) == b"audio"
        assert await asyncio.to_thread(blocked.wait, 5)
        assert len(produced) == buffer_chunks + 2
        await asyncio.wait_for(stream.aclose(), 5)
        assert closed.is_set()
        assert len(produced) == buffer_chunks + 2
    finally:
        await stream.aclose()


def test_piper_rejects_invalid_buffer_sizes() -> None:
    for size in (0, -1, 1.5):
        with pytest.raises(ValidationError, match="max_buffer_chunks"):
            make_tts(FakeVoice(), max_buffer_chunks=size)
