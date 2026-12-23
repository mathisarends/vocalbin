import asyncio
from collections.abc import AsyncGenerator, AsyncIterable
from typing import Any

import pytest

from scripts import benchmark_tts as bench
from vocalbin import (
    AudioFormat,
    Encoding,
    Speech,
    Voice,
    cartesia,
    deepgram,
    piper,
)

FORMAT = AudioFormat(Encoding.PCM_S16LE, 24000)


class FakeVoice(Voice):
    def __init__(self) -> None:
        self.warmed_up = False
        self.closed = False
        self.requests = 0
        self.speech_closed = False

    def speak(self, text: str | AsyncIterable[str]) -> Speech:
        self.requests += 1
        return Speech(self._synthesize(text), FORMAT)

    async def warm_up(self) -> None:
        self.warmed_up = True

    async def aclose(self) -> None:
        self.closed = True

    async def _synthesize(
        self, text: str | AsyncIterable[str]
    ) -> AsyncGenerator[bytes]:
        try:
            async for chunk in self.audio(text):
                yield chunk
        finally:
            self.speech_closed = True

    async def audio(self, text: str | AsyncIterable[str]) -> AsyncGenerator[bytes]:
        if isinstance(text, str):
            yield b""
            yield text.encode()
        else:
            async for chunk in text:
                yield chunk.encode()


async def test_benchmark_times_the_first_audio_and_drains_the_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter((10.0, 10.1, 10.3))
    monkeypatch.setattr(bench, "perf_counter", lambda: next(ticks))
    voice = FakeVoice()
    sample = await bench.measure(voice, bench.Options("fake", text="audio"))
    assert sample.first_audio_ms == pytest.approx(100)
    assert sample.total_ms == pytest.approx(300)
    assert sample.audio_bytes == 5
    assert sample.text_to_first_audio_ms == sample.first_audio_ms
    assert voice.speech_closed


async def test_benchmark_reports_text_availability_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter((10.0, 10.05, 10.08, 10.4))
    monkeypatch.setattr(bench, "perf_counter", lambda: next(ticks))
    sample = await bench.measure(
        FakeVoice(),
        bench.Options(
            "fake",
            text_chunks=("First", "Second"),
            first_text_delay_ms=1,
            chunk_delay_ms=1,
        ),
    )
    assert sample.first_text_ms == pytest.approx(50)
    assert sample.text_to_first_audio_ms == pytest.approx(30)
    assert sample.audio_bytes == len(b"FirstSecond")


async def test_benchmark_separates_new_voices_and_warm_reuse() -> None:
    voices: list[FakeVoice] = []

    def build() -> Voice:
        voices.append(FakeVoice())
        return voices[-1]

    report = await bench.benchmark(bench.Options("fake", runs=3, warmup=2), build)
    assert len(voices) == 4
    assert all(voice.closed for voice in voices)
    assert [voice.requests for voice in voices] == [1, 1, 1, 5]
    assert [voice.warmed_up for voice in voices] == [False, False, False, True]
    assert report["phases"]["warm"]["warm_up_ms"] is not None
    assert report["phases"]["cold"]["warm_up_ms"] is None
    assert len(report["phases"]["warm"]["samples"]) == 3


@pytest.mark.parametrize("mode", ["cold", "warm"])
async def test_benchmark_closes_voices_after_failed_measurements(mode: str) -> None:
    class BrokenVoice(FakeVoice):
        async def audio(self, text: str | AsyncIterable[str]) -> AsyncGenerator[bytes]:
            raise RuntimeError("failed")
            yield b"unreachable"

    voice = BrokenVoice()
    with pytest.raises(RuntimeError, match="failed"):
        await bench.benchmark(bench.Options("fake", mode=mode, runs=1), lambda: voice)
    assert voice.closed
    assert voice.speech_closed


async def test_benchmark_rejects_empty_audio_and_times_out_with_cleanup() -> None:
    class EmptyVoice(FakeVoice):
        async def audio(self, text: str | AsyncIterable[str]) -> AsyncGenerator[bytes]:
            if False:
                yield b""

    with pytest.raises(ValueError, match="without audio"):
        await bench.measure(EmptyVoice(), bench.Options("fake"))

    class StalledVoice(FakeVoice):
        async def audio(self, text: str | AsyncIterable[str]) -> AsyncGenerator[bytes]:
            await asyncio.Event().wait()
            yield b"unreachable"

    voice = StalledVoice()
    with pytest.raises(TimeoutError):
        await bench.measure(voice, bench.Options("fake", timeout_seconds=0.01))
    assert voice.speech_closed


def test_benchmark_summary_uses_median_and_nearest_rank_p95() -> None:
    samples = [bench.Sample(float(i), 0, float(i), 20, 5) for i in range(1, 21)]
    summary = bench.summarize(samples)
    assert summary["p50_first_audio_ms"] == 10.5
    assert summary["p95_first_audio_ms"] == 19


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param(["--runs", "0"], id="no-runs"),
        pytest.param(["--warmup", "0"], id="no-warmup"),
        pytest.param(["--timeout-seconds", "nan"], id="nan-timeout"),
        pytest.param(["--text", " "], id="blank-text"),
        pytest.param(["--text-chunks", "Hello"], id="chunks-for-a-text-provider"),
        pytest.param(["--first-text-delay-ms", "1"], id="delay-without-chunks"),
        pytest.param(["--buffer-delay-ms", "5001"], id="too-long-buffer-delay"),
        pytest.param(["--provider", "deepgram", "--model", "a"], id="deepgram-model"),
    ],
)
def test_benchmark_rejects_invalid_options(extra: list[str]) -> None:
    with pytest.raises(SystemExit):
        bench.parse_options(["--provider", "piper", *extra])


def test_benchmark_parses_incremental_text_without_loading_credentials() -> None:
    options = bench.parse_options(
        [
            "--provider",
            "deepgram",
            "--text-chunks",
            "First. ",
            "Second.",
            "--chunk-delay-ms",
            "200",
        ]
    )
    assert options.text_chunks == ("First. ", "Second.")
    assert options.text == "First. Second."


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        pytest.param(
            bench.Options(
                "cartesia", model="sonic-3", voice="voice-id", buffer_delay_ms=20
            ),
            cartesia.VoiceConfig(
                voice="voice-id", model="sonic-3", max_buffer_delay_ms=20
            ),
            id="cartesia",
        ),
        pytest.param(
            bench.Options("deepgram", voice="aura-2-luna-en"),
            deepgram.VoiceConfig(voice="aura-2-luna-en"),
            id="deepgram",
        ),
        pytest.param(
            bench.Options("piper", model_path="voice.onnx"),
            piper.VoiceConfig(),
            id="piper",
        ),
    ],
)
def test_benchmark_builds_the_selected_voice(
    monkeypatch: pytest.MonkeyPatch, options: bench.Options, expected: object
) -> None:
    for provider in ("CARTESIA", "DEEPGRAM"):
        monkeypatch.setenv(f"{provider}_API_KEY", "test")
    voice: Any = bench.create_voice(options)
    assert voice.options == expected


async def test_benchmark_produces_text_while_connection_setup_is_waiting() -> None:
    class ConnectingVoice(FakeVoice):
        async def audio(self, text: str | AsyncIterable[str]) -> AsyncGenerator[bytes]:
            assert not isinstance(text, str)
            await asyncio.sleep(0.02)
            async for chunk in text:
                yield chunk.encode()

    sample = await bench.measure(
        ConnectingVoice(), bench.Options("fake", text_chunks=("Hi",))
    )
    assert sample.first_text_ms < sample.first_audio_ms
    assert sample.text_to_first_audio_ms > 0


async def test_benchmark_paces_flushes_outside_the_measured_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pauses: list[float] = []

    async def pause(delay: float) -> None:
        pauses.append(delay)

    monkeypatch.setattr(bench, "sleep", pause)
    options = bench.Options(
        "deepgram", mode="warm", runs=2, warmup=1, text_chunks=("First.", "Second.")
    )
    report = await bench.benchmark(options, FakeVoice)
    assert report["request_pause_ms"] == 3100
    assert pauses == [3.1, 3.1]


def test_benchmark_pacing_can_be_disabled_for_burst_measurements() -> None:
    assert bench.request_pause_ms(bench.Options("deepgram", pause_ms=0)) == 0
    assert bench.request_pause_ms(bench.Options("deepgram")) == 3100


async def test_benchmark_releases_cold_voices_before_constructing_the_next() -> None:
    import weakref

    references: list[weakref.ReferenceType[FakeVoice]] = []

    def build() -> Voice:
        assert all(reference() is None for reference in references)
        voice = FakeVoice()
        references.append(weakref.ref(voice))
        return voice

    await bench.benchmark(bench.Options("fake", runs=2, mode="both"), build)
    assert len(references) == 3
    assert all(reference() is None for reference in references)
