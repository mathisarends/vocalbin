from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
from asyncio import sleep
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import asdict, dataclass
from importlib.metadata import version
from statistics import median
from time import perf_counter
from typing import Any

from dotenv import load_dotenv

from vocalbin import Voice, cartesia, deepgram, piper

_DEFAULT_TEXT = "Hello! This is a first-audio latency benchmark."


@dataclass(frozen=True)
class Options:
    provider: str
    mode: str = "both"
    runs: int = 10
    warmup: int = 1
    text: str = _DEFAULT_TEXT
    text_chunks: tuple[str, ...] = ()
    first_text_delay_ms: int = 0
    chunk_delay_ms: int = 0
    model: str | None = None
    voice: str | None = None
    model_path: str | None = None
    buffer_delay_ms: int = 0
    timeout_seconds: float = 30
    pause_ms: int | None = None


@dataclass(frozen=True)
class Sample:
    first_audio_ms: float
    first_text_ms: float
    text_to_first_audio_ms: float
    total_ms: float
    audio_bytes: int


class PacedText:
    def __init__(self, options: Options) -> None:
        self.first_chunk_at: float | None = None
        self._options = options
        self._queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=1)

    async def produce(self) -> None:
        if self._options.first_text_delay_ms:
            await asyncio.sleep(self._options.first_text_delay_ms / 1000)
        for index, chunk in enumerate(self._options.text_chunks):
            if index:
                await asyncio.sleep(self._options.chunk_delay_ms / 1000)
            else:
                self.first_chunk_at = perf_counter()
            await self._queue.put(chunk)
        await self._queue.put(None)

    async def chunks(self) -> AsyncIterator[str]:
        while (chunk := await self._queue.get()) is not None:
            yield chunk


def create_voice(options: Options) -> Voice:
    if options.provider == "cartesia":
        return cartesia.Voice(
            options.voice or "",
            model=options.model or "sonic-3.5",
            max_buffer_delay_ms=options.buffer_delay_ms,
        )
    if options.provider == "deepgram":
        return deepgram.Voice(options.voice or "aura-2-thalia-en")
    return piper.Voice(options.model_path)


async def measure(voice: Voice, options: Options) -> Sample:
    text = PacedText(options)
    first_audio_ms: float | None = None
    audio_bytes = 0
    started = perf_counter()

    producer = asyncio.create_task(text.produce()) if options.text_chunks else None
    try:
        speech = voice.speak(text.chunks() if options.text_chunks else options.text)
        async with asyncio.timeout(options.timeout_seconds), speech:
            async for chunk in speech:
                if not chunk:
                    continue
                if first_audio_ms is None:
                    first_audio_ms = _elapsed_ms(started)
                audio_bytes += len(chunk)
    finally:
        if producer is not None:
            producer.cancel()
            with suppress(asyncio.CancelledError):
                await producer
    total_ms = _elapsed_ms(started)
    if first_audio_ms is None:
        raise ValueError(
            "The speech ended without audio; no latency sample was recorded."
        )
    first_text_ms = (
        (text.first_chunk_at - started) * 1000
        if text.first_chunk_at is not None
        else 0.0
    )
    return Sample(
        first_audio_ms,
        first_text_ms,
        first_audio_ms - first_text_ms,
        total_ms,
        audio_bytes,
    )


def summarize(samples: list[Sample]) -> dict[str, float]:
    values = sorted(sample.first_audio_ms for sample in samples)
    return {
        "p50_first_audio_ms": median(values),
        "p95_first_audio_ms": values[math.ceil(len(values) * 0.95) - 1],
        "min_first_audio_ms": values[0],
        "max_first_audio_ms": values[-1],
    }


def request_pause_ms(options: Options) -> int:
    if options.pause_ms is not None:
        return options.pause_ms
    if options.provider != "deepgram":
        return 0
    return 3100


class Sampler:
    def __init__(self, options: Options, build: Callable[[], Voice]) -> None:
        self._setup_ms: list[float] = []
        self.resolved_config: dict[str, Any] | None = None
        self._options = options
        self._build = build
        self._pause_ms = request_pause_ms(options)
        self._measured_once = False

    async def measure_cold(self) -> dict[str, Any]:
        self._setup_ms = []
        samples = [await self._sample_new_voice() for _ in range(self._options.runs)]
        return self._phase(samples, warm_up_ms=None, warmup_requests=0)

    async def measure_warm(self) -> dict[str, Any]:
        self._setup_ms = []
        async with self._new_voice() as voice:
            started = perf_counter()
            async with asyncio.timeout(self._options.timeout_seconds):
                await voice.warm_up()
            warm_up_ms = _elapsed_ms(started)
            for _ in range(self._options.warmup):
                await self._sample(voice)
            samples = [await self._sample(voice) for _ in range(self._options.runs)]
        return self._phase(
            samples, warm_up_ms=warm_up_ms, warmup_requests=self._options.warmup
        )

    async def _sample_new_voice(self) -> Sample:
        async with self._new_voice() as voice:
            return await self._sample(voice)

    def _new_voice(self) -> Voice:
        started = perf_counter()
        voice = self._build()
        self._setup_ms.append(_elapsed_ms(started))
        return voice

    async def _sample(self, voice: Voice) -> Sample:
        if self._measured_once and self._pause_ms:
            await sleep(self._pause_ms / 1000)
        self._measured_once = True
        sample = await measure(voice, self._options)
        config = getattr(voice, "options", None)
        if config is not None:
            self.resolved_config = config.model_dump(mode="json")
        return sample

    def _phase(
        self, samples: list[Sample], *, warm_up_ms: float | None, warmup_requests: int
    ) -> dict[str, Any]:
        return {
            "summary": summarize(samples),
            "samples": [asdict(sample) for sample in samples],
            "setup_ms": self._setup_ms,
            "warm_up_ms": warm_up_ms,
            "warmup_requests": warmup_requests,
        }


async def benchmark(
    options: Options, factory: Callable[[], Voice] | None = None
) -> dict[str, Any]:
    build = factory if factory is not None else lambda: create_voice(options)
    sampler = Sampler(options, build)
    phases: dict[str, Any] = {}
    if options.mode in ("cold", "both"):
        phases["cold"] = await sampler.measure_cold()
    if options.mode in ("warm", "both"):
        phases["warm"] = await sampler.measure_warm()
    return {
        "options": asdict(options),
        "request_pause_ms": request_pause_ms(options),
        "resolved_config": sampler.resolved_config,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "vocalbin": version("vocalbin"),
        },
        "phases": phases,
    }


def _elapsed_ms(started: float) -> float:
    return (perf_counter() - started) * 1000


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return parsed


def parse_options(argv: list[str] | None = None) -> Options:
    parser = argparse.ArgumentParser(
        description=(
            "Measure TTS first-audio latency with full stream draining. "
            "Selected remote providers make billable API requests."
        )
    )
    parser.add_argument(
        "--provider", required=True, choices=("cartesia", "deepgram", "piper")
    )
    parser.add_argument("--mode", choices=("cold", "warm", "both"), default="both")
    parser.add_argument("--runs", type=positive_int, default=10)
    parser.add_argument("--warmup", type=positive_int, default=1)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", default=None)
    source.add_argument("--text-chunks", nargs="+")
    parser.add_argument("--first-text-delay-ms", type=nonnegative_int, default=0)
    parser.add_argument("--chunk-delay-ms", type=nonnegative_int, default=0)
    parser.add_argument("--pause-ms", type=nonnegative_int, default=None)
    parser.add_argument("--model")
    parser.add_argument("--voice")
    parser.add_argument("--model-path")
    parser.add_argument("--buffer-delay-ms", type=nonnegative_int, default=0)
    parser.add_argument("--timeout-seconds", type=positive_float, default=30)
    args = parser.parse_args(argv)
    chunks = tuple(args.text_chunks or ())
    text = args.text if args.text is not None else _DEFAULT_TEXT
    if not text.strip() or any(not chunk.strip() for chunk in chunks):
        parser.error("text and text chunks must not be blank")
    if args.provider == "cartesia" and not args.voice:
        parser.error("--voice is required for Cartesia")
    if chunks and args.provider not in ("cartesia", "deepgram"):
        parser.error("--text-chunks requires Cartesia or Deepgram")
    if (args.first_text_delay_ms or args.chunk_delay_ms) and not chunks:
        parser.error("text delays require --text-chunks")
    if args.provider == "piper" and args.model:
        parser.error("use --model-path for Piper")
    if args.provider == "deepgram" and args.model:
        parser.error("use --voice for Deepgram; a voice includes its model")
    if args.provider != "piper" and args.model_path:
        parser.error("--model-path requires Piper")
    if args.buffer_delay_ms > 5000:
        parser.error("--buffer-delay-ms must be between 0 and 5000")
    values = vars(args)
    values["text"] = "".join(chunks) if chunks else text
    values["text_chunks"] = chunks
    return Options(**values)


def main(argv: list[str] | None = None) -> None:
    # vocalbin reads credentials from the environment only.
    load_dotenv()
    options = parse_options(argv)
    print(json.dumps(asyncio.run(benchmark(options)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
