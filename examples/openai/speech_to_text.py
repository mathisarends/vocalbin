"""Runnable speech-to-text examples covering every model and response format.

Run with valid OPENAI_API_KEY and DEEPGRAM_API_KEY environment variables:

    uv run --extra deepgram python examples/openai/speech_to_text.py

The examples need an audio file. If examples/output/sample.wav does not exist,
it is generated once with a Deepgram voice so every example below is self-contained.
"""

import asyncio
from pathlib import Path

from dotenv import load_dotenv

from vocalbin.deepgram import Voice
from vocalbin.openai import Transcriber

load_dotenv()

OUTPUT_DIR = Path(__file__).parent.parent / "output"
SAMPLE = OUTPUT_DIR / "sample.wav"
SAMPLE_TEXT = "Guten Morgen, dies ist ein Test der Transkription mit vocalbin."


async def defaults(transcriber: Transcriber) -> None:
    """Read a file with gpt-transcribe."""
    transcript = await transcriber.listen(SAMPLE)
    print(f"defaults: {transcript.text!r}")


async def json_with_logprobs(transcriber: Transcriber) -> None:
    """gpt-4o-transcribe: logprobs in `raw`, plus prompt and temperature hints."""
    detailed = transcriber.with_options(
        model="gpt-4o-transcribe",
        language="de",
        prompt="vocalbin, Transkription",
        temperature=0.0,
        include=["logprobs"],
    )
    print(f"logprobs: {(await detailed.listen(SAMPLE)).text!r}")


async def plain_text(transcriber: Transcriber) -> None:
    """gpt-4o-mini-transcribe: the text format returns a plain string."""
    mini = transcriber.with_options(
        model="gpt-4o-mini-transcribe", response_format="text"
    )
    transcript = await mini.listen(SAMPLE)
    print(f"text: raw is str -> {isinstance(transcript.raw, str)}")


async def diarized(transcriber: Transcriber) -> None:
    """gpt-4o-transcribe-diarize: per-speaker segments in `raw`."""
    speakers = transcriber.with_options(
        model="gpt-4o-transcribe-diarize", response_format="diarized_json"
    )
    print(f"diarized: {(await speakers.listen(SAMPLE)).text!r}")


async def timestamps(transcriber: Transcriber) -> None:
    """whisper-1: word and segment timestamps in `raw`."""
    timed = transcriber.with_options(
        model="whisper-1",
        response_format="verbose_json",
        timestamp_granularities=["word", "segment"],
    )
    print(f"timestamps: {(await timed.listen(SAMPLE)).text!r}")


async def subtitles(transcriber: Transcriber) -> None:
    """whisper-1: subtitle formats; the text is the raw srt or vtt file."""
    srt = transcriber.with_options(model="whisper-1", response_format="srt")
    vtt = srt.with_options(response_format="vtt")
    for suffix, whisper in (("srt", srt), ("vtt", vtt)):
        transcript = await whisper.listen(SAMPLE)
        target = OUTPUT_DIR / f"transcript.{suffix}"
        target.write_text(transcript.text, encoding="utf-8")
        print(f"{suffix}: {len(transcript.text)} chars")


async def _ensure_sample() -> None:
    if SAMPLE.exists():
        return
    async with Voice("aura-2-viktoria-de") as voice:
        (await voice.speak(SAMPLE_TEXT)).save(SAMPLE)
    print(f"generated sample: {SAMPLE}")


async def main() -> None:
    await _ensure_sample()
    async with Transcriber() as transcriber:
        await defaults(transcriber)
        await json_with_logprobs(transcriber)
        await plain_text(transcriber)
        await diarized(transcriber)
        await timestamps(transcriber)
        await subtitles(transcriber)


if __name__ == "__main__":
    asyncio.run(main())
