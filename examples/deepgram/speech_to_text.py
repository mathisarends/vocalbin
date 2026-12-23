"""Runnable Deepgram speech-to-text examples.

Run with a valid DEEPGRAM_API_KEY environment variable:

    uv run --extra deepgram python examples/deepgram/speech_to_text.py

The examples need an audio file. If examples/output/deepgram_sample.wav does not
exist, it is generated once via text-to-speech so every example is
self-contained.
"""

import asyncio
from pathlib import Path

from dotenv import load_dotenv

from vocalbin.deepgram import Transcriber, Voice

load_dotenv()

SAMPLE = Path(__file__).parent.parent / "output" / "deepgram_sample.wav"
SAMPLE_TEXT = "Good morning, this is a transcription test for vocalbin."


async def defaults(transcriber: Transcriber) -> None:
    transcript = await transcriber.listen(SAMPLE)
    print(f"defaults: {transcript.text!r}, confidence {transcript.confidence}")


async def annotated(transcriber: Transcriber) -> None:
    speakers = transcriber.with_options(
        keyterms=["vocalbin"], smart_format=True, diarize=True
    )
    transcript = await speakers.listen(SAMPLE)
    print(f"annotated: {transcript.text!r}, request {transcript.request_id}")


async def ensure_sample() -> None:
    if SAMPLE.exists():
        return
    async with Voice() as voice:
        (await voice.speak(SAMPLE_TEXT)).save(SAMPLE)


async def main() -> None:
    await ensure_sample()
    async with Transcriber() as transcriber:
        await defaults(transcriber)
        await annotated(transcriber)


if __name__ == "__main__":
    asyncio.run(main())
