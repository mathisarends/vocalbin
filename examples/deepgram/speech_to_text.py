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

from vocalbin.deepgram import Client, SpeechToText

load_dotenv()

OUTPUT_DIR = Path(__file__).parent.parent / "output"
SAMPLE = OUTPUT_DIR / "deepgram_sample.wav"
SAMPLE_TEXT = "Good morning, this is a transcription test for vocalbin."


async def from_path(stt: SpeechToText) -> None:
    transcript = await stt.transcribe(SAMPLE, smart_format=True)
    print(f"from_path: {transcript.text!r}, confidence {transcript.confidence}")


async def from_bytes(stt: SpeechToText) -> None:
    transcript = await stt.transcribe(SAMPLE.read_bytes())
    print(f"from_bytes: {transcript.text!r}")


async def with_keyterms(stt: SpeechToText) -> None:
    # A derived handle keeps its options for every call made through it.
    annotated = stt.with_options(keyterms=["vocalbin"], punctuate=True, diarize=True)
    transcript = await annotated.transcribe(SAMPLE)
    print(f"with_keyterms: {transcript.text!r}, request {transcript.request_id}")


async def ensure_sample(client: Client) -> None:
    if SAMPLE.exists():
        return
    audio = await client.tts().generate(SAMPLE_TEXT)
    OUTPUT_DIR.mkdir(exist_ok=True)
    SAMPLE.write_bytes(audio.data)


async def main() -> None:
    async with Client() as client:
        await ensure_sample(client)
        stt = client.stt()
        await from_path(stt)
        await from_bytes(stt)
        await with_keyterms(stt)


if __name__ == "__main__":
    asyncio.run(main())
