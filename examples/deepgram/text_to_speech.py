"""Runnable Deepgram text-to-speech examples.

Run with a valid DEEPGRAM_API_KEY environment variable:

    uv run --extra deepgram python examples/deepgram/text_to_speech.py

Generated audio is written to examples/output/. Streaming examples use raw
16-bit PCM at 24 kHz.
"""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

from dotenv import load_dotenv

from vocalbin.deepgram import Client, FlushMode, TextToSpeech, TextToSpeechModel

load_dotenv()

OUTPUT_DIR = Path(__file__).parent.parent / "output"


async def generate(tts: TextToSpeech) -> None:
    audio = await tts.generate("Hallo aus vocalbin mit Deepgram Aura 2!")

    _save(audio.data, "deepgram_generate.wav")
    print(f"generate: {len(audio.data)} bytes, {audio.content_type}")


async def stream(tts: TextToSpeech) -> None:
    async with tts.stream(
        "Dieser vollständige Text wird als Audiostream übertragen."
    ) as speech:
        audio = await speech.read()

    _save(audio.data, "deepgram_stream.pcm")
    print(f"stream: {len(audio.data)} bytes, {speech.format}")


async def stream_text_chunks(tts: TextToSpeech) -> None:
    async def text_chunks() -> AsyncIterator[str]:
        for chunk in (
            "Dieser Text wird ",
            "Stück für Stück ",
            "an Deepgram gesendet.",
        ):
            yield chunk

    audio = bytearray()
    # "first_chunk" starts speaking before the rest of the text has arrived.
    async with tts.stream(
        text_chunks(),
        model=TextToSpeechModel.AURA_2_ORION_EN,
        flush_on=FlushMode.FIRST_CHUNK,
    ) as speech:
        async for chunk in speech:
            audio.extend(chunk)

    _save(audio, "deepgram_stream_text_chunks.pcm")
    print(f"stream text chunks: {len(audio)} bytes")


async def session(tts: TextToSpeech) -> None:
    """A session decides itself when the text sent so far is synthesized."""
    audio = bytearray()
    async with tts.session() as speech:
        await speech.send("Der erste Satz wird sofort gesprochen. ")
        await speech.flush()
        await speech.send("Der zweite folgt danach.")
        await speech.finish()
        async for chunk in speech:
            audio.extend(chunk)

    _save(audio, "deepgram_session.pcm")
    print(f"session: {len(audio)} bytes")


def _save(audio: bytes | bytearray, name: str) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / name).write_bytes(audio)


async def main() -> None:
    async with Client() as client:
        tts = client.tts(model=TextToSpeechModel.AURA_2_THALIA_EN)
        await generate(tts)
        # Keeps one socket open for the streams that use the handle's options.
        await tts.connect()
        await stream(tts)
        await stream_text_chunks(tts)
        await session(tts)


if __name__ == "__main__":
    asyncio.run(main())
