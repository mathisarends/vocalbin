"""Round trip: synthesize text, transcribe it back, and compare.

This doubles as a smoke test for a live OPENAI_API_KEY:

    uv run python -m examples.getting_started.02_round_trip

It fails loudly if the transcript does not contain the key phrase, so it is a
cheap end-to-end check that both endpoints are reachable and wired correctly.
"""

import asyncio

from dotenv import load_dotenv

from vocalbin.openai import Client, TextToSpeechFormat

load_dotenv()

PHRASE = "vocalbin"
TEXT = f"Dies ist ein Round-Trip-Test von {PHRASE}."


async def main() -> None:
    async with Client() as client:
        spoken = await client.tts(response_format=TextToSpeechFormat.WAV).generate(TEXT)
        heard = await client.stt(language="de").transcribe(
            spoken.data, filename="round_trip.wav"
        )

    print(f"spoken:      {TEXT!r}")
    print(f"transcribed: {heard.text!r}")

    if PHRASE.lower() not in heard.text.lower():
        raise SystemExit(f"round trip failed: {PHRASE!r} not found in transcript")
    print("round trip ok")


if __name__ == "__main__":
    asyncio.run(main())
