"""Round trip: synthesize text, transcribe it back, and compare.

This doubles as a smoke test for a live DEEPGRAM_API_KEY:

    uv run --extra deepgram python -m examples.getting_started.02_round_trip

It fails loudly if the transcript does not contain the key phrase, so it is a
cheap end-to-end check that both endpoints are reachable and wired correctly.
"""

import asyncio

from dotenv import load_dotenv

from vocalbin import deepgram

load_dotenv()

PHRASE = "synthetische Sprache"
TEXT = f"Das ist {PHRASE}."


async def main() -> None:
    async with (
        deepgram.Voice("aura-2-viktoria-de") as voice,
        deepgram.Transcriber(language="de") as transcriber,
    ):
        spoken = await voice.speak(TEXT)
        heard = await transcriber.listen(spoken)

    print(f"spoken:      {TEXT!r}")
    print(f"transcribed: {heard.text!r}")

    if PHRASE.lower() not in heard.text.lower():
        raise SystemExit(f"round trip failed: {PHRASE!r} not found in transcript")
    print("round trip ok")


if __name__ == "__main__":
    asyncio.run(main())
