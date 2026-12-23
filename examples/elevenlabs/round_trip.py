"""Run with: uv run python examples/elevenlabs/round_trip.py"""

import asyncio

from dotenv import load_dotenv

from vocalbin import elevenlabs

load_dotenv()

VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"


async def main() -> None:
    async with (
        elevenlabs.Voice(VOICE_ID) as voice,
        elevenlabs.Transcriber(language="de") as transcriber,
    ):
        audio = await voice.speak("Hallo von vocalbin!")
        print((await transcriber.listen(audio)).text)


if __name__ == "__main__":
    asyncio.run(main())
