"""Run with:

uv run --extra deepgram python -m examples.applications.01_provider_independent
"""

import asyncio

from dotenv import load_dotenv

from vocalbin import Recording, Transcriber, Voice, deepgram, openai

load_dotenv()


async def echo(voice: Voice, transcriber: Transcriber[Recording], text: str) -> str:
    return (await transcriber.listen(await voice.speak(text))).text


async def main() -> None:
    async with (
        deepgram.Voice() as voice,
        deepgram.Transcriber() as nova,
        openai.Transcriber() as gpt,
    ):
        for transcriber in (nova, gpt):
            print(await echo(voice, transcriber, "Providers can be mixed freely."))


if __name__ == "__main__":
    asyncio.run(main())
