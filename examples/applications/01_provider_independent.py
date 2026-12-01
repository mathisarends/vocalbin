"""Run with:

uv run --extra deepgram python -m examples.applications.01_provider_independent
"""

import asyncio

from dotenv import load_dotenv

from vocalbin import SpeechToText, TextToSpeech, deepgram, openai

load_dotenv()


async def echo(tts: TextToSpeech, stt: SpeechToText, text: str) -> str:
    audio = await tts.generate(text)
    return (await stt.transcribe(audio.data)).text


async def main() -> None:
    async with openai.Client() as openai_client, deepgram.Client() as deepgram_client:
        # OpenAI's default upload name is a WAV file, so let it speak WAV as well.
        openai_tts = openai_client.tts(response_format=openai.TextToSpeechFormat.WAV)
        for tts, stt in (
            (openai_tts, deepgram_client.stt()),
            (deepgram_client.tts(), openai_client.stt()),
        ):
            print(await echo(tts, stt, "Providers can be mixed freely."))


if __name__ == "__main__":
    asyncio.run(main())
