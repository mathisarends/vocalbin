import asyncio

from dotenv import load_dotenv

from vocalbin.elevenlabs import Client

load_dotenv()


async def main() -> None:
    async with Client() as client:
        speech = await client.tts(voice_id="JBFqnCBsd6RMkjVDRZzb").generate(
            "Hallo von vocalbin!"
        )
        transcript = await client.stt().transcribe(speech.data, filename="speech.mp3")
    print(transcript.text)


if __name__ == "__main__":
    asyncio.run(main())
