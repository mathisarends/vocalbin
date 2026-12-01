import asyncio

from vocalbin.elevenlabs import SpeechToText, TextToSpeech, TextToSpeechConfig


async def main() -> None:
    config = TextToSpeechConfig(voice_id="JBFqnCBsd6RMkjVDRZzb")
    async with TextToSpeech(config=config) as tts:
        speech = await tts.generate("Hallo von vocalbin!")
    async with SpeechToText() as stt:
        transcript = await stt.transcribe(speech.audio, filename="speech.mp3")
    print(transcript.text)


if __name__ == "__main__":
    asyncio.run(main())
