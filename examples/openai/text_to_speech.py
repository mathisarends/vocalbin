"""Runnable text-to-speech examples covering every model, voice and format.

Run with a valid OPENAI_API_KEY:

    uv run python examples/openai/text_to_speech.py

Generated audio is written to examples/output/.
"""

import asyncio
from pathlib import Path

from dotenv import load_dotenv

from vocalbin.openai import (
    Client,
    TextToSpeech,
    TextToSpeechFormat,
    TextToSpeechModel,
    TextToSpeechVoice,
)

load_dotenv()

OUTPUT_DIR = Path(__file__).parent.parent / "output"

# tts-1 and tts-1-hd only accept these voices and do not accept `instructions`.
LEGACY_VOICES = [
    TextToSpeechVoice.ALLOY,
    TextToSpeechVoice.ASH,
    TextToSpeechVoice.CORAL,
    TextToSpeechVoice.ECHO,
    TextToSpeechVoice.FABLE,
    TextToSpeechVoice.NOVA,
    TextToSpeechVoice.ONYX,
    TextToSpeechVoice.SAGE,
    TextToSpeechVoice.SHIMMER,
]


async def basic(tts: TextToSpeech) -> None:
    """Defaults: gpt-4o-mini-tts, voice 'marin', mp3."""
    audio = await tts.generate("Hallo aus vocalbin!")
    _save(audio.data, "basic.mp3")
    print(f"basic: {len(audio.data)} bytes, {audio.content_type}")


async def with_instructions_and_speed(tts: TextToSpeech) -> None:
    """A derived handle keeps its options for every later call."""
    calm = tts.with_options(
        voice=TextToSpeechVoice.CEDAR,
        instructions="Sprich ruhig, warm und mit leichter Betonung.",
        speed=0.9,
    )
    audio = await calm.generate(
        "Diese Stimme klingt ruhig, freundlich und ein wenig langsamer."
    )
    _save(audio.data, "instructions_speed.mp3")
    print(f"instructions+speed: {len(audio.data)} bytes")


async def every_format(tts: TextToSpeech) -> None:
    """gpt-4o-mini-tts can emit every supported container/codec."""
    for fmt in TextToSpeechFormat:
        audio = await tts.generate(
            f"Dies ist das Format {fmt.value}.", response_format=fmt
        )
        _save(audio.data, f"format_{fmt.value}.{fmt.value}")
        print(f"format {fmt.value}: {audio.format}")


async def every_voice(tts: TextToSpeech) -> None:
    """gpt-4o-mini-tts accepts every voice in the enum."""
    for voice in TextToSpeechVoice:
        audio = await tts.generate(f"Das ist die Stimme {voice.value}.", voice=voice)
        _save(audio.data, f"voice_{voice.value}.mp3")
        print(f"voice {voice.value}: {len(audio.data)} bytes")


async def legacy_models(tts: TextToSpeech) -> None:
    """tts-1 and tts-1-hd: legacy voices only, no instructions, speed allowed."""
    for model in (TextToSpeechModel.TTS_1, TextToSpeechModel.TTS_1_HD):
        audio = await tts.generate(
            "Dies ist ein Legacy-Text-to-Speech-Modell.",
            model=model,
            voice=LEGACY_VOICES[0],
            speed=1.1,
        )
        _save(audio.data, f"legacy_{model.value}.mp3")
        print(f"legacy {model.value}: {len(audio.data)} bytes")


async def streaming(tts: TextToSpeech) -> None:
    """Raw PCM arrives chunk by chunk; the stream describes its own format."""
    async with tts.stream(
        "Dieser Text wird gestreamt.", response_format=TextToSpeechFormat.PCM
    ) as speech:
        size = 0
        async for chunk in speech:
            size += len(chunk)
    print(f"streaming: {size} bytes of {speech.format}")


def _save(audio: bytes, name: str) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / name).write_bytes(audio)


async def main() -> None:
    async with Client() as client:
        tts = client.tts()
        await basic(tts)
        await with_instructions_and_speed(tts)
        await every_format(tts)
        await every_voice(tts)
        await legacy_models(tts)
        await streaming(tts)


if __name__ == "__main__":
    asyncio.run(main())
