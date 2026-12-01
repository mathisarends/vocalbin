"""Runnable speech-to-text examples covering every model and response format.

Run with a valid OPENAI_API_KEY:

    uv run python examples/openai/speech_to_text.py

The examples need an audio file. If examples/output/sample.wav does not exist,
it is generated once via text-to-speech so every example below is self-contained.
"""

import asyncio
from pathlib import Path

from dotenv import load_dotenv

from vocalbin.openai import (
    Client,
    SpeechToText,
    SpeechToTextFormat,
    SpeechToTextModel,
    TextToSpeechFormat,
    TimestampGranularity,
)

load_dotenv()

OUTPUT_DIR = Path(__file__).parent.parent / "output"
SAMPLE = OUTPUT_DIR / "sample.wav"
SAMPLE_TEXT = "Guten Morgen, dies ist ein Test der Transkription mit vocalbin."


async def from_path(stt: SpeechToText) -> None:
    """Read audio from a file path (default model gpt-4o-transcribe, json)."""
    transcript = await stt.transcribe(SAMPLE, language="de")
    print(f"from_path: {transcript.text!r}")


async def from_bytes(stt: SpeechToText) -> None:
    """Read audio from raw bytes; `filename` only sets the multipart name."""
    transcript = await stt.transcribe(
        SAMPLE.read_bytes(), filename="sample.wav", language="de"
    )
    print(f"from_bytes: {transcript.text!r}")


async def gpt_transcribe_json_with_logprobs(stt: SpeechToText) -> None:
    """gpt-4o-transcribe: json + logprobs, plus prompt/temperature hints."""
    transcript = await stt.transcribe(
        SAMPLE,
        model=SpeechToTextModel.GPT_4O_TRANSCRIBE,
        response_format=SpeechToTextFormat.JSON,
        language="de",
        prompt="vocalbin, Transkription",
        temperature=0.0,
        include=["logprobs"],
    )
    print(f"gpt json+logprobs: {transcript.text!r}")


async def gpt_mini_text(stt: SpeechToText) -> None:
    """gpt-4o-mini-transcribe: text format returns the transcript as a plain string."""
    transcript = await stt.transcribe(
        SAMPLE,
        model=SpeechToTextModel.GPT_4O_MINI_TRANSCRIBE,
        response_format=SpeechToTextFormat.TEXT,
    )
    print(f"gpt-mini text: raw is str -> {isinstance(transcript.raw, str)}")


async def diarized(stt: SpeechToText) -> None:
    """gpt-4o-transcribe-diarize: diarized_json adds per-speaker segments in `raw`."""
    transcript = await stt.transcribe(
        SAMPLE,
        model=SpeechToTextModel.GPT_4O_TRANSCRIBE_DIARIZE,
        response_format=SpeechToTextFormat.DIARIZED_JSON,
        language="de",
    )
    print(f"diarized: {transcript.text!r}")


async def whisper_verbose_json_with_timestamps(stt: SpeechToText) -> None:
    """Use whisper-1 verbose_json for word and segment timestamps."""
    transcript = await stt.transcribe(
        SAMPLE,
        model=SpeechToTextModel.WHISPER_1,
        response_format=SpeechToTextFormat.VERBOSE_JSON,
        timestamp_granularities=[
            TimestampGranularity.WORD,
            TimestampGranularity.SEGMENT,
        ],
    )
    print(f"whisper verbose_json: {transcript.text!r}")


async def whisper_subtitle_formats(stt: SpeechToText) -> None:
    """whisper-1 additionally supports subtitle formats; text is the raw srt/vtt."""
    whisper = stt.with_options(model=SpeechToTextModel.WHISPER_1)
    for fmt in (SpeechToTextFormat.SRT, SpeechToTextFormat.VTT):
        transcript = await whisper.transcribe(SAMPLE, response_format=fmt)
        (OUTPUT_DIR / f"transcript.{fmt.value}").write_text(
            transcript.text, encoding="utf-8"
        )
        print(f"whisper {fmt.value}: {len(transcript.text)} chars")


async def _ensure_sample(client: Client) -> None:
    if SAMPLE.exists():
        return
    OUTPUT_DIR.mkdir(exist_ok=True)
    audio = await client.tts(response_format=TextToSpeechFormat.WAV).generate(
        SAMPLE_TEXT
    )
    SAMPLE.write_bytes(audio.data)
    print(f"generated sample: {SAMPLE}")


async def main() -> None:
    async with Client() as client:
        await _ensure_sample(client)
        stt = client.stt()
        await from_path(stt)
        await from_bytes(stt)
        await gpt_transcribe_json_with_logprobs(stt)
        await gpt_mini_text(stt)
        await diarized(stt)
        await whisper_verbose_json_with_timestamps(stt)
        await whisper_subtitle_formats(stt)


if __name__ == "__main__":
    asyncio.run(main())
