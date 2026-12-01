from collections.abc import AsyncIterable, AsyncIterator
from contextlib import aclosing
from typing import assert_type

from vocalbin import (
    AsyncClosable,
    Audio,
    AudioFormat,
    Connectable,
    SpeechStream,
    SpeechToText,
    TextToSpeech,
    Transcript,
    cartesia,
    deepgram,
    openai,
    piper,
)
from vocalbin._legacy import (
    IncrementalTextToSpeech,
    StreamingSpeechToText,
    StreamingTextToSpeech,
)
from vocalbin.openai import realtime


async def speech_calls(
    cartesia_tts: cartesia.TextToSpeech,
    deepgram_stt: deepgram.SpeechToText,
    openai_tts: openai.TextToSpeech,
    piper_tts: piper.TextToSpeech,
    text: AsyncIterable[str],
) -> None:
    assert_type(
        await cartesia_tts.generate("Hallo", speed=1.1), cartesia.TextToSpeechResponse
    )
    async for chunk in cartesia_tts.stream("Hallo", speed=1.1):
        assert_type(chunk, bytes)
    async for chunk in cartesia_tts.stream_incremental(text, speed=1.1):
        assert_type(chunk, bytes)
    assert_type(await deepgram_stt.transcribe(b"audio"), deepgram.SpeechToTextResponse)
    assert_type(await openai_tts.generate("Hallo", instructions=None), Audio)
    assert_type(openai_tts.with_options(speed=1.1), openai.TextToSpeech)
    async with openai_tts.stream("Hallo", voice="cedar") as speech:
        assert_type(speech, SpeechStream)
        assert_type(speech.format, AudioFormat)
        async for chunk in speech:
            assert_type(chunk, bytes)
        assert_type(await speech.read(), Audio)
    assert_type(await piper_tts.generate("Hallo"), piper.TextToSpeechResponse)


async def openai_client_calls(client: openai.Client) -> None:
    assert_type(client.tts(voice="cedar", speed=1.1), openai.TextToSpeech)
    stt = client.stt(language="de")
    assert_type(stt, openai.SpeechToText)
    assert_type(await stt.transcribe(b"audio", prompt="names"), Transcript)
    closable: AsyncClosable = client
    assert_type(closable, AsyncClosable)


async def provider_neutral_calls(tts: TextToSpeech, stt: SpeechToText) -> None:
    assert_type(await tts.generate("Hallo"), Audio)
    assert_type(tts.stream("Hallo"), SpeechStream)
    assert_type(await stt.transcribe(b"audio"), Transcript)


def openai_handles_are_ports(
    tts: openai.TextToSpeech, stt: openai.SpeechToText
) -> tuple[TextToSpeech, SpeechToText]:
    return tts, stt


def realtime_calls(transcriber: realtime.Transcriber) -> None:
    assert_type(transcriber.stream(), AsyncIterator[realtime.events.TranscriptionEvent])


async def capability_calls(
    tts: IncrementalTextToSpeech[cartesia.TextToSpeechConfig, bytes],
    owned: AsyncClosable,
    text: AsyncIterable[str],
) -> None:
    async for chunk in tts.stream_incremental(text):
        assert_type(chunk, bytes)
    async with owned:
        await owned.aclose()


def provider_capabilities(tts: cartesia.TextToSpeech) -> None:
    incremental: IncrementalTextToSpeech[cartesia.TextToSpeechConfig, bytes] = tts
    closable: AsyncClosable = tts
    assert_type(
        incremental, IncrementalTextToSpeech[cartesia.TextToSpeechConfig, bytes]
    )
    assert_type(closable, AsyncClosable)


def microphone_calls() -> None:
    microphone = realtime.MicrophoneInput(chunk_duration_ms=40)
    assert_type(microphone.chunk_size, int)
    assert_type(microphone.chunk_duration_ms, float)


async def preconnect(tts: Connectable) -> None:
    await tts.connect()


def cartesia_preconnect(tts: cartesia.TextToSpeech) -> Connectable:
    return tts


def deepgram_preconnect(tts: deepgram.TextToSpeech) -> Connectable:
    return tts


async def deepgram_flush_calls(
    tts: deepgram.TextToSpeech, text: AsyncIterable[str]
) -> None:
    mode: deepgram.FlushMode = "first_chunk"
    async for chunk in tts.stream_incremental(text, flush_on=mode):
        assert_type(chunk, bytes)
    async for chunk in tts.stream(
        "Hello", config=deepgram.TextToSpeechConfig(), flush_on="end"
    ):
        assert_type(chunk, bytes)


async def close_port_streams(
    tts: StreamingTextToSpeech[object, bytes],
    incremental: IncrementalTextToSpeech[object, bytes],
    stt: StreamingSpeechToText[object, str],
    text: AsyncIterable[str],
    audio: AsyncIterable[bytes],
) -> None:
    async with (
        aclosing(tts.stream("hello")),
        aclosing(incremental.stream_incremental(text)),
        aclosing(stt.stream(audio)),
    ):
        pass
