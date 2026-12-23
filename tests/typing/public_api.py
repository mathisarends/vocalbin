from collections.abc import AsyncIterable, AsyncIterator
from pathlib import Path
from typing import assert_type

import vocalbin
from vocalbin import (
    AsyncClosable,
    Audio,
    AudioFormat,
    Connectable,
    LiveAudio,
    Recording,
    Speech,
    SpeechSession,
    SpeechStream,
    SpeechToText,
    Stream,
    TextToSpeech,
    Transcriber,
    Transcript,
    Transcription,
    Voice,
    cartesia,
    deepgram,
    events,
    openai,
    piper,
)


async def silence() -> AsyncIterator[bytes]:
    yield bytes(640)


async def voice_calls(voice: Voice, text: AsyncIterable[str]) -> None:
    await voice.warm_up()
    assert_type(await voice.speak("Hello"), Audio)
    async with voice, voice.speak(text) as speech:
        assert_type(speech, Speech)
        assert_type(speech.format, AudioFormat)
        async for chunk in speech:
            assert_type(chunk, bytes)


async def recording_calls(transcriber: Transcriber[Recording]) -> None:
    assert_type(await transcriber.listen(Path("call.mp3")), Transcript)
    live = LiveAudio(silence(), sample_rate=16_000)
    transcriber.listen(live)  # type: ignore[arg-type]  # -- must be rejected


async def live_calls(transcriber: Transcriber[LiveAudio]) -> None:
    live = LiveAudio(silence(), sample_rate=16_000)
    async with transcriber.listen(live) as turns:
        assert_type(turns, Transcription)
        async for event in turns:
            assert_type(event, events.Event)
    recording = Path("call.mp3")
    transcriber.listen(recording)  # type: ignore[arg-type]  # -- must be rejected


async def speech_calls(
    cartesia_tts: cartesia.TextToSpeech,
    deepgram_stt: deepgram.SpeechToText,
    openai_tts: openai.TextToSpeech,
    piper_tts: piper.TextToSpeech,
    text: AsyncIterable[str],
) -> None:
    assert_type(await cartesia_tts.generate("Hallo", speed=1.1), Audio)
    async for chunk in cartesia_tts.stream("Hallo", speed=1.1):
        assert_type(chunk, bytes)
    async for chunk in cartesia_tts.stream(text, speed=1.1):
        assert_type(chunk, bytes)
    async with cartesia_tts.session(speed=1.1) as session:
        assert_type(session, SpeechSession)
        await session.send("Hallo")
        await session.flush()
        await session.finish()
        async for chunk in session:
            assert_type(chunk, bytes)
    assert_type(await deepgram_stt.transcribe(b"audio"), deepgram.Transcript)
    assert_type(await openai_tts.generate("Hallo", instructions=None), Audio)
    assert_type(openai_tts.with_options(speed=1.1), openai.TextToSpeech)
    async with openai_tts.stream("Hallo", voice="cedar") as speech:
        assert_type(speech, SpeechStream)
        assert_type(speech.format, AudioFormat)
        async for chunk in speech:
            assert_type(chunk, bytes)
        assert_type(await speech.read(), Audio)
    assert_type(await piper_tts.generate("Hallo", speaker_id=None), Audio)
    assert_type(piper_tts.stream("Hallo", max_buffer_chunks=4), SpeechStream)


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


def realtime_calls(provider: openai.realtime.OpenAIProvider) -> None:
    transcriber = openai.realtime.Transcriber(
        model="gpt-4o-transcribe",
        turn_detection=openai.realtime.SemanticVadConfig(eagerness="low"),
        provider=provider,
    )
    assert_type(
        transcriber.stream(), AsyncIterator[openai.realtime.events.TranscriptionEvent]
    )
    assert_type(transcriber.options, openai.realtime.TranscriptionConfig)
    translator = openai.realtime.Translator(target_language="en", provider=provider)
    assert_type(
        translator.stream(), AsyncIterator[openai.realtime.events.TranslationEvent]
    )
    assert_type(translator.options, openai.realtime.TranslationConfig)


def openai_streaming_stt_calls(audio: AsyncIterable[bytes]) -> None:
    stt = openai.StreamingSpeechToText(sample_rate=16_000, language="de")
    assert_type(stt.listen(audio, prompt="Product names"), Stream[events.Event])
    streaming: vocalbin.StreamingSpeechToText = stt
    assert_type(streaming, vocalbin.StreamingSpeechToText)


async def capability_calls(
    tts: vocalbin.IncrementalTextToSpeech,
    stt: vocalbin.StreamingSpeechToText,
    owned: AsyncClosable,
    text: AsyncIterable[str],
    audio: AsyncIterable[bytes],
) -> None:
    async for chunk in tts.stream(text):
        assert_type(chunk, bytes)
    assert_type(tts.session(), SpeechSession)
    async with stt.listen(audio) as turns:
        assert_type(turns, Stream[events.Event])
        async for event in turns:
            assert_type(event, events.Event)
    async with owned:
        await owned.aclose()


async def cartesia_client_calls(
    client: cartesia.Client, audio: AsyncIterable[bytes]
) -> None:
    tts = client.tts(voice_id=cartesia.Voice.SKYLAR_FRIENDLY_GUIDE, speed=1.1)
    assert_type(tts, cartesia.TextToSpeech)
    assert_type(tts.with_options(language="de"), cartesia.TextToSpeech)
    stt = client.stt(sample_rate=16000)
    assert_type(stt, cartesia.SpeechToText)
    assert_type(stt.listen(audio, keyterms=["vocalbin"]), Stream[events.Event])
    assert_type(stt.options.keyterms, tuple[str, ...] | None)
    assert_type(stt.with_options(keyterms=stt.options.keyterms), cartesia.SpeechToText)
    incremental: vocalbin.IncrementalTextToSpeech = tts
    streaming: vocalbin.StreamingSpeechToText = stt
    closable: AsyncClosable = client
    assert_type(incremental, vocalbin.IncrementalTextToSpeech)
    assert_type(streaming, vocalbin.StreamingSpeechToText)
    assert_type(closable, AsyncClosable)


def piper_client_calls(client: piper.Client) -> tuple[TextToSpeech, Connectable]:
    tts = client.tts(speaker_id=1)
    assert_type(tts, piper.TextToSpeech)
    assert_type(tts.with_options(length_scale=1.1), piper.TextToSpeech)
    assert_type(client.audio_format, AudioFormat)
    return tts, client


def microphone_calls() -> None:
    microphone = openai.realtime.MicrophoneInput(chunk_duration_ms=40)
    assert_type(microphone.chunk_size, int)
    assert_type(microphone.chunk_duration_ms, float)


async def preconnect(tts: Connectable) -> None:
    await tts.connect()


def cartesia_preconnect(
    tts: cartesia.TextToSpeech, client: cartesia.Client
) -> tuple[Connectable, Connectable]:
    return tts, client


def deepgram_preconnect(tts: deepgram.TextToSpeech) -> Connectable:
    return tts


async def deepgram_client_calls(
    client: deepgram.Client, text: AsyncIterable[str], audio: AsyncIterable[bytes]
) -> None:
    tts = client.tts(flush_on=deepgram.FlushMode.CHUNK)
    assert_type(tts, deepgram.TextToSpeech)
    assert_type(tts.with_options(model="aura-2-luna-en"), deepgram.TextToSpeech)
    async for chunk in tts.stream(text, flush_on=deepgram.FlushMode.FIRST_CHUNK):
        assert_type(chunk, bytes)
    assert_type(tts.session(sample_rate=16000), SpeechSession)
    nova = client.stt(language="de")
    assert_type(nova, deepgram.SpeechToText)
    assert_type(await nova.transcribe(b"audio", smart_format=True), deepgram.Transcript)
    flux = client.streaming_stt(eot_threshold=0.8)
    assert_type(flux, deepgram.StreamingSpeechToText)
    assert_type(flux.listen(audio, keyterms=["vocalbin"]), Stream[events.Event])
    incremental: vocalbin.IncrementalTextToSpeech = tts
    batch: SpeechToText = nova
    streaming: vocalbin.StreamingSpeechToText = flux
    closable: AsyncClosable = client
    assert_type(incremental, vocalbin.IncrementalTextToSpeech)
    assert_type(batch, SpeechToText)
    assert_type(streaming, vocalbin.StreamingSpeechToText)
    assert_type(closable, AsyncClosable)
