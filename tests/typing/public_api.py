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
    piper_tts: piper.TextToSpeech,
) -> None:
    assert_type(await piper_tts.generate("Hallo", speaker_id=None), Audio)
    assert_type(piper_tts.stream("Hallo", max_buffer_chunks=4), SpeechStream)


async def provider_neutral_calls(tts: TextToSpeech, stt: SpeechToText) -> None:
    assert_type(await tts.generate("Hallo"), Audio)
    assert_type(tts.stream("Hallo"), SpeechStream)
    assert_type(await stt.transcribe(b"audio"), Transcript)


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


def piper_client_calls(client: piper.Client) -> tuple[TextToSpeech, Connectable]:
    tts = client.tts(speaker_id=1)
    assert_type(tts, piper.TextToSpeech)
    assert_type(tts.with_options(length_scale=1.1), piper.TextToSpeech)
    assert_type(client.audio_format, AudioFormat)
    return tts, client


async def preconnect(tts: Connectable) -> None:
    await tts.connect()


async def openai_calls(recording: Audio) -> None:
    transcriber = openai.Transcriber(
        language="de", turn_detection=openai.SemanticVad(eagerness="low")
    )
    assert_type(transcriber.with_options(prompt="Names"), openai.Transcriber)
    turns = transcriber.listen(LiveAudio(silence(), sample_rate=16_000))
    assert_type(turns, openai.LiveTranscription)
    await turns.end_turn()
    assert_type(transcriber.listen(recording), Transcription)
    await recording_calls(transcriber)
    await live_calls(transcriber)


async def cartesia_calls(text: AsyncIterable[str]) -> None:
    voice = cartesia.Voice(cartesia.VoiceId.SKYLAR_FRIENDLY_GUIDE, speed=1.1)
    assert_type(voice.with_options(language="de"), cartesia.Voice)
    assert_type(voice.options, cartesia.VoiceConfig)
    transcriber = cartesia.Transcriber(
        keyterms=["vocalbin"],
        turn_detection=cartesia.TurnDetection(turn_end_threshold=0.3),
    )
    assert_type(transcriber.with_options(model="ink-2"), cartesia.Transcriber)
    await voice_calls(voice, text)
    await live_calls(transcriber)
    await recording_calls(transcriber)  # type: ignore[arg-type]  # -- Cartesia is live only


async def deepgram_calls(text: AsyncIterable[str]) -> None:
    voice = deepgram.Voice("aura-2-luna-en")
    assert_type(voice.with_options("flux-alexis-en", speed=1.1), deepgram.Voice)
    assert_type(voice.options, deepgram.VoiceConfig)
    transcriber = deepgram.Transcriber(language="de", keyterms=["vocalbin"])
    transcript = await transcriber.listen(Path("call.mp3"))
    assert_type(transcript, deepgram.Transcript)
    turns = transcriber.listen(LiveAudio(silence(), sample_rate=16_000))
    assert_type(turns, Transcription)
    await voice_calls(voice, text)
    await recording_calls(transcriber)
    await live_calls(transcriber)
