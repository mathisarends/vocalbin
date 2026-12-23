import asyncio
import wave
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path

import pytest

from vocalbin import (
    Audio,
    AudioFormat,
    Container,
    Encoding,
    LiveAudio,
    Speech,
    Transcript,
    Transcription,
    events,
)
from vocalbin.streams import RecordingTranscription
from vocalbin.tasks import forward_audio

PCM = AudioFormat(Encoding.PCM_S16LE, 24_000)


async def chunks() -> AsyncGenerator[bytes]:
    yield b"\x00\x01"
    yield b"\x02\x03"


async def two_turns(closed: list[bool]) -> AsyncGenerator[events.Event]:
    try:
        yield events.TurnStart()
        yield events.TurnEnd(transcript="light on")
        yield events.TurnEnd(transcript="light off")
    finally:
        closed.append(True)


async def silence() -> AsyncGenerator[events.Event]:
    yield events.Connected()


async def test_awaiting_speech_returns_the_complete_audio() -> None:
    assert await Speech(chunks(), PCM) == Audio(b"\x00\x01\x02\x03", PCM)


async def test_iterating_speech_yields_audio_as_it_arrives() -> None:
    async with Speech(chunks(), PCM) as speech:
        assert speech.format == PCM
        assert [chunk async for chunk in speech] == [b"\x00\x01", b"\x02\x03"]


async def test_speech_can_be_gathered() -> None:
    first, second = await asyncio.gather(Speech(chunks(), PCM), Speech(chunks(), PCM))
    assert first == second


async def test_awaiting_live_transcription_returns_the_first_turn_and_closes() -> None:
    closed: list[bool] = []
    transcript = await Transcription(two_turns(closed))
    assert transcript.text == "light on"
    assert transcript.raw == {
        "type": "turn.end",
        "transcript": "light on",
        "request_id": None,
    }
    assert closed == [True]


async def test_awaiting_live_transcription_without_a_turn_returns_empty_text() -> None:
    assert await Transcription(silence()) == Transcript(text="", raw="")


async def test_awaiting_a_recording_keeps_the_raw_payload() -> None:
    result = Transcript(text="hello", raw={"text": "hello"})

    async def request() -> Transcript:
        return result

    assert await RecordingTranscription(request) is result


async def test_iterating_a_recording_yields_a_single_turn() -> None:
    async def request() -> Transcript:
        return Transcript(text="hello", raw="hello")

    async with RecordingTranscription(request) as turns:
        assert [event async for event in turns] == [events.TurnEnd(transcript="hello")]


def test_live_audio_carries_its_format() -> None:
    call = LiveAudio(chunks(), sample_rate=8_000, encoding=Encoding.MULAW)
    assert call.format == AudioFormat(Encoding.MULAW, 8_000)


def test_live_audio_rejects_an_impossible_sample_rate() -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        LiveAudio(chunks(), sample_rate=0)


def test_saving_pcm_as_wav_adds_the_header(tmp_path: Path) -> None:
    path = tmp_path / "hello.wav"
    Audio(b"\x00\x01\x02\x03", PCM).save(path)
    with wave.open(str(path), "rb") as file:
        assert file.getframerate() == 24_000
        assert file.getsampwidth() == 2
        assert file.getnchannels() == 1
        assert file.readframes(2) == b"\x00\x01\x02\x03"


@pytest.mark.parametrize(
    ("name", "audio_format"),
    [
        ("a.mp3", AudioFormat(Encoding.MP3)),
        ("a.ogg", AudioFormat(Encoding.OPUS, container=Container.OGG)),
        ("a.pcm", PCM),
        ("a.WAV", AudioFormat(Encoding.PCM_S16LE, 24_000, container=Container.WAV)),
    ],
)
def test_saving_audio_in_its_own_format_keeps_the_bytes(
    tmp_path: Path, name: str, audio_format: AudioFormat
) -> None:
    Audio(b"data", audio_format).save(str(tmp_path / name))
    assert (tmp_path / name).read_bytes() == b"data"


@pytest.mark.parametrize(
    ("name", "audio_format"),
    [
        ("a.mp3", PCM),
        ("a.unknown", PCM),
        ("a.wav", AudioFormat(Encoding.MP3)),
        ("a.wav", AudioFormat(Encoding.PCM_S16LE)),
        ("a.pcm", AudioFormat(Encoding.MP3)),
    ],
)
def test_saving_audio_under_a_wrong_suffix_writes_nothing(
    tmp_path: Path, name: str, audio_format: AudioFormat
) -> None:
    with pytest.raises(ValueError):
        Audio(b"data", audio_format).save(tmp_path / name)
    assert not (tmp_path / name).exists()


async def test_a_cancelled_recording_has_no_transcript() -> None:
    async def request() -> Transcript:
        raise AssertionError("A cancelled transcription sends no request.")

    transcription = RecordingTranscription(request)
    transcription.cancel()
    with pytest.raises(RuntimeError, match="cancelled before it finished"):
        await transcription


async def test_live_audio_forwards_any_async_iterable() -> None:
    class Call:
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"one"
            yield b""
            yield b"two"

    sent: list[bytes] = []

    async def send(chunk: bytes) -> None:
        sent.append(chunk)

    await forward_audio(LiveAudio(Call(), sample_rate=8_000), send)
    assert sent == [b"one", b"two"]
