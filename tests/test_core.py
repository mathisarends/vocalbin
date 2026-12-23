from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

import vocalbin
from vocalbin import (
    Audio,
    AudioFormat,
    Container,
    Encoding,
    ProviderError,
    SpeechToTextError,
    TextToSpeechError,
    Transcript,
    VocalbinError,
    events,
)
from vocalbin.handles import OptionsHandle
from vocalbin.options import change


@pytest.mark.parametrize(
    ("audio_format", "content_type"),
    [
        (AudioFormat(Encoding.PCM_S16LE, 24000), "audio/pcm"),
        (AudioFormat(Encoding.MULAW, 8000), "audio/basic"),
        (AudioFormat(Encoding.MP3), "audio/mpeg"),
        (AudioFormat(Encoding.PCM_S16LE, 24000, container=Container.WAV), "audio/wav"),
        (AudioFormat(Encoding.OPUS, 48000, container="ogg"), "audio/ogg"),
        (AudioFormat("speex"), "application/octet-stream"),
        (AudioFormat("opus", container="webm"), "application/octet-stream"),
    ],
)
def test_audio_format_derives_the_content_type(
    audio_format: AudioFormat, content_type: str
) -> None:
    assert audio_format.content_type == content_type


def test_audio_carries_its_format_and_hides_bytes_from_repr() -> None:
    audio = Audio(b"\x00\x01", AudioFormat(Encoding.PCM_S16LE, 16000))

    assert audio.content_type == "audio/pcm"
    assert audio.format.channels == 1
    assert "x00" not in repr(audio)


def test_provider_errors_share_one_base_and_keep_provider_details() -> None:
    error = TextToSpeechError(
        "quota exceeded",
        provider="cartesia",
        error_code="quota",
        status_code=429,
        request_id="req-1",
    )

    assert isinstance(error, ProviderError)
    assert isinstance(error, VocalbinError)
    assert issubclass(SpeechToTextError, ProviderError)
    assert str(error) == "quota exceeded"
    assert (error.provider, error.error_code) == ("cartesia", "quota")
    assert (error.status_code, error.request_id) == (429, "req-1")


def test_turn_events_match_by_shared_base_class() -> None:
    class ProviderTurnEnd(events.TurnEnd):
        confidence: float

    event: events.Event = ProviderTurnEnd(transcript="hello", confidence=0.9)

    match event:
        case events.TurnEnd(transcript=transcript):
            matched = transcript
        case _:
            matched = None

    assert matched == "hello"
    assert events.TurnStart().transcript == ""
    assert events.Connected(request_id="r").type == "connected"
    assert isinstance(events.TurnUpdate(), events.TurnEvent)
    assert events.TurnEagerEnd().type == "turn.eager_end"
    assert events.TurnResume().type == "turn.resume"


def test_transcript_keeps_the_raw_payload() -> None:
    assert Transcript(text="hi", raw={"text": "hi"}).raw == {"text": "hi"}
    assert Transcript(text="hi", raw="hi").raw == "hi"


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    voice: str = "default-voice"
    speed: float | None = None


class _Handle(OptionsHandle[str, _Config]):
    def __init__(self, client: str, **options: object) -> None:
        super().__init__(client, _Config, options)


def test_options_handle_inherits_only_explicit_options() -> None:
    handle = _Handle("client", voice="cedar", speed=1.2)

    assert handle.options == _Config(voice="cedar", speed=1.2)
    assert handle._resolve({}) == handle.options
    assert handle._resolve({"speed": None}) == _Config(voice="cedar")
    assert handle._resolve({"voice": "ash"}) == _Config(voice="ash", speed=1.2)


def test_options_handle_derives_an_independent_handle() -> None:
    handle = _Handle("client", voice="cedar")

    derived = handle._derive({"speed": 0.9})

    assert derived is not handle
    assert derived._client == "client"
    assert derived.options == _Config(voice="cedar", speed=0.9)
    assert handle.options == _Config(voice="cedar")


def test_options_handle_validates_up_front() -> None:
    with pytest.raises(ValidationError, match="unknown"):
        _Handle("client", unknown=True)
    with pytest.raises(ValidationError, match="speed"):
        _Handle("client")._resolve({"speed": "fast"})


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    voice: str = "default-voice"
    speed: float | None = None


def test_changing_options_keeps_the_ones_chosen_before() -> None:
    chosen = Config(voice="cedar", speed=1.2)

    assert change(chosen, {}) == chosen
    assert change(chosen, {"speed": None}) == Config(voice="cedar")
    assert change(chosen, {"voice": "ash"}) == Config(voice="ash", speed=1.2)
    assert chosen == Config(voice="cedar", speed=1.2)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        pytest.param({"unknown": True}, "unknown", id="unknown-option"),
        pytest.param({"speed": "fast"}, "speed", id="invalid-value"),
    ],
)
def test_changed_options_are_validated(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        change(Config(), changes)


def test_root_api_does_not_flatten_provider_namespaces() -> None:
    assert not hasattr(vocalbin, "Translator")
    assert not hasattr(vocalbin, "Client")
