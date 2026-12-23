from typing import Any

import pytest
from pydantic import ValidationError

from vocalbin import AudioFormat, Container, Encoding
from vocalbin.deepgram import VoiceConfig

WAV = Container.WAV
OGG = Container.OGG


@pytest.mark.parametrize(
    ("requested", "resolved", "params"),
    [
        pytest.param(
            AudioFormat(Encoding.PCM_S16LE),
            AudioFormat(Encoding.PCM_S16LE, 24000),
            {"encoding": "linear16", "sample_rate": 24000, "container": "none"},
            id="pcm",
        ),
        pytest.param(
            AudioFormat(Encoding.MULAW, container=WAV),
            AudioFormat(Encoding.MULAW, 8000, container=WAV),
            {"encoding": "mulaw", "sample_rate": 8000, "container": "wav"},
            id="mulaw-wav",
        ),
        pytest.param(
            AudioFormat(Encoding.ALAW, 16000),
            AudioFormat(Encoding.ALAW, 16000),
            {"encoding": "alaw", "sample_rate": 16000, "container": "none"},
            id="alaw",
        ),
        pytest.param(
            AudioFormat(Encoding.FLAC),
            AudioFormat(Encoding.FLAC, 48000),
            {"encoding": "flac", "sample_rate": 48000},
            id="flac",
        ),
        pytest.param(
            AudioFormat(Encoding.MP3, bit_rate=32000),
            AudioFormat(Encoding.MP3, 22050, bit_rate=32000),
            {"encoding": "mp3", "bit_rate": 32000},
            id="mp3",
        ),
        pytest.param(
            AudioFormat(Encoding.AAC, 22050),
            AudioFormat(Encoding.AAC, 22050),
            {"encoding": "aac"},
            id="aac",
        ),
        pytest.param(
            AudioFormat(Encoding.OPUS, bit_rate=650000),
            AudioFormat(Encoding.OPUS, 48000, container=OGG, bit_rate=650000),
            {"encoding": "opus", "container": "ogg", "bit_rate": 650000},
            id="opus",
        ),
    ],
)
def test_formats_resolve_to_what_deepgram_sends(
    requested: AudioFormat, resolved: AudioFormat, params: dict[str, Any]
) -> None:
    config = VoiceConfig(format=requested)

    assert config.format == resolved
    assert config.request_params() == {"model": "aura-2-thalia-en", **params}


@pytest.mark.parametrize(
    ("format", "message"),
    [
        pytest.param(AudioFormat("speex"), "Deepgram speaks pcm_s16le", id="encoding"),
        pytest.param(AudioFormat(Encoding.PCM_S16LE, 44100), "linear16 at", id="pcm"),
        pytest.param(AudioFormat(Encoding.MP3, 24000), "mp3 at", id="mp3-rate"),
        pytest.param(AudioFormat(Encoding.MULAW, 24000), "mulaw at", id="mulaw-rate"),
        pytest.param(
            AudioFormat(Encoding.MP3, container=WAV), "not wrap mp3", id="mp3-wav"
        ),
        pytest.param(
            AudioFormat(Encoding.PCM_S16LE, container=OGG), "not wrap", id="pcm-ogg"
        ),
        pytest.param(
            AudioFormat(Encoding.PCM_S16LE, bit_rate=48000), "bit_rate", id="pcm-bits"
        ),
        pytest.param(
            AudioFormat(Encoding.MP3, bit_rate=64000), "bit_rate", id="mp3-bits"
        ),
        pytest.param(
            AudioFormat(Encoding.OPUS, bit_rate=3000), "bit_rate", id="opus-bits"
        ),
        pytest.param(
            AudioFormat(Encoding.AAC, bit_rate=192001), "bit_rate", id="aac-bits"
        ),
        pytest.param(
            AudioFormat(Encoding.PCM_S16LE, channels=2), "mono only", id="stereo"
        ),
    ],
)
def test_formats_deepgram_does_not_speak_are_rejected(
    format: AudioFormat, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        VoiceConfig(format=format)


def test_flux_voices_add_a_sample_rate_and_their_own_options() -> None:
    config = VoiceConfig(
        voice="flux-haley-en",
        format=AudioFormat(Encoding.PCM_S16LE, 44100),
        speed=1.15,
        expressivity=0,
        normalize_volume=False,
    )

    assert config.socket_params() == {
        "model": "flux-haley-en",
        "encoding": "linear16",
        "sample_rate": "44100",
        "speed": 1.15,
        "expressivity": 0,
        "normalize_volume": "false",
    }
    assert config.request_params()["normalize_volume"] is False


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"speed": 0.9}, id="speed"),
        pytest.param({"expressivity": 0}, id="expressivity"),
        pytest.param({"normalize_volume": False}, id="normalize-volume"),
    ],
)
def test_flux_options_require_a_flux_voice(options: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="require a Flux voice"):
        VoiceConfig(**options)


def test_the_configuration_is_immutable() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        VoiceConfig().speed = 1.0  # type: ignore[misc]  # -- The test assigns to a frozen field.
