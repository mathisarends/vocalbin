import pytest
from pydantic import ValidationError

from vocalbin.cartesia import (
    AudioEncoding,
    Mp3OutputFormat,
    RawOutputFormat,
    TextToSpeechConfig,
    Voice,
    WavOutputFormat,
)


def test_cartesia_config_defaults_and_serialization() -> None:
    config = TextToSpeechConfig(voice_id="voice-id")

    assert config.request_params() == {
        "model_id": "sonic-3.5",
        "voice": {"mode": "id", "id": "voice-id"},
        "output_format": {
            "container": "raw",
            "encoding": "pcm_s16le",
            "sample_rate": 24000,
        },
    }


def test_cartesia_config_accepts_generated_voice() -> None:
    voice = next(iter(Voice))
    config = TextToSpeechConfig(voice_id=voice)

    assert config.voice_id == voice
    assert config.request_params()["voice"] == {"mode": "id", "id": voice.value}


def test_cartesia_config_forwards_unknown_model_ids() -> None:
    config = TextToSpeechConfig(
        voice_id="voice-id",
        model="sonic-future",
    )

    assert config.model == "sonic-future"
    assert config.request_params()["model_id"] == "sonic-future"


def test_cartesia_config_serializes_optional_parameters() -> None:
    config = TextToSpeechConfig(
        voice_id="voice-id",
        output_format=WavOutputFormat(
            encoding=AudioEncoding.PCM_F32LE,
            sample_rate=48000,
        ),
        language=" DE ",
        emotion="happy",
        speed=1.2,
        volume=0.8,
        pronunciation_dict_id="dictionary-id",
        max_buffer_delay_ms=50,
        timeout_seconds=3,
    )

    assert config.language == "de"
    assert config.request_params() == {
        "voice": {"mode": "id", "id": "voice-id"},
        "model_id": "sonic-3.5",
        "output_format": {
            "container": "wav",
            "encoding": "pcm_f32le",
            "sample_rate": 48000,
        },
        "language": "de",
        "generation_config": {
            "emotion": "happy",
            "speed": 1.2,
            "volume": 0.8,
        },
        "pronunciation_dict_id": "dictionary-id",
    }


def test_cartesia_output_formats_have_typed_defaults() -> None:
    assert RawOutputFormat().container == "raw"
    assert WavOutputFormat().sample_rate == 44100
    assert Mp3OutputFormat().bit_rate == 128000


def test_cartesia_config_rejects_blank_emotion() -> None:
    with pytest.raises(ValidationError, match="emotion must not be blank"):
        TextToSpeechConfig(voice_id="voice-id", emotion="  ")


@pytest.mark.parametrize("field", ["voice_id", "pronunciation_dict_id"])
def test_cartesia_identifiers_reject_blank_values(field: str) -> None:
    values = {"voice_id": "voice-id", field: " "}

    with pytest.raises(ValidationError, match="identifier must not be blank"):
        TextToSpeechConfig(**values)


@pytest.mark.parametrize("language", ["", "eng", "d1", "dÃ©"])
def test_cartesia_language_rejects_non_iso_639_1_values(language: str) -> None:
    with pytest.raises(ValidationError, match="language must be an ISO-639-1 code"):
        TextToSpeechConfig(voice_id="voice-id", language=language)


def test_cartesia_optional_values_accept_none() -> None:
    config = TextToSpeechConfig(
        voice_id="voice-id",
        language=None,
        pronunciation_dict_id=None,
        emotion=None,
    )

    assert config.language is None
    assert "generation_config" not in config.request_params()


@pytest.mark.parametrize(
    "values",
    [
        pytest.param({"speed": 0.59}, id="slow-speed"),
        pytest.param({"volume": 2.01}, id="loud-volume"),
        pytest.param({"generation_config": {"speed": 1.0}}, id="wire-field"),
        pytest.param({"max_buffer_delay_ms": -1}, id="negative-delay"),
        pytest.param({"timeout_seconds": 0}, id="zero-timeout"),
        pytest.param({"unknown": True}, id="unknown-field"),
    ],
)
def test_cartesia_config_rejects_invalid_values(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        TextToSpeechConfig(voice_id="voice-id", **values)


def test_cartesia_output_format_is_discriminated_and_validated() -> None:
    config = TextToSpeechConfig.model_validate(
        {
            "voice_id": "voice-id",
            "output_format": {
                "container": "mp3",
                "sample_rate": 24000,
                "bit_rate": 64000,
            },
        }
    )

    assert isinstance(config.output_format, Mp3OutputFormat)
    with pytest.raises(ValidationError):
        RawOutputFormat(sample_rate=12345)


def test_cartesia_config_is_immutable() -> None:
    config = TextToSpeechConfig(voice_id="voice-id")

    with pytest.raises(ValidationError, match="frozen"):
        config.speed = 1.2  # type: ignore[misc]  # -- The test assigns to a frozen field.
