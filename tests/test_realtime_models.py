from typing import get_args

import pytest
from pydantic import ValidationError

from vocalbin.openai import realtime
from vocalbin.openai.realtime import (
    SemanticVadConfig,
    ServerVadConfig,
    SessionType,
    TranscriptionConfig,
    TranslationConfig,
    TranslationLanguage,
)


def test_realtime_transcription_config_defaults_and_normalizes_language() -> None:
    config = TranscriptionConfig(language=" de ")

    assert config.model == "gpt-realtime-whisper"
    assert config.language == "de"
    assert config.delay == "medium"
    assert config.noise_reduction == "far_field"
    assert config.turn_detection is None
    assert config.include_logprobs is False
    assert TranscriptionConfig(language=None).language is None
    assert set(get_args(SessionType.__value__)) == {
        "transcription",
        "translation",
    }


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        pytest.param({"language": " "}, "language must not be blank", id="language"),
        pytest.param({"unknown": True}, "Extra inputs", id="unknown-field"),
    ],
)
def test_realtime_transcription_config_rejects_invalid_fields(
    fields: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        TranscriptionConfig.model_validate(fields)


def test_semantic_vad_config_defaults_and_validates_eagerness() -> None:
    config = SemanticVadConfig()

    assert config.type == "semantic_vad"
    assert config.eagerness == "medium"
    assert SemanticVadConfig(eagerness="auto").eagerness == "auto"

    with pytest.raises(ValidationError):
        SemanticVadConfig(eagerness="fast")


@pytest.mark.parametrize("model", ["gpt-realtime-whisper", "gpt-live-transcribe"])
def test_realtime_manual_commit_models_reject_turn_detection(model: str) -> None:
    with pytest.raises(ValidationError, match="does not support turn detection"):
        TranscriptionConfig(model=model, turn_detection=SemanticVadConfig())


def test_realtime_gpt_transcribe_serializes_server_vad_and_prompt() -> None:
    config = TranscriptionConfig(
        model="gpt-transcribe",
        language="de",
        prompt="Spoken commands about Philips Hue.",
        turn_detection=ServerVadConfig(
            threshold=0.4, prefix_padding_ms=200, silence_duration_ms=900
        ),
    )
    message = realtime.messages.RealtimeTranscriptionSessionUpdate.from_config(config)
    audio = message.model_dump(mode="json")["session"]["audio"]["input"]

    assert audio["transcription"] == {
        "model": "gpt-transcribe",
        "language": "de",
        "prompt": "Spoken commands about Philips Hue.",
    }
    assert audio["turn_detection"] == {
        "type": "server_vad",
        "threshold": 0.4,
        "prefix_padding_ms": 200,
        "silence_duration_ms": 900,
    }
    with pytest.raises(ValidationError, match="threshold"):
        ServerVadConfig(threshold=1.1)


def test_realtime_gpt_live_transcribe_serializes_delay_and_hints() -> None:
    config = TranscriptionConfig(
        model="gpt-live-transcribe",
        languages=["de", "en"],
        prompt="A conversation about music.",
        keywords=["Sonos", "Spotify"],
        delay="low",
    )
    message = realtime.messages.RealtimeTranscriptionSessionUpdate.from_config(config)
    audio = message.model_dump(mode="json")["session"]["audio"]["input"]

    assert audio["transcription"] == {
        "model": "gpt-live-transcribe",
        "languages": ["de", "en"],
        "prompt": "A conversation about music.",
        "keywords": ["Sonos", "Spotify"],
        "delay": "low",
    }
    assert audio["turn_detection"] is None


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"model": "gpt-live-transcribe", "language": "de"}, "uses languages"),
        (
            {"model": "gpt-transcribe", "language": "de", "languages": ["de"]},
            "either language or languages",
        ),
        ({"keywords": ["Sonos"]}, "does not support languages or keywords"),
        ({"prompt": "Sonos"}, "does not support prompt"),
    ],
)
def test_realtime_config_rejects_unsupported_model_hints(
    fields: dict[str, object], error: str
) -> None:
    with pytest.raises(ValidationError, match=error):
        TranscriptionConfig.model_validate(fields)


def test_realtime_transcription_rejects_unknown_model_ids() -> None:
    with pytest.raises(ValidationError):
        TranscriptionConfig(model="transcription-future")


def test_realtime_translation_rejects_unknown_model_ids() -> None:
    with pytest.raises(ValidationError):
        TranslationConfig(
            model="translation-future",
            target_language="de",
        )


def test_realtime_translation_config_supports_documented_languages() -> None:
    config = TranslationConfig(
        target_language="de",
        noise_reduction=None,
        include_source_transcript=False,
    )

    assert config.model == "gpt-realtime-translate"
    assert config.target_language == "de"
    assert config.noise_reduction is None
    assert config.include_source_transcript is False
    assert set(get_args(TranslationLanguage.__value__)) == {
        "zh",
        "en",
        "fr",
        "de",
        "hi",
        "id",
        "it",
        "ja",
        "ko",
        "pt",
        "ru",
        "es",
        "vi",
    }

    with pytest.raises(ValidationError):
        TranslationConfig(target_language="nl")


def test_realtime_error_details_have_readable_string() -> None:
    error = realtime.events.ErrorDetails(type="server_error", message="Unavailable")

    assert str(error) == "[server_error] Unavailable"
