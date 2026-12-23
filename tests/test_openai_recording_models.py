from typing import Any

import pytest
from pydantic import ValidationError

from vocalbin.openai.recording import RecordingConfig

GPT_4O = "gpt-4o-transcribe"
DIARIZE = "gpt-4o-transcribe-diarize"
WHISPER = "whisper-1"


@pytest.mark.parametrize(
    ("options", "extra_body"),
    [
        pytest.param({"language": " DE "}, {"languages": ["de"]}, id="one-language"),
        pytest.param(
            {"language": ["de", "en"], "keyterms": ["Sonos"]},
            {"languages": ["de", "en"], "keywords": ["Sonos"]},
            id="several-languages",
        ),
        pytest.param(
            {"model": GPT_4O, "language": "de"}, {"language": "de"}, id="older-model"
        ),
        pytest.param(
            {"language": "de", "extra_body": {"languages": ["fr"], "tag": "a"}},
            {"languages": ["fr"], "tag": "a"},
            id="extra-body-wins",
        ),
    ],
)
def test_hints_use_the_fields_of_the_model(
    options: dict[str, Any], extra_body: dict[str, Any]
) -> None:
    assert RecordingConfig(**options).request_params() == {
        "model": options.get("model", "gpt-transcribe"),
        "response_format": "json",
        "extra_body": extra_body,
    }


def test_defaults_send_no_hints() -> None:
    assert RecordingConfig().request_params() == {
        "model": "gpt-transcribe",
        "response_format": "json",
    }


@pytest.mark.parametrize(
    ("options", "message"),
    [
        pytest.param({"language": "deutsch"}, "ISO-639-1", id="language"),
        pytest.param({"temperature": 1.1}, "temperature", id="temperature"),
        pytest.param({"unknown": True}, "unknown", id="unknown-option"),
        pytest.param(
            {"timestamp_granularities": ["word"]},
            "only by whisper-1",
            id="timestamps-of-gpt",
        ),
        pytest.param(
            {"model": WHISPER, "timestamp_granularities": ["word"]},
            "requires response_format='verbose_json'",
            id="timestamps-without-verbose-json",
        ),
        pytest.param(
            {
                "model": GPT_4O,
                "response_format": "text",
                "include": ["logprobs"],
            },
            "requires response_format='json'",
            id="logprobs-without-json",
        ),
        pytest.param(
            {"model": WHISPER, "include": ["logprobs"]},
            "only by gpt-4o-transcribe",
            id="logprobs-of-whisper",
        ),
        pytest.param(
            {"model": DIARIZE, "prompt": "names"},
            "does not support prompt",
            id="prompt-of-diarization",
        ),
        pytest.param(
            {"model": DIARIZE, "include": ["logprobs"]},
            "does not support include/logprobs",
            id="logprobs-of-diarization",
        ),
        pytest.param(
            {"model": DIARIZE, "timestamp_granularities": ["word"]},
            "does not support timestamp_granularities",
            id="timestamps-of-diarization",
        ),
        pytest.param(
            {"model": GPT_4O, "response_format": "srt"},
            "supports only",
            id="subtitles-of-gpt",
        ),
        pytest.param(
            {"model": GPT_4O, "language": ["de", "en"]},
            "several languages",
            id="languages-of-gpt-4o",
        ),
        pytest.param(
            {"model": WHISPER, "keyterms": ["Sonos"]},
            "keyterms",
            id="keyterms-of-whisper",
        ),
        pytest.param(
            {"model": DIARIZE, "response_format": "srt"},
            "supports only",
            id="subtitles-of-diarization",
        ),
        pytest.param(
            {"model": WHISPER, "response_format": "diarized_json"},
            "supports only",
            id="speakers-of-whisper",
        ),
    ],
)
def test_unsupported_options_are_rejected(
    options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        RecordingConfig(**options)


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"model": GPT_4O, "include": ("logprobs",)}, id="logprobs"),
        pytest.param({"model": DIARIZE}, id="diarization"),
        pytest.param(
            {
                "model": WHISPER,
                "response_format": "verbose_json",
                "timestamp_granularities": ("word", "segment"),
            },
            id="timestamps",
        ),
        pytest.param({"model": "stt-future"}, id="unknown-model"),
    ],
)
def test_supported_options_are_kept(options: dict[str, Any]) -> None:
    config = RecordingConfig(**options)
    assert {name: getattr(config, name) for name in options} == options
