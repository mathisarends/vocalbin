import pytest
from pydantic import ValidationError

from vocalbin.piper import TextToSpeechConfig


def test_synthesis_params_omit_unset_fields() -> None:
    config = TextToSpeechConfig(speaker_id=2)

    assert config.synthesis_params() == {"speaker_id": 2}


def test_synthesis_params_include_all_set_fields() -> None:
    config = TextToSpeechConfig(
        speaker_id=1, length_scale=1.2, noise_scale=0.5, noise_w_scale=0.7
    )

    assert config.synthesis_params() == {
        "speaker_id": 1,
        "length_scale": 1.2,
        "noise_scale": 0.5,
        "noise_w_scale": 0.7,
    }


def test_buffering_is_not_a_synthesis_parameter() -> None:
    config = TextToSpeechConfig(max_buffer_chunks=8)

    assert config.max_buffer_chunks == 8
    assert config.synthesis_params() == {}


def test_config_rejects_negative_speaker_id() -> None:
    with pytest.raises(ValidationError):
        TextToSpeechConfig(speaker_id=-1)


def test_config_is_immutable() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        TextToSpeechConfig().speaker_id = 1  # type: ignore[misc]  # -- The test assigns to a frozen field.
