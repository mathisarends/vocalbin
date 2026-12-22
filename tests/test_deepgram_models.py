import pytest

from vocalbin.deepgram import (
    AudioContainer,
    AudioEncoding,
    FlushMode,
    SpeechToTextConfig,
    SpeechToTextModel,
    StreamingSpeechToTextConfig,
    TextToSpeechConfig,
    TextToSpeechModel,
)


def test_deepgram_stt_config_defaults_to_nova_3() -> None:
    config = SpeechToTextConfig()

    assert config.model == SpeechToTextModel.NOVA_3
    assert config.model_dump(exclude_none=True, by_alias=True) == {"model": "nova-3"}


def test_deepgram_stt_config_serializes_keyterms_as_keyterm() -> None:
    config = SpeechToTextConfig(keyterms=["vocalbin"])

    params = config.model_dump(exclude_none=True, mode="json", by_alias=True)

    assert params["keyterm"] == ["vocalbin"]


def test_deepgram_stt_config_rejects_blank_keyterms() -> None:
    with pytest.raises(ValueError, match="must not contain blank values"):
        SpeechToTextConfig(keyterms=[" "])


def test_deepgram_stt_config_rejects_keyterms_for_older_models() -> None:
    with pytest.raises(ValueError, match="only by nova-3"):
        SpeechToTextConfig(model=SpeechToTextModel.NOVA_2, keyterms=["vocalbin"])


def test_deepgram_stt_config_normalizes_language() -> None:
    assert SpeechToTextConfig(language=" de ").language == "de"


def test_deepgram_stt_config_rejects_blank_language() -> None:
    with pytest.raises(ValueError, match="language must not be blank"):
        SpeechToTextConfig(language="  ")


def test_deepgram_streaming_stt_config_defaults_to_flux() -> None:
    config = StreamingSpeechToTextConfig()

    assert config.model == "flux-general-en"
    assert config.encoding == "linear16"
    assert config.sample_rate == 16000


def test_deepgram_streaming_stt_config_rejects_eager_above_end_threshold() -> None:
    with pytest.raises(ValueError, match="eager_eot_threshold must not exceed"):
        StreamingSpeechToTextConfig(eager_eot_threshold=0.9, eot_threshold=0.5)


def test_deepgram_streaming_stt_config_compares_against_default_threshold() -> None:
    with pytest.raises(ValueError, match="eager_eot_threshold must not exceed"):
        StreamingSpeechToTextConfig(eager_eot_threshold=0.8)

    assert StreamingSpeechToTextConfig(eager_eot_threshold=0.7).eot_threshold is None


def test_deepgram_streaming_stt_config_rejects_blank_keyterms() -> None:
    with pytest.raises(ValueError, match="must not contain blank values"):
        StreamingSpeechToTextConfig(keyterms=[""])


def test_deepgram_streaming_stt_config_rejects_blank_language_hints() -> None:
    with pytest.raises(ValueError, match="must not contain blank values"):
        StreamingSpeechToTextConfig(model="flux-general-multi", language_hints=[" "])


@pytest.mark.parametrize("model", ["flux-general-en", None])
def test_deepgram_streaming_stt_config_rejects_hints_for_the_english_model(
    model: str | None,
) -> None:
    options = {} if model is None else {"model": model}
    with pytest.raises(ValueError, match="not supported by flux-general-en"):
        StreamingSpeechToTextConfig(language_hints=["de"], **options)


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"eot_threshold": 0.95}, id="high-threshold"),
        pytest.param({"eot_timeout_ms": 100}, id="short-timeout"),
    ],
)
def test_deepgram_streaming_stt_config_rejects_out_of_range_thresholds(
    options: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        StreamingSpeechToTextConfig(**options)


def test_deepgram_tts_config_defaults_to_aura_2() -> None:
    config = TextToSpeechConfig()

    assert config.model == TextToSpeechModel.AURA_2_THALIA_EN
    assert config.encoding == AudioEncoding.LINEAR16
    assert config.audio_format.content_type == "audio/wav"
    assert config.stream_format.content_type == "audio/pcm"


def test_deepgram_aura_does_not_accept_the_flux_sample_rate() -> None:
    with pytest.raises(ValueError, match="sample_rate is not supported"):
        TextToSpeechConfig(sample_rate=44100)


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"speed": 0.9}, id="speed"),
        pytest.param({"expressivity": 0}, id="expressivity"),
        pytest.param({"normalize_volume": False}, id="normalize-volume"),
    ],
)
def test_deepgram_flux_controls_require_a_flux_model(
    options: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="require Flux TTS"):
        TextToSpeechConfig(**options)


def test_deepgram_tts_config_reports_container_content_types() -> None:
    wav = TextToSpeechConfig(container=AudioContainer.WAV)
    ogg = TextToSpeechConfig(encoding=AudioEncoding.OPUS, container=AudioContainer.OGG)
    mp3 = TextToSpeechConfig(encoding=AudioEncoding.MP3, sample_rate=None)

    assert wav.audio_format.content_type == "audio/wav"
    assert ogg.audio_format.content_type == "audio/ogg"
    assert mp3.audio_format.content_type == "audio/mpeg"
    assert mp3.socket_params() == {"model": "aura-2-thalia-en", "encoding": "mp3"}


def test_deepgram_tts_config_rejects_bit_rate_for_uncompressed_audio() -> None:
    with pytest.raises(ValueError, match="bit_rate is not supported"):
        TextToSpeechConfig(encoding=AudioEncoding.LINEAR16, bit_rate=48000)


def test_deepgram_tts_config_rejects_wav_container_for_compressed_audio() -> None:
    with pytest.raises(ValueError, match="container 'wav' is not supported"):
        TextToSpeechConfig(encoding=AudioEncoding.MP3, container=AudioContainer.WAV)


def test_deepgram_tts_config_rejects_ogg_container_without_opus() -> None:
    with pytest.raises(ValueError, match="container 'ogg' requires encoding 'opus'"):
        TextToSpeechConfig(
            encoding=AudioEncoding.LINEAR16, container=AudioContainer.OGG
        )


@pytest.mark.parametrize(
    ("encoding", "sample_rate"),
    [
        ("mp3", 24000),
        ("opus", 48000),
        ("aac", 22050),
        ("mulaw", 24000),
        ("alaw", 48000),
        ("flac", 24000),
    ],
)
def test_deepgram_tts_rejects_unsupported_sample_rates(
    encoding: str, sample_rate: int
) -> None:
    with pytest.raises(ValueError, match="sample_rate is not supported"):
        TextToSpeechConfig(encoding=encoding, sample_rate=sample_rate)


@pytest.mark.parametrize("encoding", ["mp3", "aac", "flac", "opus"])
def test_deepgram_tts_rejects_unsupported_none_container(encoding: str) -> None:
    with pytest.raises(ValueError, match="container"):
        TextToSpeechConfig(encoding=encoding, container=AudioContainer.NONE)


@pytest.mark.parametrize(
    ("encoding", "bit_rate"),
    [("mp3", 64000), ("opus", 3000), ("opus", 650001), ("aac", 3000), ("aac", 192001)],
)
def test_deepgram_tts_rejects_unsupported_bit_rates(
    encoding: str, bit_rate: int
) -> None:
    with pytest.raises(ValueError, match="bit_rate must"):
        TextToSpeechConfig(encoding=encoding, bit_rate=bit_rate)


@pytest.mark.parametrize(
    ("encoding", "bit_rate"),
    [("mp3", 32000), ("opus", 4000), ("opus", 650000), ("aac", 4000), ("aac", 192000)],
)
def test_deepgram_tts_accepts_supported_bit_rates(encoding: str, bit_rate: int) -> None:
    assert TextToSpeechConfig(encoding=encoding, bit_rate=bit_rate).bit_rate == bit_rate


def test_deepgram_tts_rejects_unknown_encoding() -> None:
    with pytest.raises(ValueError, match="encoding"):
        TextToSpeechConfig(encoding="unknown")


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"encoding": "linear16"}, id="encoding-only"),
        pytest.param({"sample_rate": 16000}, id="sample-rate-only"),
    ],
)
def test_deepgram_raw_stt_requires_complete_format(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="both encoding and sample_rate"):
        SpeechToTextConfig(**kwargs)


def test_deepgram_raw_stt_requires_positive_sample_rate() -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        SpeechToTextConfig(encoding="linear16", sample_rate=0)


def test_deepgram_configs_are_immutable() -> None:
    with pytest.raises(ValueError, match="frozen"):
        TextToSpeechConfig().model = "aura-2-luna-en"  # type: ignore[misc]  # -- The test assigns to a frozen field.
    with pytest.raises(ValueError, match="frozen"):
        SpeechToTextConfig().language = "de"  # type: ignore[misc]  # -- The test assigns to a frozen field.
    with pytest.raises(ValueError, match="frozen"):
        StreamingSpeechToTextConfig().sample_rate = 8000  # type: ignore[misc]  # -- The test assigns to a frozen field.


def test_deepgram_tts_config_keeps_flush_on_out_of_requests() -> None:
    config = TextToSpeechConfig(flush_on=FlushMode.CHUNK)

    assert "flush_on" not in config.request_params()
    assert config.socket_params() == {
        "model": "aura-2-thalia-en",
        "encoding": "linear16",
        "sample_rate": "24000",
    }
