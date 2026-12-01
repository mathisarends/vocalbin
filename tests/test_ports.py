import inspect

import pytest

from vocalbin import _legacy, cartesia, deepgram, openai, piper, ports
from vocalbin.openai import realtime


@pytest.mark.parametrize(
    "port",
    [
        ports.AsyncClosable,
        ports.Connectable,
        ports.TextToSpeech,
        ports.IncrementalTextToSpeech,
        ports.SpeechToText,
        ports.StreamingSpeechToText,
    ],
)
def test_speech_ports_are_abstract(port: type) -> None:
    assert inspect.isabstract(port)
    with pytest.raises(TypeError):
        port()


def test_incremental_text_to_speech_extends_text_to_speech() -> None:
    assert issubclass(ports.IncrementalTextToSpeech, ports.TextToSpeech)


def test_unmigrated_providers_still_implement_the_legacy_ports() -> None:
    for port in (
        _legacy.SpeechToText,
        _legacy.TextToSpeech,
        _legacy.StreamingSpeechToText,
        _legacy.StreamingTextToSpeech,
        _legacy.IncrementalTextToSpeech,
    ):
        assert inspect.isabstract(port)
    assert issubclass(openai.SpeechToText, _legacy.SpeechToText)
    assert issubclass(openai.TextToSpeech, _legacy.StreamingTextToSpeech)
    assert issubclass(cartesia.TextToSpeech, _legacy.IncrementalTextToSpeech)
    assert issubclass(cartesia.SpeechToText, _legacy.StreamingSpeechToText)
    assert issubclass(deepgram.TextToSpeech, _legacy.IncrementalTextToSpeech)
    assert issubclass(piper.TextToSpeech, _legacy.StreamingTextToSpeech)
    for service in (cartesia.TextToSpeech, deepgram.TextToSpeech):
        assert issubclass(service, ports.Connectable)
        assert issubclass(service, ports.AsyncClosable)
    assert not issubclass(openai.TextToSpeech, ports.Connectable)


def test_realtime_ports_are_abstract_and_openai_services_implement_them() -> None:
    assert inspect.isabstract(realtime.ports.AudioInput)
    assert inspect.isabstract(realtime.ports.Provider)
    assert inspect.isabstract(realtime.ports.Transcription)
    assert inspect.isabstract(realtime.ports.Translation)
    assert issubclass(realtime.MicrophoneInput, realtime.ports.AudioInput)
    assert issubclass(realtime.Provider, realtime.ports.Provider)
    assert issubclass(realtime.Transcriber, realtime.ports.Transcription)
    assert issubclass(realtime.Translator, realtime.ports.Translation)

    for port in (
        realtime.ports.AudioInput,
        realtime.ports.Provider,
        realtime.ports.Transcription,
        realtime.ports.Translation,
    ):
        with pytest.raises(TypeError):
            port()
