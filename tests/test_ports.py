import inspect
from types import ModuleType

import pytest

from vocalbin import cartesia, deepgram, openai, ports


@pytest.mark.parametrize(
    "port",
    [
        ports.AsyncClosable,
        ports.Connectable,
        ports.TextToSpeech,
        ports.IncrementalTextToSpeech,
        ports.SpeechToText,
        ports.StreamingSpeechToText,
        ports.Transcriber,
        ports.Voice,
    ],
)
def test_speech_ports_are_abstract(port: type) -> None:
    assert inspect.isabstract(port)
    with pytest.raises(TypeError):
        port()


def test_incremental_text_to_speech_extends_text_to_speech() -> None:
    assert issubclass(ports.IncrementalTextToSpeech, ports.TextToSpeech)


@pytest.mark.parametrize("provider", [cartesia, deepgram])
def test_speaking_providers_implement_the_voice(provider: ModuleType) -> None:
    assert issubclass(provider.Voice, ports.Voice)
    assert not inspect.isabstract(provider.Voice)


@pytest.mark.parametrize("provider", [cartesia, deepgram, openai])
def test_listening_providers_implement_the_transcriber(
    provider: ModuleType,
) -> None:
    assert issubclass(provider.Transcriber, ports.Transcriber)
    assert not inspect.isabstract(provider.Transcriber)
