import inspect
from types import ModuleType

import pytest

from vocalbin import cartesia, deepgram, elevenlabs, openai, piper, ports


@pytest.mark.parametrize("port", [ports.AsyncClosable, ports.Transcriber, ports.Voice])
def test_ports_are_abstract(port: type) -> None:
    assert inspect.isabstract(port)
    with pytest.raises(TypeError):
        port()


@pytest.mark.parametrize("provider", [cartesia, deepgram, elevenlabs, piper])
def test_speaking_providers_implement_the_voice(provider: ModuleType) -> None:
    assert issubclass(provider.Voice, ports.Voice)
    assert not inspect.isabstract(provider.Voice)


@pytest.mark.parametrize("provider", [cartesia, deepgram, elevenlabs, openai])
def test_listening_providers_implement_the_transcriber(
    provider: ModuleType,
) -> None:
    assert issubclass(provider.Transcriber, ports.Transcriber)
    assert not inspect.isabstract(provider.Transcriber)
