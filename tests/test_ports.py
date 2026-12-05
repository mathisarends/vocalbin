import inspect
from unittest.mock import Mock

import pytest

from vocalbin import cartesia, deepgram, ports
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


def test_incremental_port_can_derive_a_handle_with_flux_options() -> None:
    client = deepgram.Client(sdk_client=Mock())
    tts: ports.IncrementalTextToSpeech = client.tts(
        model="flux-haley-en", sample_rate=16000
    )
    flux = tts.as_provider(deepgram.TextToSpeech)
    tuned = flux.with_options(speed=1.1, expressivity=1, normalize_volume=False)

    assert flux is tts
    assert flux.options.speed is None
    assert tuned.options.socket_params() == {
        "model": "flux-haley-en",
        "encoding": "linear16",
        "sample_rate": "16000",
        "speed": 1.1,
        "expressivity": 1,
        "normalize_volume": "false",
    }


def test_tts_port_reports_a_provider_mismatch() -> None:
    tts = deepgram.Client(sdk_client=Mock()).tts()
    with pytest.raises(
        TypeError, match=r"Expected vocalbin\.cartesia\..*got vocalbin\.deepgram\."
    ):
        tts.as_provider(cartesia.TextToSpeech)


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
