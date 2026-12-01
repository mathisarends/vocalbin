from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Self, Unpack

import httpx2

from vocalbin import ports
from vocalbin._handles import OptionsHandle
from vocalbin.audio import Audio
from vocalbin.elevenlabs._errors import translate_errors
from vocalbin.elevenlabs.tts.models import TextToSpeechConfig, TextToSpeechOptions
from vocalbin.errors import TextToSpeechError
from vocalbin.streams import SpeechStream

if TYPE_CHECKING:
    from vocalbin.elevenlabs.client import Client


class TextToSpeech(OptionsHandle["Client", TextToSpeechConfig], ports.TextToSpeech):
    def __init__(self, client: Client, **options: Unpack[TextToSpeechOptions]) -> None:
        super().__init__(client, TextToSpeechConfig, options)

    def with_options(self, **overrides: Unpack[TextToSpeechOptions]) -> Self:
        return self._derive(overrides)

    async def generate(
        self, text: str, **overrides: Unpack[TextToSpeechOptions]
    ) -> Audio:
        config = self._resolve(overrides)
        request = self._request(text, config, streaming=False)
        with translate_errors(TextToSpeechError):
            response = await self._client.http.send(request)
            response.raise_for_status()
        return Audio(response.content, config.audio_format)

    def stream(
        self, text: str, **overrides: Unpack[TextToSpeechOptions]
    ) -> SpeechStream:
        config = self._resolve(overrides)
        request = self._request(text, config, streaming=True)
        return SpeechStream(self._stream(request), config.audio_format)

    async def _stream(self, request: httpx2.Request) -> AsyncGenerator[bytes]:
        with translate_errors(TextToSpeechError):
            response = await self._client.http.send(request, stream=True)
            try:
                if response.is_error:
                    await response.aread()
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    yield chunk
            finally:
                await response.aclose()

    def _request(
        self, text: str, config: TextToSpeechConfig, *, streaming: bool
    ) -> httpx2.Request:
        if not text.strip():
            raise ValueError("text must not be blank")
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{config.voice_id}"
        return self._client.http.build_request(
            "POST",
            url + ("/stream" if streaming else ""),
            params={"output_format": config.output_format},
            json={"model_id": config.model, "text": text},
        )
