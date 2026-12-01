from collections.abc import AsyncGenerator

import httpx2

from vocalbin import _legacy as ports
from vocalbin.elevenlabs._client import ElevenLabsClient
from vocalbin.elevenlabs.tts.models import TextToSpeechConfig, TextToSpeechResponse


class TextToSpeech(
    ElevenLabsClient,
    ports.TextToSpeech[TextToSpeechConfig, TextToSpeechResponse],
    ports.StreamingTextToSpeech[TextToSpeechConfig, bytes],
):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        client: httpx2.AsyncClient | None = None,
        config: TextToSpeechConfig | None = None,
    ) -> None:
        super().__init__(api_key, client=client)
        self.default_config = config

    def _request(
        self, text: str, config: TextToSpeechConfig, *, streaming: bool
    ) -> httpx2.Request:
        if not text.strip():
            raise ValueError("text must not be blank")
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{config.voice_id}"
        return self.client.build_request(
            "POST",
            url + ("/stream" if streaming else ""),
            params={"output_format": config.output_format},
            json={"model_id": config.model, "text": text},
        )

    async def generate(
        self, text: str, *, config: TextToSpeechConfig | None = None
    ) -> TextToSpeechResponse:
        resolved = ports.resolve_config(config, self.default_config)
        response = await self.client.send(
            self._request(text, resolved, streaming=False)
        )
        response.raise_for_status()
        return TextToSpeechResponse(
            audio=response.content,
            content_type=response.headers.get(
                "content-type", "application/octet-stream"
            ),
            model=resolved.model,
            voice_id=resolved.voice_id,
            output_format=resolved.output_format,
        )

    async def stream(
        self, text: str, *, config: TextToSpeechConfig | None = None
    ) -> AsyncGenerator[bytes]:
        resolved = ports.resolve_config(config, self.default_config)
        request = self._request(text, resolved, streaming=True)
        response = await self.client.send(request, stream=True)
        try:
            if response.is_error:
                await response.aread()
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                yield chunk
        finally:
            await response.aclose()
