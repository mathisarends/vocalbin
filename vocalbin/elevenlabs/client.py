from typing import Unpack

import httpx2

from vocalbin.elevenlabs.credentials import Credentials
from vocalbin.elevenlabs.stt.client import SpeechToText
from vocalbin.elevenlabs.stt.models import SpeechToTextOptions
from vocalbin.elevenlabs.tts.client import TextToSpeech
from vocalbin.elevenlabs.tts.models import TextToSpeechOptions
from vocalbin.ports import AsyncClosable


class Client(AsyncClosable):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        if api_key is not None and http_client is not None:
            raise ValueError(
                "Pass either 'api_key' or an authenticated 'http_client', not both."
            )
        self._owns_http = http_client is None
        if http_client is None:
            credentials = (
                Credentials() if api_key is None else Credentials(api_key=api_key)
            )
            http_client = httpx2.AsyncClient(
                headers={"xi-api-key": credentials.api_key.get_secret_value()},
                timeout=httpx2.Timeout(120, connect=10),
            )
        self._http = http_client

    @property
    def http(self) -> httpx2.AsyncClient:
        return self._http

    def tts(self, **options: Unpack[TextToSpeechOptions]) -> TextToSpeech:
        return TextToSpeech(self, **options)

    def stt(self, **options: Unpack[SpeechToTextOptions]) -> SpeechToText:
        return SpeechToText(self, **options)

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()
