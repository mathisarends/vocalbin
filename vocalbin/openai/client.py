from typing import Unpack

from openai import AsyncOpenAI

from vocalbin.openai.credentials import Credentials
from vocalbin.openai.stt.client import SpeechToText
from vocalbin.openai.stt.models import SpeechToTextOptions
from vocalbin.openai.tts.client import TextToSpeech
from vocalbin.openai.tts.models import TextToSpeechOptions
from vocalbin.ports import AsyncClosable


class Client(AsyncClosable):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        sdk_client: AsyncOpenAI | None = None,
    ) -> None:
        if api_key is not None and sdk_client is not None:
            raise ValueError("Pass either 'api_key' or 'sdk_client', not both.")
        self._owns_sdk = sdk_client is None
        if sdk_client is None:
            resolved_api_key = (
                api_key
                if api_key is not None
                else Credentials().api_key.get_secret_value()
            )
            sdk_client = AsyncOpenAI(api_key=resolved_api_key)
        self._sdk = sdk_client

    @property
    def sdk(self) -> AsyncOpenAI:
        return self._sdk

    def tts(self, **options: Unpack[TextToSpeechOptions]) -> TextToSpeech:
        return TextToSpeech(self, **options)

    def stt(self, **options: Unpack[SpeechToTextOptions]) -> SpeechToText:
        return SpeechToText(self, **options)

    async def aclose(self) -> None:
        if self._owns_sdk:
            await self._sdk.close()
