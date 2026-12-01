from vocalbin import _legacy as ports
from vocalbin.elevenlabs._client import ElevenLabsClient
from vocalbin.elevenlabs.stt.models import SpeechToTextConfig, SpeechToTextResponse


class SpeechToText(
    ElevenLabsClient,
    ports.SpeechToText[bytes, SpeechToTextConfig, SpeechToTextResponse],
):
    async def transcribe(
        self,
        audio: bytes,
        *,
        config: SpeechToTextConfig | None = None,
        filename: str = "audio",
    ) -> SpeechToTextResponse:
        if not audio:
            raise ValueError("audio must not be empty")
        resolved = config or SpeechToTextConfig()
        fields: dict[str, str] = {"model_id": resolved.model}
        if resolved.language_code is not None:
            fields["language_code"] = resolved.language_code
        response = await self.client.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            data=fields,
            files={"file": (filename, audio)},
        )
        response.raise_for_status()
        raw = response.json()
        return SpeechToTextResponse(text=raw["text"], raw=raw)
