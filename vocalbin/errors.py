class VocalbinError(Exception):
    pass


class ProviderError(VocalbinError):
    def __init__(
        self,
        message: str,
        *,
        provider: str,
        error_code: str | None = None,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.error_code = error_code
        self.status_code = status_code
        self.request_id = request_id


class TextToSpeechError(ProviderError):
    pass


class SpeechToTextError(ProviderError):
    pass
