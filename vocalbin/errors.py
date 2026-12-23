from collections.abc import Iterator
from contextlib import contextmanager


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


@contextmanager
def translate_network_errors(
    error_type: type[ProviderError] = ProviderError, *, provider: str
) -> Iterator[None]:
    try:
        yield
    except OSError as exc:
        raise error_type(str(exc) or type(exc).__name__, provider=provider) from exc
