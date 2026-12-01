from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx2

from vocalbin.errors import ProviderError


@contextmanager
def translate_errors(error_type: type[ProviderError]) -> Iterator[None]:
    try:
        yield
    except httpx2.HTTPStatusError as exc:
        response = exc.response
        message, error_code = _describe(response)
        raise error_type(
            message,
            provider="elevenlabs",
            error_code=error_code,
            status_code=response.status_code,
            request_id=response.headers.get("request-id"),
        ) from exc
    except httpx2.HTTPError as exc:
        raise error_type(str(exc) or type(exc).__name__, provider="elevenlabs") from exc


def _describe(response: httpx2.Response) -> tuple[str, str | None]:
    fallback = f"ElevenLabs responded with HTTP {response.status_code}"
    try:
        detail: Any = response.json().get("detail")
    except (ValueError, AttributeError):
        return fallback, None
    if isinstance(detail, dict):
        return str(detail.get("message") or fallback), detail.get("status")
    return (detail, None) if isinstance(detail, str) else (fallback, None)
