from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from vocalbin.errors import ProviderError


def _sdk_errors() -> tuple[type[Exception], ...]:
    try:
        from deepgram.core.api_error import ApiError
        from httpx import TransportError
        from websockets.exceptions import WebSocketException
    except ImportError:
        return ()
    return (ApiError, TransportError, WebSocketException)


@contextmanager
def translate_errors(error_type: type[ProviderError]) -> Iterator[None]:
    try:
        yield
    except _sdk_errors() as exc:
        raise _translate(exc, error_type) from exc


def _translate(exc: Any, error_type: type[ProviderError]) -> ProviderError:
    if not hasattr(exc, "body"):
        return error_type(str(exc) or type(exc).__name__, provider="deepgram")

    headers: dict[str, str] = exc.headers or {}
    # A failed handshake reports the request headers, API key included. Dropping
    # it keeps the key out of tracebacks that print the chained SDK error.
    exc.headers = {
        name: value
        for name, value in headers.items()
        if name.lower() != "authorization"
    }
    body = exc.body
    details: dict[str, Any] = body if isinstance(body, dict) else {}
    message = (
        details.get("err_msg")
        or (body if isinstance(body, str) else None)
        or f"Deepgram request failed with status {exc.status_code}."
    )
    request_ids = [
        value for name, value in headers.items() if name.lower() == "dg-request-id"
    ]
    return error_type(
        message,
        provider="deepgram",
        error_code=details.get("err_code"),
        status_code=exc.status_code,
        request_id=details.get("request_id") or next(iter(request_ids), None),
    )
