from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from vocalbin.errors import ProviderError


def _sdk_errors() -> tuple[type[Exception], ...]:
    try:
        from cartesia import CartesiaError
        from httpx import TransportError
        from websockets.exceptions import WebSocketException
    except ImportError:
        return ()
    return (CartesiaError, TransportError, WebSocketException)


@contextmanager
def translate_errors() -> Iterator[None]:
    try:
        yield
    except _sdk_errors() as exc:
        raise ProviderError(
            str(exc) or type(exc).__name__,
            provider="cartesia",
            status_code=_status_code(exc),
        ) from exc


def _status_code(exc: Any) -> int | None:
    source = exc if hasattr(exc, "status_code") else getattr(exc, "response", None)
    return getattr(source, "status_code", None)
