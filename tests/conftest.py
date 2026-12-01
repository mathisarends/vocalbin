import sys
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest

# Use the SDK's error classes when installed and stand-ins when running the
# suite without provider extras.


class _StandInCartesiaError(Exception):
    pass


class _StandInDeepgramApiError(Exception):
    def __init__(
        self,
        *,
        headers: dict[str, str] | None = None,
        status_code: int | None = None,
        body: Any = None,
    ) -> None:
        self.headers = headers
        self.status_code = status_code
        self.body = body

    def __str__(self) -> str:
        return (
            f"headers: {self.headers}, status_code: {self.status_code}, "
            f"body: {self.body}"
        )


class _StandInWebSocketException(Exception):
    pass


@pytest.fixture
def cartesia_error(monkeypatch: pytest.MonkeyPatch) -> type[Exception]:
    try:
        from cartesia import CartesiaError
    except ImportError:
        monkeypatch.setitem(
            sys.modules,
            "cartesia",
            SimpleNamespace(CartesiaError=_StandInCartesiaError),
        )
        return _StandInCartesiaError
    return CartesiaError


# Deepgram loads its SDK and transport errors together.
@pytest.fixture
def deepgram_api_error(
    monkeypatch: pytest.MonkeyPatch, websocket_exception: type[Exception]
) -> type[Exception]:
    try:
        from deepgram.core.api_error import ApiError
    except ImportError:
        monkeypatch.setitem(
            sys.modules, "httpx", SimpleNamespace(TransportError=httpx2.TransportError)
        )
        monkeypatch.setitem(
            sys.modules,
            "deepgram.core.api_error",
            SimpleNamespace(ApiError=_StandInDeepgramApiError),
        )
        return _StandInDeepgramApiError
    return ApiError


@pytest.fixture
def websocket_exception(monkeypatch: pytest.MonkeyPatch) -> type[Exception]:
    try:
        from websockets.exceptions import WebSocketException
    except ImportError:
        monkeypatch.setitem(
            sys.modules,
            "websockets.exceptions",
            SimpleNamespace(WebSocketException=_StandInWebSocketException),
        )
        return _StandInWebSocketException
    return WebSocketException
