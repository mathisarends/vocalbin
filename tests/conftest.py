import sys
from types import SimpleNamespace
from typing import Any

import pytest

# CI installs no provider extras. These fixtures hand out the SDK's own error
# class when the SDK is installed and otherwise register a stand-in under the
# SDK's module name, so error translation is exercised in both environments.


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


# Deepgram's translation imports both error classes together, so its API error
# is only catchable once the WebSocket one resolves as well.
@pytest.fixture
def deepgram_api_error(
    monkeypatch: pytest.MonkeyPatch, websocket_exception: type[Exception]
) -> type[Exception]:
    try:
        from deepgram.core.api_error import ApiError
    except ImportError:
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
