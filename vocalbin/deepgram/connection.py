from __future__ import annotations

from typing import TYPE_CHECKING, Self

from vocalbin.connections import KEEPALIVE_SECONDS
from vocalbin.deepgram.credentials import Credentials
from vocalbin.deepgram.sockets import SocketPool

if TYPE_CHECKING:
    import httpx
    from deepgram import AsyncDeepgramClient


class Connection:
    def __init__(
        self,
        sdk: AsyncDeepgramClient,
        sockets: SocketPool,
        *,
        owned_http: httpx.AsyncClient | None = None,
        is_borrowed: bool = False,
    ) -> None:
        self.sdk = sdk
        self.sockets = sockets
        self._owned_http = owned_http
        self._is_borrowed = is_borrowed

    @classmethod
    def open(cls, api_key: str | None, sdk: AsyncDeepgramClient | None) -> Self:
        if sdk is None:
            sdk, http = _create_sdk(api_key)
            return cls(sdk, SocketPool(sdk), owned_http=http)
        if api_key is not None:
            raise ValueError("Pass either 'api_key' or 'sdk', not both.")
        return cls(sdk, SocketPool(sdk))

    def borrow(self) -> Self:
        return type(self)(self.sdk, self.sockets, is_borrowed=True)

    async def aclose(self) -> None:
        if self._is_borrowed:
            return
        try:
            await self.sockets.aclose()
        finally:
            if self._owned_http is not None:
                await self._owned_http.aclose()


def _create_sdk(api_key: str | None) -> tuple[AsyncDeepgramClient, httpx.AsyncClient]:
    if api_key is None:
        api_key = Credentials().api_key.get_secret_value()
    try:
        import httpx
        from deepgram import AsyncDeepgramClient
    except ImportError as exc:
        raise ImportError("Deepgram support requires `vocalbin[deepgram]`.") from exc
    http = httpx.AsyncClient(
        timeout=60.0,
        follow_redirects=True,
        limits=httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=KEEPALIVE_SECONDS,
        ),
    )
    return AsyncDeepgramClient(api_key=api_key, httpx_client=http), http
