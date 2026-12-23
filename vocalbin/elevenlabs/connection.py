from typing import Self

import httpx2

from vocalbin.connections import KEEPALIVE_SECONDS
from vocalbin.elevenlabs.credentials import Credentials


class Connection:
    def __init__(self, http: httpx2.AsyncClient, *, owns_http: bool) -> None:
        self.http = http
        self._owns_http = owns_http

    @classmethod
    def open(cls, api_key: str | None, http: httpx2.AsyncClient | None) -> Self:
        if http is None:
            return cls(_create_http(api_key), owns_http=True)
        if api_key is not None:
            raise ValueError("Pass either 'api_key' or an authenticated 'http'.")
        return cls(http, owns_http=False)

    def borrow(self) -> Self:
        return type(self)(self.http, owns_http=False)

    async def aclose(self) -> None:
        if self._owns_http:
            await self.http.aclose()


def _create_http(api_key: str | None) -> httpx2.AsyncClient:
    credentials = Credentials() if api_key is None else Credentials(api_key=api_key)
    return httpx2.AsyncClient(
        headers={"xi-api-key": credentials.api_key.get_secret_value()},
        timeout=httpx2.Timeout(120, connect=10),
        limits=httpx2.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=KEEPALIVE_SECONDS,
        ),
    )
