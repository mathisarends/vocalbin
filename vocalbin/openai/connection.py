from typing import Self

import httpx2
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

from vocalbin.connections import KEEPALIVE_SECONDS
from vocalbin.openai.credentials import Credentials


class Connection:
    def __init__(self, sdk: AsyncOpenAI, *, owns_sdk: bool) -> None:
        self.sdk = sdk
        self._owns_sdk = owns_sdk

    @classmethod
    def open(cls, api_key: str | None, sdk: AsyncOpenAI | None) -> Self:
        if sdk is None:
            return cls(_create_sdk(api_key), owns_sdk=True)
        if api_key is not None:
            raise ValueError("Pass either 'api_key' or 'sdk', not both.")
        return cls(sdk, owns_sdk=False)

    def borrow(self) -> Self:
        return type(self)(self.sdk, owns_sdk=False)

    async def aclose(self) -> None:
        if self._owns_sdk:
            await self.sdk.close()


def _create_sdk(api_key: str | None) -> AsyncOpenAI:
    if api_key is None:
        api_key = Credentials().api_key.get_secret_value()
    http_client = DefaultAsyncHttpxClient(
        limits=httpx2.Limits(
            max_connections=1000,
            max_keepalive_connections=100,
            keepalive_expiry=KEEPALIVE_SECONDS,
        )
    )
    return AsyncOpenAI(api_key=api_key, http_client=http_client)
