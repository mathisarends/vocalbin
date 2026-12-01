import httpx2

from vocalbin._legacy import AsyncClosable
from vocalbin.elevenlabs.credentials import Credentials


class ElevenLabsClient(AsyncClosable):
    def __init__(
        self, api_key: str | None = None, *, client: httpx2.AsyncClient | None = None
    ) -> None:
        if api_key is not None and client is not None:
            raise ValueError("Pass either 'api_key' or an authenticated 'client'.")
        self._owns_client = client is None
        if client is None:
            credentials = (
                Credentials() if api_key is None else Credentials(api_key=api_key)
            )
            client = httpx2.AsyncClient(
                headers={"xi-api-key": credentials.api_key.get_secret_value()},
                timeout=httpx2.Timeout(120, connect=10),
            )
        self.client = client

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()
