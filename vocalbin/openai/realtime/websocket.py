import importlib
import json
from collections.abc import AsyncIterator
from typing import Any

from pydantic import JsonValue

from vocalbin.openai.realtime import ports
from vocalbin.openai.realtime.messages import RealtimeClientMessage
from vocalbin.openai.realtime.models import SessionType


class RealtimeWebSocket:
    def __init__(
        self,
        provider: ports.Provider,
        session_type: SessionType,
        model: str,
    ) -> None:
        self._provider = provider
        self._session_type = session_type
        self._model = model
        self._connection: Any | None = None

    @property
    def is_connected(self) -> bool:
        return self._connection is not None

    async def connect(self) -> None:
        if self._connection is not None:
            await self.close()
        self._connection = await _connect_websocket(
            self._provider.build_url(self._session_type, self._model),
            self._provider.build_headers(),
        )

    async def send(self, message: RealtimeClientMessage) -> None:
        if self._connection is None:
            raise RuntimeError("Realtime session is not connected.")
        await self._connection.send(json.dumps(message.model_dump(mode="json")))

    async def events(self) -> AsyncIterator[dict[str, JsonValue]]:
        if self._connection is None:
            raise RuntimeError("Realtime session is not connected.")
        async for message in self._connection:
            payload = json.loads(message)
            if not isinstance(payload, dict):
                raise ValueError("Realtime server event must be a JSON object.")
            yield payload

    async def close(self) -> None:
        if self._connection is None:
            return
        connection = self._connection
        self._connection = None
        await connection.close()


async def _connect_websocket(url: str, headers: dict[str, str]) -> Any:
    try:
        connect = importlib.import_module("websockets.asyncio.client").connect
    except ImportError as exc:
        raise ImportError(
            "Realtime services require the 'realtime' extra: "
            "pip install 'vocalbin[realtime]'"
        ) from exc
    return await connect(url, additional_headers=headers)
