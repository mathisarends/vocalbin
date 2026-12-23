from collections.abc import Iterator
from contextlib import contextmanager

import httpx2
from openai import APIError

from vocalbin.errors import ProviderError


@contextmanager
def translate_errors(error_type: type[ProviderError]) -> Iterator[None]:
    try:
        yield
    except APIError as exc:
        raise error_type(
            exc.message,
            provider="openai",
            error_code=exc.code,
            status_code=getattr(exc, "status_code", None),
            request_id=getattr(exc, "request_id", None),
        ) from exc
    except httpx2.HTTPError as exc:
        raise error_type(str(exc) or type(exc).__name__, provider="openai") from exc
