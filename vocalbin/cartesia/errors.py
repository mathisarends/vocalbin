from collections.abc import Iterator
from contextlib import contextmanager

from vocalbin.errors import ProviderError


def _sdk_errors() -> tuple[type[Exception], ...]:
    try:
        from cartesia import CartesiaError
    except ImportError:
        return ()
    return (CartesiaError,)


@contextmanager
def translate_errors(error_type: type[ProviderError]) -> Iterator[None]:
    try:
        yield
    except _sdk_errors() as exc:
        raise error_type(
            str(exc) or type(exc).__name__,
            provider="cartesia",
            status_code=getattr(exc, "status_code", None),
        ) from exc
