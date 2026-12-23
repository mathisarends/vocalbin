from collections.abc import AsyncGenerator, AsyncIterable

from vocalbin.tasks import reading


def validate_text(text: str, *, max_length: int | None = None) -> str:
    if not text.strip():
        raise ValueError("text must not be blank")
    if max_length is not None and len(text) > max_length:
        raise ValueError(f"text must not exceed {max_length} characters")
    return text


async def collect_text(
    text: str | AsyncIterable[str], *, max_length: int | None = None
) -> str:
    chunks = [chunk async for chunk in text_chunks(text)]
    complete_text = "".join(chunks)
    reject_unspeakable(complete_text, max_length=max_length)
    return complete_text


def reject_unspeakable(
    text: str | AsyncIterable[str], *, max_length: int | None = None
) -> None:
    if not isinstance(text, str):
        return
    if not text.strip():
        raise ValueError("text must not be blank")
    if max_length is not None and len(text) > max_length:
        raise ValueError(f"text must not exceed {max_length} characters")


async def text_chunks(text: str | AsyncIterable[str]) -> AsyncGenerator[str]:
    if isinstance(text, str):
        yield text
        return
    has_text = False
    async with reading(text) as chunks:
        async for chunk in chunks:
            if chunk:
                has_text = has_text or not chunk.isspace()
                yield chunk
    if not has_text:
        raise ValueError("The text stream must contain at least one non-blank chunk.")


def normalize_iso_639_1(language: str) -> str:
    normalized = language.strip().lower()
    if len(normalized) != 2 or not normalized.isalpha() or not normalized.isascii():
        raise ValueError("language must be an ISO-639-1 code like 'de' or 'en'")
    return normalized
