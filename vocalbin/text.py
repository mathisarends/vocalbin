def validate_text(text: str, *, max_length: int | None = None) -> str:
    if not text.strip():
        raise ValueError("text must not be blank")
    if max_length is not None and len(text) > max_length:
        raise ValueError(f"text must not exceed {max_length} characters")
    return text


def normalize_iso_639_1(language: str) -> str:
    normalized = language.strip().lower()
    if len(normalized) != 2 or not normalized.isalpha() or not normalized.isascii():
        raise ValueError("language must be an ISO-639-1 code like 'de' or 'en'")
    return normalized
