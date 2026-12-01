def validate_text(text: str, *, max_length: int | None = None) -> str:
    if not text.strip():
        raise ValueError("text must not be blank")
    if max_length is not None and len(text) > max_length:
        raise ValueError(f"text must not exceed {max_length} characters")
    return text
