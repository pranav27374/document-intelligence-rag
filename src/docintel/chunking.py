"""Deterministic paragraph-aware text chunking with bounded overlap."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TextChunk:
    text: str
    start_char: int
    end_char: int


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 140) -> list[TextChunk]:
    """Split text into readable chunks while retaining source character offsets.

    Paragraph boundaries are preferred. Long paragraphs are split at the last
    whitespace before the size limit, with a hard split as a final fallback.
    Overlap is measured in characters and is always smaller than chunk_size.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    source = text.replace("\r\n", "\n").replace("\r", "\n")
    if not source.strip():
        return []

    # Keep offsets relative to the original normalized source, not stripped paragraphs.
    paragraphs: list[tuple[int, int]] = []
    cursor = 0
    for part in source.split("\n\n"):
        start = source.find(part, cursor)
        end = start + len(part)
        if part.strip():
            left = len(part) - len(part.lstrip())
            right = len(part.rstrip())
            paragraphs.append((start + left, start + right))
        cursor = end + 2

    units: list[tuple[int, int]] = []
    for start, end in paragraphs:
        position = start
        while end - position > chunk_size:
            limit = position + chunk_size
            split_at = source.rfind(" ", position, limit + 1)
            if split_at <= position:
                split_at = limit
            units.append((position, split_at))
            next_position = max(position + 1, split_at - overlap)
            while next_position < end and source[next_position].isspace():
                next_position += 1
            position = next_position
        if position < end:
            units.append((position, end))

    # Coalesce adjacent short paragraph units when possible.
    merged: list[tuple[int, int]] = []
    for start, end in units:
        if merged and end - merged[-1][0] <= chunk_size and 0 <= start - merged[-1][1] <= 2:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    return [
        TextChunk(text=source[start:end].strip(), start_char=start, end_char=end)
        for start, end in merged
        if source[start:end].strip()
    ]
