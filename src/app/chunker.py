import re
from collections.abc import Iterator
from typing import TypedDict


class InvalidChunkCount(ValueError):
    """The document cannot be indexed within the configured chunk limits."""


class TextChunk(TypedDict):
    page: int
    chunk_index: int
    text: str


def chunk_pages(
    pages: list[str],
    *,
    max_tokens: int,
    max_chars: int,
    overlap: int,
    max_chunks: int,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for page_number, page_text in enumerate(pages, start=1):
        for index, text in enumerate(
            _chunk_text(
                page_text,
                max_tokens=max_tokens,
                max_chars=max_chars,
                overlap=overlap,
            )
        ):
            if len(chunks) == max_chunks:
                raise InvalidChunkCount("PDF exceeds the chunk limit.")
            chunks.append({"page": page_number, "chunk_index": index, "text": text})
    if not chunks:
        raise InvalidChunkCount("PDF contains no extractable text.")
    return chunks


def _chunk_text(text: str, *, max_tokens: int, max_chars: int, overlap: int) -> Iterator[str]:
    # Split long words into pieces so the character limit never discards a suffix.
    tokens = [
        word[start : start + max_chars]
        for word in re.findall(r"\S+", text.replace("\x00", " "))
        for start in range(0, len(word), max_chars)
    ]
    start = 0
    while start < len(tokens):
        end = start
        length = 0
        while end < len(tokens) and end - start < max_tokens:
            next_length = length + len(tokens[end]) + int(end > start)
            if next_length > max_chars:
                break
            length = next_length
            end += 1
        yield " ".join(tokens[start:end])
        if end == len(tokens):
            break
        # A character-bound window can fit fewer words than the requested overlap.
        # Limiting overlap to half of the actual window bounds repeat work.
        start = end - min(overlap, (end - start) // 2)
