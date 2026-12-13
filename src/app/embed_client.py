import sys
from typing import TypeGuard

from .config import Settings
from .ollama_client import OllamaError, post_ollama_json

MAX_EMBEDDING_DIMENSIONS = 4096


def is_embedding(value: object) -> TypeGuard[list[float]]:
    return (
        isinstance(value, list)
        and 0 < len(value) <= MAX_EMBEDDING_DIMENSIONS
        and all(
            isinstance(component, (int, float))
            and not isinstance(component, bool)
            and -sys.float_info.max <= component <= sys.float_info.max
            for component in value
        )
        and any(value)
    )


def embed_texts(settings: Settings, texts: list[str]) -> list[list[float]]:
    """Request one vector per input, preserving input order and cardinality."""
    if not texts:
        return []
    vectors: list[list[float]] = []
    for offset in range(0, len(texts), settings.doc_embed_batch_size):
        batch = texts[offset : offset + settings.doc_embed_batch_size]
        body = post_ollama_json(
            settings,
            path="/api/embed",
            payload={"model": settings.embed_model, "input": batch, "truncate": False},
            max_reply_bytes=4096 + len(batch) * MAX_EMBEDDING_DIMENSIONS * 32,
        )
        result = body.get("embeddings") if isinstance(body, dict) else None
        if not isinstance(result, list) or len(result) != len(batch):
            raise OllamaError("Ollama returned an unexpected embedding count.")
        for vector in result:
            if not is_embedding(vector) or (vectors and len(vector) != len(vectors[0])):
                raise OllamaError("Ollama returned an invalid embedding.")
            vectors.append(vector)
    return vectors
