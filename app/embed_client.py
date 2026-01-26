import re
from typing import List, Optional

import requests

from .config import (
    OLLAMA_URL,
    EMBED_MODEL,
    DOC_EMBED_MAX_CHARS,
    DOC_EMBED_MAX_TOKENS,
)


def _tokenize_ws(text: str) -> list[str]:
    return re.findall(r"\S+", text or "")


def clamp_for_embedding(text: str) -> str:
    """Make text safer/shorter for embeddings (token + char clamps)."""
    text = (text or "").replace("\x00", "").strip()
    if not text:
        return ""

    # Token clamp
    tokens = _tokenize_ws(text)
    if DOC_EMBED_MAX_TOKENS and len(tokens) > DOC_EMBED_MAX_TOKENS:
        text = " ".join(tokens[:DOC_EMBED_MAX_TOKENS]).strip()

    # Char clamp
    if DOC_EMBED_MAX_CHARS and len(text) > DOC_EMBED_MAX_CHARS:
        text = text[:DOC_EMBED_MAX_CHARS].strip()

    return text


def embed_text(text: str) -> Optional[List[float]]:
    """Return embedding vector for text using Ollama embeddings endpoint."""
    payload_text = clamp_for_embedding(text)
    if not payload_text:
        return None

    payload = {"model": EMBED_MODEL, "prompt": payload_text}
    r = requests.post(f"{OLLAMA_URL}/api/embeddings", json=payload, timeout=120)
    if not r.ok:
        raise RuntimeError(f"Ollama embeddings failed {r.status_code}: {r.text}")
    data = r.json()
    return data.get("embedding")
