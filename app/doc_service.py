from __future__ import annotations

import time
from typing import Any, Dict

from .chunker import chunk_pages
from .doc_repo import (
    create_document,
    insert_chunks,
    mark_document_failed,
    mark_document_ready,
)
from .embed_client import embed_text
from .pdf_loader import extract_pdf_text


EMBED_THROTTLE_SEC = 0.03  # small delay to avoid flooding Ollama


def upload_pdf_and_index(
    *, user_id: str, filename: str, content_type: str, pdf_bytes: bytes
) -> Dict[str, Any]:
    """Create doc record, extract, chunk, embed, store chunks."""
    document_id = create_document(user_id=user_id, filename=filename, content_type=content_type)
    try:
        pages = extract_pdf_text(pdf_bytes)
        chunks = chunk_pages(pages)

        # Embed
        enriched = []
        for c in chunks:
            emb = embed_text(c.get("text", ""))
            if emb is None:
                continue
            enriched.append({**c, "embedding": emb})
            if EMBED_THROTTLE_SEC:
                time.sleep(EMBED_THROTTLE_SEC)

        insert_chunks(
            user_id=user_id,
            document_id=document_id,
            filename=filename,
            chunks=enriched,
        )

        mark_document_ready(document_id=document_id, pages=len(pages), total_chunks=len(enriched))
        return {"document_id": document_id, "status": "ready", "pages": len(pages), "chunks": len(enriched)}
    except Exception as e:
        mark_document_failed(document_id=document_id, error=str(e))
        return {"document_id": document_id, "status": "failed", "error": str(e)}
