import logging
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Literal, NotRequired, TypedDict

from pymongo.errors import PyMongoError

from .chunker import InvalidChunkCount, chunk_pages
from .config import Settings
from .db import AppDatabase, MongoDocument
from .doc_repo import create_document, mark_document_failed, mark_document_ready
from .embed_client import embed_texts
from .ollama_client import OllamaError
from .pdf_loader import InvalidPDF, extract_pdf_text

logger = logging.getLogger(__name__)


class UploadResult(TypedDict):
    document_id: str
    status: Literal["failed", "ready"]
    pages: NotRequired[int]
    chunks: NotRequired[int]
    error: NotRequired[str]


def display_filename(filename: str) -> str:
    basename = PurePosixPath(filename.replace("\\", "/")).name
    cleaned = "".join(char for char in basename if char.isprintable()).strip()
    return cleaned[:255] or "document.pdf"


def upload_pdf_and_index(
    *,
    db: AppDatabase,
    settings: Settings,
    user_id: str,
    filename: str,
    content_type: str,
    pdf_bytes: bytes,
) -> UploadResult:
    filename = display_filename(filename)
    document_id = create_document(db, user_id=user_id, filename=filename, content_type=content_type)
    try:
        pages = extract_pdf_text(
            pdf_bytes,
            max_bytes=settings.doc_max_pdf_bytes,
            max_pages=settings.doc_max_pdf_pages,
            max_text_chars=settings.doc_max_pdf_text_chars,
        )
        chunks = chunk_pages(
            pages,
            max_tokens=min(settings.doc_max_chunk_tokens, settings.doc_embed_max_tokens),
            max_chars=min(settings.doc_max_chars_per_chunk, settings.doc_embed_max_chars),
            overlap=settings.doc_chunk_overlap,
            max_chunks=settings.doc_max_chunks,
        )
        embeddings = embed_texts(settings, [chunk["text"] for chunk in chunks])
        now = datetime.now(UTC)
        documents: list[MongoDocument] = [
            {
                **chunk,
                "embedding": embedding,
                "embedding_model": settings.embed_model,
                "user_id": user_id,
                "document_id": document_id,
                "filename": filename,
                "created_at": now,
            }
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]
        db.document_chunks.insert_many(documents)
        mark_document_ready(
            db, user_id=user_id, document_id=document_id, pages=len(pages), total_chunks=len(chunks)
        )
    except (InvalidPDF, InvalidChunkCount) as exc:
        error = str(exc)
    except OllamaError:
        error = "Document embedding failed. Check that the configured Ollama model is available."
    except PyMongoError:
        logger.warning("document_index_write_failed")
        error = "Document indexing could not be completed."
    else:
        return {
            "document_id": document_id,
            "status": "ready",
            "pages": len(pages),
            "chunks": len(chunks),
        }

    mark_document_failed(db, user_id=user_id, document_id=document_id, error=error)
    return {"document_id": document_id, "status": "failed", "error": error}
