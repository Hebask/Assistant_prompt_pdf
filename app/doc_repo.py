from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from bson import ObjectId

from .db import documents_col, document_chunks_col


def _utc_now() -> datetime:
    return datetime.utcnow()


def create_document(user_id: str, filename: str, content_type: str) -> str:
    res = documents_col.insert_one(
        {
            "user_id": user_id,
            "filename": filename,
            "content_type": content_type,
            "status": "processing",
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
        }
    )
    return str(res.inserted_id)


def mark_document_ready(document_id: str, pages: int, total_chunks: int) -> None:
    documents_col.update_one(
        {"_id": ObjectId(document_id)},
        {
            "$set": {
                "status": "ready",
                "pages": pages,
                "total_chunks": total_chunks,
                "updated_at": _utc_now(),
            }
        },
    )


def mark_document_failed(document_id: str, error: str) -> None:
    documents_col.update_one(
        {"_id": ObjectId(document_id)},
        {
            "$set": {
                "status": "failed",
                "error": error,
                "updated_at": _utc_now(),
            }
        },
    )


def list_documents(user_id: str) -> List[Dict[str, Any]]:
    docs = list(documents_col.find({"user_id": user_id}).sort("created_at", -1))
    for d in docs:
        d["_id"] = str(d["_id"])
    return docs


def insert_chunks(
    *,
    user_id: str,
    document_id: str,
    filename: str,
    chunks: List[Dict[str, Any]],
) -> None:
    if not chunks:
        return
    docs = []
    now = _utc_now()
    for c in chunks:
        docs.append(
            {
                "user_id": user_id,
                "document_id": document_id,
                "filename": filename,
                "page": int(c.get("page", 0) or 0),
                "chunk_index": int(c.get("chunk_index", 0) or 0),
                "text": c.get("text", ""),
                "embedding": c.get("embedding"),
                "created_at": now,
            }
        )
    document_chunks_col.insert_many(docs)


def fetch_user_chunks(user_id: str, limit: int) -> List[Dict[str, Any]]:
    return list(
        document_chunks_col.find({"user_id": user_id}, {"_id": 0}).limit(limit)
    )


def user_has_ready_documents(user_id: str) -> bool:
    return (
        documents_col.count_documents({"user_id": user_id, "status": "ready"}, limit=1)
        > 0
    )
