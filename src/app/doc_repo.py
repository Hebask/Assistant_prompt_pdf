from datetime import UTC, datetime

from bson import ObjectId
from pymongo.command_cursor import CommandCursor

from .db import AppDatabase, MongoDocument

LEGACY_EMBEDDING_MODELS = ("nomic-embed-text", "nomic-embed-text:latest", "nomic-embed-text:v1.5")


def create_document(db: AppDatabase, *, user_id: str, filename: str, content_type: str) -> str:
    now = datetime.now(UTC)
    result = db.documents.insert_one(
        {
            "user_id": user_id,
            "filename": filename,
            "content_type": content_type,
            "status": "processing",
            "created_at": now,
            "updated_at": now,
        }
    )
    return str(result.inserted_id)


def _processing_document(user_id: str, document_id: str) -> MongoDocument:
    return {"_id": ObjectId(document_id), "user_id": user_id, "status": "processing"}


def mark_document_ready(
    db: AppDatabase, *, user_id: str, document_id: str, pages: int, total_chunks: int
) -> None:
    db.documents.update_one(
        _processing_document(user_id, document_id),
        {
            "$set": {
                "status": "ready",
                "pages": pages,
                "total_chunks": total_chunks,
                "updated_at": datetime.now(UTC),
            }
        },
    )


def mark_document_failed(db: AppDatabase, *, user_id: str, document_id: str, error: str) -> None:
    result = db.documents.update_one(
        _processing_document(user_id, document_id),
        {"$set": {"status": "failed", "error": error, "updated_at": datetime.now(UTC)}},
    )
    if result.modified_count:
        db.document_chunks.delete_many({"user_id": user_id, "document_id": document_id})


def list_documents(db: AppDatabase, *, user_id: str, limit: int = 100) -> list[MongoDocument]:
    docs = list(db.documents.find({"user_id": user_id}).sort("created_at", -1).limit(limit))
    for doc in docs:
        doc["_id"] = str(doc["_id"])
    return docs


def fetch_user_chunks(
    db: AppDatabase, *, user_id: str, embedding_model: str, limit: int
) -> CommandCursor[MongoDocument]:
    compatible_models: list[str | None] = [embedding_model]
    if embedding_model in LEGACY_EMBEDDING_MODELS:
        compatible_models = [*LEGACY_EMBEDDING_MODELS, None]
    return db.document_chunks.aggregate(
        [
            {"$match": {"user_id": user_id, "embedding_model": {"$in": compatible_models}}},
            {"$sort": {"_id": -1}},
            {
                "$set": {
                    "document_object_id": {
                        "$convert": {"input": "$document_id", "to": "objectId", "onError": None}
                    }
                }
            },
            {
                "$lookup": {
                    "from": "documents",
                    "localField": "document_object_id",
                    "foreignField": "_id",
                    "as": "document",
                }
            },
            {"$match": {"document": {"$elemMatch": {"user_id": user_id, "status": "ready"}}}},
            {"$limit": limit},
            {
                "$project": {
                    "_id": 0,
                    "filename": 1,
                    "page": 1,
                    "chunk_index": 1,
                    "text": 1,
                    "embedding": 1,
                }
            },
        ],
    )


def user_has_ready_documents(db: AppDatabase, *, user_id: str) -> bool:
    return db.documents.count_documents({"user_id": user_id, "status": "ready"}, limit=1) > 0
