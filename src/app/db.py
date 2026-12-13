from __future__ import annotations

from typing import Any

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database

from .config import Settings

MongoDocument = dict[str, Any]
AppDatabase = Database[MongoDocument]
AppMongoClient = MongoClient[MongoDocument]
HISTORY_SORT = [("created_at", DESCENDING), ("_id", DESCENDING)]


def create_mongo_client(settings: Settings) -> AppMongoClient:
    return MongoClient(
        settings.mongodb_uri.get_secret_value(),
        connect=False,
        serverSelectionTimeoutMS=3_000,
        timeoutMS=10_000,
        tz_aware=True,
    )


def ensure_indexes(db: AppDatabase) -> None:
    db.user_memory.create_index([("user_id", ASCENDING), ("key", ASCENDING)], unique=True)
    db.chat_history.create_index([("user_id", ASCENDING), *HISTORY_SORT])
    db.admin_roles.create_index([("user_id", ASCENDING)], unique=True)
    db.documents.create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
    db.document_chunks.create_index([("user_id", ASCENDING), ("document_id", ASCENDING)])
