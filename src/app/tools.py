import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from .doc_repo import list_documents

if TYPE_CHECKING:
    from .db import AppDatabase

MAX_ROLE_LENGTH = 120
MAX_HISTORY_CONTENT = 1_200
MAX_MEMORY_VALUE = 1_200


def get_forced_role(db: "AppDatabase", user_id: str, default_role: str) -> str:
    admin = db["admin_roles"].find_one({"user_id": user_id, "locked": True}, {"role": 1})
    if admin and isinstance(admin.get("role"), str) and admin["role"].strip():
        return str(admin["role"])[:MAX_ROLE_LENGTH]

    memory = db["user_memory"].find_one({"user_id": user_id, "key": "assistant_role"}, {"value": 1})
    if memory and isinstance(memory.get("value"), str) and memory["value"].strip():
        return str(memory["value"])[:MAX_ROLE_LENGTH]
    return default_role


def tool_memory_search(
    db: "AppDatabase", user_id: str, query: str, limit: int = 5
) -> dict[str, Any]:
    match = {"$regex": re.escape(query), "$options": "i"}
    memories = (
        db["user_memory"]
        .find(
            {"user_id": user_id, "$or": [{"key": match}, {"value": match}]},
            {"_id": 0, "key": 1, "value": 1, "updated_at": 1},
        )
        .limit(limit)
    )
    items = [
        {
            **memory,
            "key": str(memory.get("key", ""))[:80],
            "value": str(memory.get("value", ""))[:MAX_MEMORY_VALUE],
        }
        for memory in memories
    ]
    return {"count": len(items), "items": items}


def tool_memory_upsert(db: "AppDatabase", user_id: str, key: str, value: str) -> dict[str, Any]:
    if key.casefold() == "assistant_role":
        return {"ok": False, "error": "Use the role tool to change the assistant role."}
    db["user_memory"].update_one(
        {"user_id": user_id, "key": key},
        {"$set": {"value": value, "updated_at": datetime.now(UTC)}},
        upsert=True,
    )
    return {"ok": True}


def tool_history_fetch(db: "AppDatabase", user_id: str, limit: int = 10) -> dict[str, Any]:
    items = list(
        db["chat_history"]
        .find({"user_id": user_id}, {"_id": 0, "role": 1, "content": 1, "created_at": 1})
        .sort("created_at", -1)
        .limit(limit)
    )
    for item in items:
        item["content"] = str(item.get("content", ""))[:MAX_HISTORY_CONTENT]
    return {"count": len(items), "items": list(reversed(items))}


def tool_role_set(db: "AppDatabase", user_id: str, role: str) -> dict[str, Any]:
    if db["admin_roles"].find_one({"user_id": user_id, "locked": True}, {"_id": 1}):
        return {"ok": False, "error": "Role is locked by admin."}

    db["user_memory"].update_one(
        {"user_id": user_id, "key": "assistant_role"},
        {"$set": {"value": role, "updated_at": datetime.now(UTC)}},
        upsert=True,
    )
    return {"ok": True, "role": role}


def tool_documents_list(db: "AppDatabase", user_id: str, limit: int = 25) -> dict[str, Any]:
    items = [
        {
            "document_id": doc.get("_id"),
            "filename": doc.get("filename"),
            "status": doc.get("status"),
            "pages": doc.get("pages"),
            "total_chunks": doc.get("total_chunks"),
        }
        for doc in list_documents(db, user_id=user_id, limit=limit)
    ]
    return {"count": len(items), "items": items}
