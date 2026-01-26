from pymongo import MongoClient
from .config import MONGODB_URI, MONGODB_DB

mongo_client = MongoClient(MONGODB_URI)
db = mongo_client[MONGODB_DB]

memory_col = db["user_memory"]
history_col = db["chat_history"]
admin_roles_col = db["admin_roles"]

# Documents / RAG
documents_col = db["documents"]
document_chunks_col = db["document_chunks"]

memory_col.create_index([("user_id", 1), ("key", 1)], unique=True)
history_col.create_index([("user_id", 1), ("created_at", -1)])
admin_roles_col.create_index([("user_id", 1)], unique=True)

documents_col.create_index([("user_id", 1), ("created_at", -1)])
document_chunks_col.create_index([("user_id", 1), ("document_id", 1)])
document_chunks_col.create_index([("user_id", 1)])
