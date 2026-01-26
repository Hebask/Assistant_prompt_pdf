import os
from dotenv import load_dotenv

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "")
MONGODB_DB = os.getenv("MONGODB_DB", "assistant_db")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-r1")

# Embeddings (documents)
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Document retrieval defaults
DOC_TOP_K = int(os.getenv("DOC_TOP_K", "5"))
DOC_CHUNKS_FETCH_LIMIT = int(os.getenv("DOC_CHUNKS_FETCH_LIMIT", "5000"))

# Chunking
DOC_MAX_CHUNK_TOKENS = int(os.getenv("DOC_MAX_CHUNK_TOKENS", "800"))
DOC_CHUNK_OVERLAP = int(os.getenv("DOC_CHUNK_OVERLAP", "120"))
DOC_MAX_CHARS_PER_CHUNK = int(os.getenv("DOC_MAX_CHARS_PER_CHUNK", "8000"))

# Embedding clamps (safety)
DOC_EMBED_MAX_TOKENS = int(os.getenv("DOC_EMBED_MAX_TOKENS", "80"))
DOC_EMBED_MAX_CHARS = int(os.getenv("DOC_EMBED_MAX_CHARS", "1200"))

DEFAULT_ASSISTANT_ROLE = os.getenv("DEFAULT_ASSISTANT_ROLE", "Assistant")

if not MONGODB_URI:
    raise RuntimeError("Missing MONGODB_URI in .env")
