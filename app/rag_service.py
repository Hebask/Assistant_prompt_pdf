from __future__ import annotations

from typing import Any, Dict, List, Optional

from .config import DOC_CHUNKS_FETCH_LIMIT, DOC_TOP_K
from .embed_client import embed_text
from .similarity import cosine_similarity
from .doc_repo import fetch_user_chunks
from .ollama_client import call_ollama_chat


def retrieve_top_chunks_across_user_docs(
    user_id: str,
    query: str,
    top_k: int = DOC_TOP_K,
) -> List[Dict[str, Any]]:
    q_emb = embed_text(query)
    if q_emb is None:
        return []

    chunks = fetch_user_chunks(user_id=user_id, limit=DOC_CHUNKS_FETCH_LIMIT)
    scored: list[tuple[float, Dict[str, Any]]] = []
    for c in chunks:
        emb = c.get("embedding")
        if not emb:
            continue
        score = cosine_similarity(q_emb, emb)
        scored.append((score, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[: max(1, int(top_k or DOC_TOP_K))]]


def answer_from_user_pdfs(
    *, user_id: str, question: str, top_k: Optional[int] = None
) -> Dict[str, Any]:
    """Return {found, answer, citations, snippets, confidence}."""
    k = int(top_k or DOC_TOP_K)
    top = retrieve_top_chunks_across_user_docs(user_id=user_id, query=question, top_k=k)

    snippets: List[Dict[str, Any]] = []
    snippet_lines: List[str] = []
    for i, c in enumerate(top, start=1):
        filename = c.get("filename", "unknown.pdf")
        page = c.get("page")
        chunk_index = c.get("chunk_index")
        text = c.get("text", "")
        snippets.append(
            {
                "snippet": i,
                "filename": filename,
                "page": page,
                "chunk_index": chunk_index,
                "text": text,
            }
        )
        snippet_lines.append(
            f"[Snippet {i} | {filename} | Page {page} | Chunk {chunk_index}]\n{text}"
        )

    context_block = "\n\n".join(snippet_lines) if snippet_lines else "No relevant text found."

    messages = [
        {
            "role": "system",
            "content": (
                "You are a document-grounded assistant. "
                "Answer using ONLY the provided PDF snippets. "
                "If the answer is not present in the snippets, say you cannot find it in the user documents. "
                "Do not invent citations."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{question}\n\nPDF Snippets:\n{context_block}\n\n"
                "When you use information, cite it like: (Snippet 2, filename, Page X)."
            ),
        },
    ]

    resp = call_ollama_chat(messages=messages, tools=None)
    answer = ((resp.get("message") or {}).get("content") or "").strip()

    found = bool(top) and ("cannot find" not in answer.lower()) and ("not present" not in answer.lower())
    confidence = "high" if len(top) >= 3 else "medium" if len(top) >= 1 else "low"

    citations = [
        {"filename": s["filename"], "page": s["page"], "chunk_index": s["chunk_index"], "snippet": s["snippet"]}
        for s in snippets
    ]

    return {
        "found": found,
        "answer": answer,
        "citations": citations,
        "snippets": snippets,
        "confidence": confidence,
    }
