TOOL_POLICY_PROMPT = """
Tool-use policy:
- You MAY answer directly if you are confident.
- Use memory_search if stored user memory is relevant.
- Use history_fetch if prior conversation context is needed.
- If the user asks about uploaded documents/PDFs/files/attachments (e.g., "in the PDF", "from the file", "attached"), or if answering would be more accurate by checking user documents, call the documents_ask tool.
- If documents_ask returns found=false, fall back to memory_search or answer normally, and be explicit that the documents did not contain the answer.
- Never fabricate document citations. Only cite what documents_ask returns.
""".strip()


DOCUMENT_KEYWORDS = (
    "pdf",
    "document",
    "file",
    "attachment",
    "attached",
    "upload",
    "uploaded",
)
