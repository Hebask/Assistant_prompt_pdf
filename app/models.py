from pydantic import BaseModel
from typing import List, Optional

class ChatRequest(BaseModel):
    user_id: str
    message: str
    system_prompt: Optional[str] = None
    use_documents: Optional[str] = "auto"  # auto|always|never
    doc_top_k: Optional[int] = None

class ChatResponse(BaseModel):
    answer: str

class AdminRoleRequest(BaseModel):
    user_id: str
    role: str
    locked: bool = True


class UploadDocItem(BaseModel):
    document_id: str
    filename: str
    status: str
    pages: Optional[int] = None
    chunks: Optional[int] = None
    error: Optional[str] = None


class UploadDocsResponse(BaseModel):
    items: List[UploadDocItem]


class AskUserDocsRequest(BaseModel):
    user_id: str
    question: str
    top_k: Optional[int] = None


class AskUserDocsResponse(BaseModel):
    found: bool
    answer: str
    citations: List[dict]
    confidence: str