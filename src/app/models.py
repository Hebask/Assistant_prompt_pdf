from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

UserId = Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"\S")]
Prompt = Annotated[str, StringConstraints(min_length=1, max_length=4000, pattern=r"\S")]
Role = Annotated[str, StringConstraints(min_length=1, max_length=120, pattern=r"\S")]
TopK = Annotated[int, Field(ge=1, le=20)]
DocumentMode = Literal["auto", "always", "never"]


class ChatRequest(BaseModel):
    user_id: UserId
    message: Prompt
    system_prompt: str | None = Field(default=None, max_length=4000)
    use_documents: DocumentMode | None = "auto"
    doc_top_k: TopK | None = None

    @field_validator("use_documents", mode="before")
    @classmethod
    def normalize_mode(cls, value: object) -> object:
        if isinstance(value, str):
            mode = value.strip().lower()
            return mode if mode in {"always", "never"} else "auto"
        return value


class ChatResponse(BaseModel):
    answer: str


class AdminRoleRequest(BaseModel):
    user_id: UserId
    role: Role
    locked: bool = True


class UploadDocItem(BaseModel):
    document_id: str
    filename: str
    status: str
    pages: int | None = None
    chunks: int | None = None
    error: str | None = None


class UploadDocsResponse(BaseModel):
    items: list[UploadDocItem]


class AskUserDocsRequest(BaseModel):
    user_id: UserId
    question: Prompt
    top_k: TopK | None = None


class Citation(BaseModel):
    filename: str
    page: int
    chunk_index: int
    snippet: int


class AskUserDocsResponse(BaseModel):
    found: bool
    answer: str
    citations: list[Citation]
    confidence: str
