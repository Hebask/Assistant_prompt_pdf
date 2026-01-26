from fastapi import FastAPI, File, UploadFile, HTTPException
from datetime import datetime
from typing import List

from .models import (
    ChatRequest,
    ChatResponse,
    AdminRoleRequest,
    UploadDocsResponse,
    UploadDocItem,
    AskUserDocsRequest,
    AskUserDocsResponse,
)
from .agent import agent_loop, save_history
from .db import admin_roles_col, history_col

from .doc_service import upload_pdf_and_index
from .doc_repo import list_documents
from .rag_service import answer_from_user_pdfs

app = FastAPI(title="Ollama + MongoDB Atlas Role-Based Agent (Modular)")

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    save_history(req.user_id,"user",req.message,meta={"system_prompt": req.system_prompt} if req.system_prompt else None)

    answer = agent_loop(
        req.user_id,
        req.message,
        system_prompt=req.system_prompt,
        use_documents=req.use_documents or "auto",
        doc_top_k=req.doc_top_k,
    )
    save_history(req.user_id, "assistant", answer)
    return ChatResponse(answer=answer)


@app.post("/documents/upload", response_model=UploadDocsResponse)
async def upload_document(user_id: str, file: UploadFile = File(...)):
    if not file:
        raise HTTPException(status_code=400, detail="No file provided")
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported in v1")

    data = await file.read()
    res = upload_pdf_and_index(user_id=user_id, filename=file.filename, content_type=file.content_type or "application/pdf", pdf_bytes=data)
    item = UploadDocItem(
        document_id=res["document_id"],
        filename=file.filename,
        status=res.get("status", "unknown"),
        pages=res.get("pages"),
        chunks=res.get("chunks"),
        error=res.get("error"),
    )
    return UploadDocsResponse(items=[item])


@app.post("/documents/upload-multiple", response_model=UploadDocsResponse)
async def upload_documents(user_id: str, files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    items: List[UploadDocItem] = []
    for f in files:
        if f.content_type not in ("application/pdf", "application/octet-stream"):
            items.append(
                UploadDocItem(
                    document_id="",
                    filename=f.filename,
                    status="failed",
                    error="Only PDF files are supported in v1",
                )
            )
            continue
        data = await f.read()
        res = upload_pdf_and_index(user_id=user_id, filename=f.filename, content_type=f.content_type or "application/pdf", pdf_bytes=data)
        items.append(
            UploadDocItem(
                document_id=res.get("document_id", ""),
                filename=f.filename,
                status=res.get("status", "unknown"),
                pages=res.get("pages"),
                chunks=res.get("chunks"),
                error=res.get("error"),
            )
        )
    return UploadDocsResponse(items=items)


@app.get("/documents/{user_id}")
def documents_list(user_id: str):
    docs = list_documents(user_id=user_id)
    # normalize ids
    for d in docs:
        d["document_id"] = d.pop("_id", None)
    return {"items": docs}


@app.post("/documents/ask", response_model=AskUserDocsResponse)
def documents_ask(req: AskUserDocsRequest):
    res = answer_from_user_pdfs(user_id=req.user_id, question=req.question, top_k=req.top_k)
    return AskUserDocsResponse(
        found=bool(res.get("found")),
        answer=str(res.get("answer") or ""),
        citations=list(res.get("citations") or []),
        confidence=str(res.get("confidence") or "low"),
    )

@app.post("/admin/role")
def set_admin_role(req: AdminRoleRequest):
    admin_roles_col.update_one(
        {"user_id": req.user_id},
        {"$set": {"role": req.role, "locked": req.locked, "updated_at": datetime.utcnow()}},
        upsert=True
    )
    return {"ok": True}

@app.get("/history/{user_id}")
def get_history(user_id: str, limit: int = 50):
    docs = list(
        history_col.find({"user_id": user_id})
        .sort("created_at", -1)
        .limit(limit)
    )
    for d in docs:
        d["_id"] = str(d["_id"])
        if "created_at" in d:
            d["created_at"] = str(d["created_at"])
    return {"items": list(reversed(docs))}
