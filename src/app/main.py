from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from time import monotonic
from typing import Annotated, Any, cast

import httpx
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Security, UploadFile
from pymongo.errors import PyMongoError
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response

from .agent import agent_loop, save_history
from .config import Settings
from .db import HISTORY_SORT, AppDatabase, AppMongoClient, create_mongo_client, ensure_indexes
from .doc_repo import list_documents
from .doc_service import display_filename, upload_pdf_and_index
from .models import (
    AdminRoleRequest,
    AskUserDocsRequest,
    AskUserDocsResponse,
    ChatRequest,
    ChatResponse,
    UploadDocItem,
    UploadDocsResponse,
    UserId,
)
from .ollama_client import OllamaError
from .rag_service import answer_from_user_pdfs
from .security import ADMIN_HEADER, OPERATOR_HEADER, RateLimiter, UploadBodyLimit, check_key

logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class Services:
    settings: Settings
    db: AppDatabase
    rate_limiter: RateLimiter


def get_services(request: Request) -> Services:
    return cast(Services, request.app.state.services)


AppServices = Annotated[Services, Depends(get_services)]


def require_operator(
    key: Annotated[str | None, Security(OPERATOR_HEADER)], services: AppServices
) -> None:
    check_key(key, services.settings.operator_api_key)


def require_admin(
    key: Annotated[str | None, Security(ADMIN_HEADER)], services: AppServices
) -> None:
    check_key(key, services.settings.admin_api_key)


def require_model_budget(
    services: AppServices, _: Annotated[None, Depends(require_operator)]
) -> None:
    services.rate_limiter.check()


def check_ollama_models(settings: Settings) -> bool:
    try:
        response = httpx.get(
            f"{settings.ollama_url}/api/tags",
            timeout=min(3, settings.ollama_timeout_seconds),
            trust_env=False,
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return False

    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return False
    available = {
        name
        for item in models
        if isinstance(item, dict) and isinstance(name := item.get("name"), str)
    }
    required = {
        name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"
        for name in (settings.ollama_model, settings.embed_model)
    }
    return required.issubset(available)


async def index_upload(user_id: str, file: UploadFile, services: Services) -> UploadDocItem:
    content_type = file.content_type
    if content_type not in {"application/pdf", "application/octet-stream"}:
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    data = await file.read(services.settings.doc_max_pdf_bytes + 1)
    if len(data) > services.settings.doc_max_pdf_bytes:
        raise HTTPException(status_code=413, detail="PDF exceeds the per-file byte limit.")

    filename = display_filename(file.filename or "")
    result = await run_in_threadpool(
        upload_pdf_and_index,
        db=services.db,
        settings=services.settings,
        user_id=user_id,
        filename=filename,
        content_type=content_type,
        pdf_bytes=data,
    )
    return UploadDocItem(filename=filename, **result)


def create_app(
    settings: Settings | None = None,
    *,
    mongo_factory: Callable[[Settings], AppMongoClient] = create_mongo_client,
    ollama_ready: Callable[[Settings], bool] = check_ollama_models,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        # BaseSettings supplies required fields from the environment and .env at runtime.
        resolved = settings or Settings()  # type: ignore[call-arg]
        client: AppMongoClient | None = None
        try:
            try:
                client = await run_in_threadpool(mongo_factory, resolved)
                db = client[resolved.mongodb_db]
                await run_in_threadpool(ensure_indexes, db)
            except PyMongoError:
                raise RuntimeError(
                    "Could not initialize MongoDB collections and indexes."
                ) from None

            application.state.services = Services(
                resolved, db, RateLimiter(resolved.rate_limit_per_minute)
            )
            yield
        finally:
            if client is not None:
                await run_in_threadpool(client.close)

    application = FastAPI(
        title="Local Ollama Document Assistant", version="0.1.0", lifespan=lifespan
    )
    application.add_middleware(UploadBodyLimit)

    @application.middleware("http")
    async def record_request(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = monotonic()
        response = await call_next(request)
        route = getattr(request.scope.get("route"), "path", "unmatched")
        logger.info(
            "%s",
            json.dumps(
                {
                    "event": "request.completed",
                    "method": request.method,
                    "route": route,
                    "status_code": response.status_code,
                    "duration_ms": round((monotonic() - start) * 1000, 2),
                }
            ),
        )
        return response

    @application.exception_handler(OllamaError)
    async def handle_ollama_error(_: Request, _error: OllamaError) -> JSONResponse:
        return JSONResponse({"detail": "Ollama could not complete the request."}, status_code=502)

    @application.exception_handler(PyMongoError)
    async def handle_database_error(_: Request, _error: PyMongoError) -> JSONResponse:
        return JSONResponse({"detail": "MongoDB could not complete the request."}, status_code=503)

    @application.get("/health", tags=["Operations"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready", tags=["Operations"])
    def ready(services: AppServices) -> JSONResponse:
        try:
            services.db.command("ping")
            mongo_ok = True
        except PyMongoError:
            mongo_ok = False
        ollama_ok = ollama_ready(services.settings)
        healthy = mongo_ok and ollama_ok
        return JSONResponse(
            {
                "status": "ready" if healthy else "not_ready",
                "checks": {
                    "mongo": "ok" if mongo_ok else "unavailable",
                    "ollama": "ok" if ollama_ok else "unavailable",
                },
            },
            status_code=200 if healthy else 503,
        )

    @application.post(
        "/chat", response_model=ChatResponse, dependencies=[Depends(require_model_budget)]
    )
    def chat(req: ChatRequest, services: AppServices) -> ChatResponse:
        answer = agent_loop(
            settings=services.settings,
            db=services.db,
            user_id=req.user_id,
            user_message=req.message,
            system_prompt=req.system_prompt,
            use_documents=req.use_documents,
            doc_top_k=req.doc_top_k,
        )
        meta = {"system_prompt": req.system_prompt} if req.system_prompt else None
        save_history(services.db, req.user_id, "user", req.message, meta=meta)
        save_history(services.db, req.user_id, "assistant", answer)
        return ChatResponse(answer=answer)

    @application.post(
        "/documents/upload",
        response_model=UploadDocsResponse,
        dependencies=[Depends(require_model_budget)],
    )
    async def upload_document(
        user_id: UserId, file: Annotated[UploadFile, File()], services: AppServices
    ) -> UploadDocsResponse:
        return UploadDocsResponse(items=[await index_upload(user_id, file, services)])

    @application.post(
        "/documents/upload-multiple",
        response_model=UploadDocsResponse,
        dependencies=[Depends(require_model_budget)],
    )
    async def upload_documents(
        user_id: UserId, files: Annotated[list[UploadFile], File()], services: AppServices
    ) -> UploadDocsResponse:
        if len(files) > services.settings.max_upload_files:
            raise HTTPException(status_code=413, detail="Too many files in one upload.")
        items: list[UploadDocItem] = []
        for file in files:
            try:
                item = await index_upload(user_id, file, services)
            except HTTPException as error:
                item = UploadDocItem(
                    document_id="",
                    filename=display_filename(file.filename or ""),
                    status="failed",
                    error=str(error.detail),
                )
            items.append(item)
        return UploadDocsResponse(items=items)

    @application.get("/documents/{user_id}", dependencies=[Depends(require_operator)])
    def documents_list(user_id: UserId, services: AppServices) -> dict[str, list[dict[str, Any]]]:
        docs = list_documents(services.db, user_id=user_id)
        for doc in docs:
            doc_id = doc.pop("_id", None)
            if doc_id is not None:
                doc["document_id"] = str(doc_id)
        return {"items": docs}

    @application.post(
        "/documents/ask",
        response_model=AskUserDocsResponse,
        dependencies=[Depends(require_model_budget)],
    )
    def documents_ask(req: AskUserDocsRequest, services: AppServices) -> AskUserDocsResponse:
        result = answer_from_user_pdfs(
            db=services.db,
            settings=services.settings,
            user_id=req.user_id,
            question=req.question,
            top_k=req.top_k,
        )
        return AskUserDocsResponse.model_validate(result)

    @application.post("/admin/role", dependencies=[Depends(require_admin)])
    def set_admin_role(req: AdminRoleRequest, services: AppServices) -> dict[str, bool]:
        services.db.admin_roles.update_one(
            {"user_id": req.user_id},
            {"$set": {"role": req.role, "locked": req.locked, "updated_at": datetime.now(UTC)}},
            upsert=True,
        )
        return {"ok": True}

    @application.get("/history/{user_id}", dependencies=[Depends(require_operator)])
    def get_history(
        user_id: UserId, services: AppServices, limit: Annotated[int, Query(ge=1, le=100)] = 50
    ) -> dict[str, list[dict[str, Any]]]:
        docs = list(
            services.db.chat_history.find({"user_id": user_id}).sort(HISTORY_SORT).limit(limit)
        )
        for doc in docs:
            doc["_id"] = str(doc["_id"])
            if "created_at" in doc:
                doc["created_at"] = str(doc["created_at"])
        return {"items": list(reversed(docs))}

    return application


app = create_app()
