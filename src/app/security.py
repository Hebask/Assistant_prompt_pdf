from __future__ import annotations

from collections import deque
from collections.abc import Callable
from math import ceil
from secrets import compare_digest
from threading import Lock
from time import monotonic

from fastapi import HTTPException
from fastapi.security import APIKeyHeader
from pydantic import SecretStr
from starlette.datastructures import Headers
from starlette.formparsers import MultiPartException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

UPLOAD_BODY_TOO_LARGE = "Upload request exceeds the byte limit."
OPERATOR_HEADER = APIKeyHeader(name="X-API-Key", scheme_name="OperatorKey", auto_error=False)
ADMIN_HEADER = APIKeyHeader(name="X-API-Key", scheme_name="AdminKey", auto_error=False)


def check_key(candidate: str | None, expected: SecretStr) -> None:
    if not candidate or not compare_digest(
        candidate.encode("utf-8"), expected.get_secret_value().encode("utf-8")
    ):
        raise HTTPException(
            status_code=401,
            detail="A valid API key is required.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


class RateLimiter:
    """Sliding window shared by one application process."""

    def __init__(self, limit: int, clock: Callable[[], float] = monotonic) -> None:
        self.limit = limit
        self.clock = clock
        self.accepted: deque[float] = deque()
        self.lock = Lock()

    def check(self) -> None:
        with self.lock:
            now = self.clock()
            while self.accepted and self.accepted[0] <= now - 60:
                self.accepted.popleft()
            if len(self.accepted) >= self.limit:
                retry_after = ceil(60 - (now - self.accepted[0]))
                raise HTTPException(
                    status_code=429,
                    detail="Request rate limit reached.",
                    headers={"Retry-After": str(retry_after)},
                )
            self.accepted.append(now)


class UploadBodyLimit:
    """Bound multipart input before it can be fully parsed or spooled."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        path = scope["path"].removeprefix(scope.get("root_path", "")).rstrip("/")
        if path not in {"/documents/upload", "/documents/upload-multiple"}:
            await self.app(scope, receive, send)
            return

        settings = scope["app"].state.services.settings
        files = settings.max_upload_files if path.endswith("-multiple") else 1
        budget = settings.doc_max_pdf_bytes * files + 64 * 1024
        content_length = Headers(scope=scope).get("content-length")
        if content_length is not None and (
            not content_length.isascii() or not content_length.isdecimal()
        ):
            response = JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)
            await response(scope, receive, send)
            return
        if content_length and (len(content_length) > 16 or int(content_length) > budget):
            response = JSONResponse({"detail": UPLOAD_BODY_TOO_LARGE}, status_code=413)
            await response(scope, receive, send)
            return

        received = 0
        exceeded = False

        async def bounded_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            received += len(message.get("body", b""))
            if received > budget:
                exceeded = True
                # Starlette closes the files it has opened if multipart parsing fails.
                raise MultiPartException(UPLOAD_BODY_TOO_LARGE)
            return message

        async def bounded_send(message: Message) -> None:
            if exceeded and message["type"] == "http.response.start":
                message = {**message, "status": 413}
            await send(message)

        await self.app(scope, bounded_receive, bounded_send)
