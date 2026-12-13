from datetime import UTC, datetime

import httpx
import mongomock
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from pymongo.errors import OperationFailure

from app import main
from app.config import Settings
from app.ollama_client import OllamaError
from app.security import RateLimiter

OPERATOR = "synthetic-operator-value-for-tests"
ADMIN = "synthetic-admin-value-for-tests"
AUTH = {"X-API-Key": OPERATOR}
ADMIN_AUTH = {"X-API-Key": ADMIN}
CHAT = {"user_id": "sample", "message": "Hello", "use_documents": "never"}


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        mongodb_uri="mongodb://127.0.0.1:27017",
        mongodb_db="app_fixture",
        operator_api_key=OPERATOR,
        admin_api_key=ADMIN,
        doc_max_pdf_bytes=1024,
        max_upload_files=2,
    )


@pytest.fixture
def mongo():
    return mongomock.MongoClient(tz_aware=True)


@pytest.fixture
def client(settings, mongo):
    app = main.create_app(settings, mongo_factory=lambda _: mongo, ollama_ready=lambda _: True)
    with TestClient(app) as running:
        yield running


def test_readiness_and_liveness(client):
    assert client.get("/health").json() == {"status": "ok"}
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"mongo": "ok", "ollama": "ok"}}


def test_readiness_reports_missing_models(settings, mongo):
    app = main.create_app(settings, mongo_factory=lambda _: mongo, ollama_ready=lambda _: False)
    with TestClient(app) as client:
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["checks"] == {"mongo": "ok", "ollama": "unavailable"}
        assert client.get("/health").status_code == 200


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        ([{"name": "qwen2.5:0.5b"}, {"name": "nomic-embed-text:v1.5"}], True),
        ([{"name": "qwen2.5:0.5b"}], False),
        ("unexpected", False),
    ],
)
def test_ollama_tags_check(settings, monkeypatch, models, expected):
    def fake_get(url, **kwargs):
        assert url.endswith("/api/tags")
        assert kwargs["timeout"] <= 3
        return httpx.Response(200, json={"models": models}, request=httpx.Request("GET", url))

    monkeypatch.setattr(main.httpx, "get", fake_get)
    assert main.check_ollama_models(settings) is expected


def test_auth_keys_are_separate_and_roles_persist(client, mongo, settings):
    assert client.get("/history/sample").status_code == 401
    assert client.get("/history/sample", headers=ADMIN_AUTH).status_code == 401
    assert client.get("/history/sample", headers=AUTH).json() == {"items": []}
    payload = {"user_id": "sample", "role": "Tutor"}
    assert client.post("/admin/role", json=payload, headers=AUTH).status_code == 401
    assert client.post("/admin/role", json=payload, headers=ADMIN_AUTH).json() == {"ok": True}
    stored = mongo[settings.mongodb_db].admin_roles.find_one({"user_id": "sample"})
    assert stored["role"] == "Tutor"
    assert stored["locked"] is True
    schema = client.get("/openapi.json").json()
    assert schema["paths"]["/admin/role"]["post"]["security"] == [{"AdminKey": []}]
    assert schema["paths"]["/documents/ask"]["post"]["security"] == [{"OperatorKey": []}]


def test_configuration_error_hides_supplied_keys(monkeypatch):
    invalid_config = "sensitive-value"
    monkeypatch.setenv("MONGODB_URI", "mongodb://127.0.0.1:27017")
    monkeypatch.setenv("ADMIN_API_KEY", ADMIN)
    monkeypatch.setenv("OPERATOR_API_KEY", invalid_config)
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None)
    assert invalid_config not in str(error.value)


def test_opaque_namespace_limits_and_chronology(client, mongo, settings):
    db = mongo[settings.mongodb_db]
    db.chat_history.insert_many(
        [
            {
                "user_id": "sample",
                "content": "first",
                "created_at": datetime(2026, 1, 1, tzinfo=UTC),
            },
            {
                "user_id": "other",
                "content": "hidden",
                "created_at": datetime(2026, 1, 2, tzinfo=UTC),
            },
            {
                "user_id": "sample",
                "content": "last",
                "created_at": datetime(2026, 1, 3, tzinfo=UTC),
            },
        ]
    )
    response = client.get("/history/sample", headers=AUTH).json()
    assert [item["content"] for item in response["items"]] == ["first", "last"]
    assert len(client.get("/history/sample?limit=1", headers=AUTH).json()["items"]) == 1
    assert client.get("/history/sample?limit=-1", headers=AUTH).status_code == 422
    assert client.get(f"/documents/{'s' * 129}", headers=AUTH).status_code == 422


def test_chat_writes_history_after_a_successful_reply(client, monkeypatch):
    def fake_agent(**arguments):
        assert arguments["use_documents"] == "never"
        assert arguments["user_message"] == "Hello"
        return "Hello from the fixture"

    monkeypatch.setattr(main, "agent_loop", fake_agent)
    assert client.post("/chat", json=CHAT, headers=AUTH).json() == {
        "answer": "Hello from the fixture"
    }
    history = client.get("/history/sample", headers=AUTH).json()["items"]
    assert [row["role"] for row in history] == ["user", "assistant"]


@pytest.mark.parametrize(("error", "status"), [(OllamaError, 502), (OperationFailure, 503)])
def test_internal_failures_are_sanitized(client, monkeypatch, error, status):
    def fail(**_):
        raise error("fixture payload should not appear")

    monkeypatch.setattr(main, "agent_loop", fail)
    response = client.post("/chat", json=CHAT, headers=AUTH)
    assert response.status_code == status
    assert "fixture payload" not in response.text
    assert client.get("/history/sample", headers=AUTH).json() == {"items": []}


def test_file_type_and_size_rejected_before_index(client):
    url = "/documents/upload?user_id=sample"
    wrong_type = {"file": ("note.txt", b"test", "text/plain")}
    oversize = {"file": ("large.pdf", b"x" * 1025, "application/pdf")}
    assert client.post(url, headers=AUTH, files=wrong_type).status_code == 400
    assert client.post(url, headers=AUTH, files=oversize).status_code == 413


def test_multipart_envelope_is_bounded_without_content_length(client):
    def oversized_multipart():
        yield b'--example\r\nContent-Disposition: form-data; name="file"; filename="large.pdf"\r\n'
        yield b"Content-Type: application/pdf\r\n\r\n"
        yield b"x" * (67 * 1024)
        yield b"\r\n--example--\r\n"

    headers = {**AUTH, "Content-Type": "multipart/form-data; boundary=example"}
    response = client.post(
        "/documents/upload?user_id=sample", headers=headers, content=oversized_multipart()
    )
    assert "content-length" not in response.request.headers
    assert response.status_code == 413


def test_batch_upload_returns_items_and_enforces_file_count(client, monkeypatch):
    def fake_index(**arguments):
        assert arguments["user_id"] == "sample"
        return {"document_id": "fixture-doc", "status": "ready", "pages": 1, "chunks": 2}

    monkeypatch.setattr(main, "upload_pdf_and_index", fake_index)
    url = "/documents/upload-multiple?user_id=sample"
    uploads = [
        ("files", ("test.txt", b"text", "text/plain")),
        ("files", ("test.pdf", b"%PDF-valid-in-fixture", "application/pdf")),
    ]
    response = client.post(url, headers=AUTH, files=uploads)
    assert response.status_code == 200
    assert [item["status"] for item in response.json()["items"]] == ["failed", "ready"]
    assert response.json()["items"][1]["document_id"] == "fixture-doc"
    assert client.post(url, headers=AUTH, files=[*uploads, uploads[1]]).status_code == 413


def test_request_budget_is_shared_across_namespaces(settings, mongo, monkeypatch):
    monkeypatch.setattr(main, "agent_loop", lambda **_: "ok")
    app = main.create_app(
        settings.model_copy(update={"rate_limit_per_minute": 1}), mongo_factory=lambda _: mongo
    )
    with TestClient(app) as client:
        assert client.post("/chat", json=CHAT, headers=ADMIN_AUTH).status_code == 401
        assert client.post("/chat", json=CHAT, headers=AUTH).status_code == 200
        denied = client.post("/chat", json={**CHAT, "user_id": "other"}, headers=AUTH)
        assert denied.status_code == 429
        assert denied.headers["Retry-After"] == "60"
        assert client.get("/history/sample", headers=AUTH).status_code == 200


def test_rate_limit_expires():
    now = 0.0
    limiter = RateLimiter(1, clock=lambda: now)
    limiter.check()
    now = 59.5
    with pytest.raises(HTTPException) as error:
        limiter.check()
    assert error.value.headers == {"Retry-After": "1"}
    now = 60.0
    limiter.check()
