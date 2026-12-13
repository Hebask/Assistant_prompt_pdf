import json
from contextlib import nullcontext
from io import BytesIO
from secrets import token_urlsafe
from unittest.mock import Mock

import mongomock
import pytest
from pydantic import SecretStr
from pymongo.errors import PyMongoError
from pypdf import PdfWriter

from app import doc_service, embed_client, rag_service
from app.chunker import InvalidChunkCount, chunk_pages
from app.config import Settings
from app.doc_repo import fetch_user_chunks
from app.ollama_client import OllamaError
from app.pdf_loader import InvalidPDF, extract_pdf_text
from app.similarity import cosine_similarity


@pytest.fixture
def settings() -> Settings:
    return Settings(
        mongodb_uri=SecretStr("mongodb://127.0.0.1:27017"),
        operator_api_key=SecretStr(token_urlsafe()),
        admin_api_key=SecretStr(token_urlsafe()),
    )


def make_blank_pdf(*, pages: int = 1, encrypted: bool = False) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=50, height=50)
    if encrypted:
        writer.encrypt("fixture-password")
    target = BytesIO()
    writer.write(target)
    return target.getvalue()


def test_pdf_parsing_preserves_page_order_and_applies_limits():
    blank = make_blank_pdf(pages=2)
    limits = {"max_bytes": len(blank), "max_pages": 2, "max_text_chars": 30}
    assert extract_pdf_text(blank, **limits) == ["", ""]

    with pytest.raises(InvalidPDF, match="page limit"):
        extract_pdf_text(blank, **{**limits, "max_pages": 1})
    with pytest.raises(InvalidPDF, match="upload size"):
        extract_pdf_text(blank, **{**limits, "max_bytes": len(blank) - 1})
    with pytest.raises(InvalidPDF, match="not a PDF"):
        extract_pdf_text(b"invalid", **limits)
    with pytest.raises(InvalidPDF, match="could not be parsed"):
        extract_pdf_text(b"%PDF-1.7\ninvalid", **limits)


def test_encrypted_pdf_is_rejected():
    encrypted = make_blank_pdf(encrypted=True)
    with pytest.raises(InvalidPDF, match="Encrypted"):
        extract_pdf_text(encrypted, max_bytes=len(encrypted), max_pages=1, max_text_chars=30)


def test_chunking_retains_char_limited_words_and_one_based_page():
    chunks = chunk_pages(
        ["", "abcdefghi one two three"], max_tokens=3, max_chars=5, overlap=120, max_chunks=5
    )
    assert [(c["page"], c["chunk_index"], c["text"]) for c in chunks] == [
        (2, 0, "abcde"),
        (2, 1, "fghi"),
        (2, 2, "one"),
        (2, 3, "two"),
        (2, 4, "three"),
    ]


def test_chunking_applies_overlap_and_fails_atomically_on_overflow():
    config = {"max_tokens": 4, "max_chars": 60, "overlap": 2, "max_chunks": 2}
    chunks = chunk_pages(["one two three four five six"], **config)
    assert [chunk["text"] for chunk in chunks] == ["one two three four", "three four five six"]
    with pytest.raises(InvalidChunkCount, match="chunk limit"):
        chunk_pages(["one two three four five six"], **{**config, "max_chunks": 1})
    with pytest.raises(InvalidChunkCount, match="no extractable text"):
        chunk_pages(["", " \x00"], **config)


def test_embeddings_batch_requests_without_truncation(monkeypatch, settings):
    call = Mock(side_effect=[{"embeddings": [[1, 0], [0, 1]]}, {"embeddings": [[1, 1]]}])
    monkeypatch.setattr(embed_client, "post_ollama_json", call)
    configured = settings.model_copy(update={"doc_embed_batch_size": 2})
    assert embed_client.embed_texts(configured, ["one", "two", "three"]) == [
        [1, 0],
        [0, 1],
        [1, 1],
    ]
    assert [item.kwargs["path"] for item in call.call_args_list] == ["/api/embed", "/api/embed"]
    assert [item.kwargs["payload"] for item in call.call_args_list] == [
        {"model": configured.embed_model, "input": ["one", "two"], "truncate": False},
        {"model": configured.embed_model, "input": ["three"], "truncate": False},
    ]


@pytest.mark.parametrize(
    "value",
    [
        {"embeddings": []},
        {"embeddings": [[0, 0], [1, 1]]},
        {"embeddings": [[1, 0], [1]]},
        {"embeddings": [[1, float("inf")], [0, 1]]},
        {"embeddings": [[True, 1], [0, 1]]},
    ],
)
def test_embeddings_reject_wrong_count_or_vectors(monkeypatch, settings, value):
    monkeypatch.setattr(embed_client, "post_ollama_json", Mock(return_value=value))
    with pytest.raises(OllamaError):
        embed_client.embed_texts(settings, ["one", "two"])


def test_upload_records_only_complete_embeddings(monkeypatch, settings):
    db = mongomock.MongoClient().test
    monkeypatch.setattr(doc_service, "extract_pdf_text", Mock(return_value=["synthetic text"]))
    monkeypatch.setattr(doc_service, "embed_texts", Mock(return_value=[[1.0, 0.0]]))

    result = doc_service.upload_pdf_and_index(
        db=db,
        settings=settings,
        user_id="test-owner",
        filename="../synthetic.pdf",
        content_type="application/pdf",
        pdf_bytes=b"dummy input",
    )

    assert result == {
        "document_id": result["document_id"],
        "status": "ready",
        "pages": 1,
        "chunks": 1,
    }
    assert db.documents.find_one()["status"] == "ready"
    stored = db.document_chunks.find_one()
    assert stored["document_id"] == result["document_id"]
    assert stored["filename"] == "synthetic.pdf"
    assert stored["embedding_model"] == settings.embed_model
    assert stored["page"] == 1


def test_partial_chunk_write_is_failed_and_cleaned(monkeypatch, settings):
    db = mongomock.MongoClient().test
    monkeypatch.setattr(doc_service, "extract_pdf_text", Mock(return_value=["synthetic text"]))
    monkeypatch.setattr(doc_service, "embed_texts", Mock(return_value=[[1.0, 0.0]]))

    def fail_after_insert(documents):
        db.document_chunks.insert_one(documents[0])
        raise PyMongoError("internal provider detail")

    monkeypatch.setattr(db.document_chunks, "insert_many", fail_after_insert)
    result = doc_service.upload_pdf_and_index(
        db=db,
        settings=settings,
        user_id="test-owner",
        filename="synthetic.pdf",
        content_type="application/pdf",
        pdf_bytes=b"dummy input",
    )

    assert result["status"] == "failed"
    assert result["error"] == "Document indexing could not be completed."
    assert db.documents.find_one()["status"] == "failed"
    assert db.document_chunks.count_documents({}) == 0


def test_chunk_query_restricts_both_chunk_and_document_owners_and_ready_status(settings):
    db = Mock()
    fetch_user_chunks(db, user_id="test-owner", embedding_model=settings.embed_model, limit=27)
    pipeline = db.document_chunks.aggregate.call_args.args[0]
    assert pipeline[0]["$match"]["user_id"] == "test-owner"
    assert settings.embed_model in pipeline[0]["$match"]["embedding_model"]["$in"]
    assert None in pipeline[0]["$match"]["embedding_model"]["$in"]
    assert {
        "$match": {"document": {"$elemMatch": {"user_id": "test-owner", "status": "ready"}}}
    } in pipeline
    assert {"$limit": 27} in pipeline

    fetch_user_chunks(db, user_id="test-owner", embedding_model="different:tag", limit=27)
    first_stage = db.document_chunks.aggregate.call_args.args[0][0]
    assert first_stage["$match"]["embedding_model"] == {"$in": ["different:tag"]}


@pytest.mark.parametrize(
    "docs",
    [
        [],
        [
            {
                "filename": "synthetic.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "Irrelevant",
                "embedding": [0, 1],
            }
        ],
    ],
)
def test_empty_or_irrelevant_candidates_abstain_without_chat(monkeypatch, settings, docs):
    stub = Mock(return_value=nullcontext(iter(docs)))
    embeddings = Mock(return_value=[[1, 0]])
    chat = Mock()
    monkeypatch.setattr(rag_service, "fetch_user_chunks", stub)
    monkeypatch.setattr(rag_service, "embed_texts", embeddings)
    monkeypatch.setattr(rag_service, "call_ollama_chat", chat)

    result = rag_service.answer_from_user_pdfs(
        db=Mock(), settings=settings, user_id="test-owner", question="Where?"
    )
    assert result == {
        "found": False,
        "answer": rag_service.UNSUPPORTED_ANSWER,
        "citations": [],
        "confidence": "low",
    }
    chat.assert_not_called()
    if not docs:
        embeddings.assert_not_called()


@pytest.mark.parametrize(
    ("model_output", "found"),
    [
        ('{"found": true, "answer": "Orchid", "citations": [1, 1]}', True),
        ('{"found": true, "answer": "Orchid", "citations": [2]}', False),
        ('{"found": true, "answer": "Orchid", "citations": []}', False),
        ('{"found": true, "answer": "Orchid", "citations": ["1"]}', False),
        ('{"found": false, "answer": "", "citations": []}', False),
        ("unstructured answer", False),
    ],
)
def test_answer_only_cites_verified_chunk_ids(monkeypatch, settings, model_output, found):
    docs = [
        {
            "filename": "synthetic.pdf",
            "page": 2,
            "chunk_index": 0,
            "text": "The selected flower was Orchid.",
            "embedding": [1, 0],
        },
        {
            "filename": "other.pdf",
            "page": 1,
            "chunk_index": 0,
            "text": "This text is unrelated.",
            "embedding": [0, 1],
        },
    ]
    monkeypatch.setattr(
        rag_service, "fetch_user_chunks", Mock(return_value=nullcontext(iter(docs)))
    )
    monkeypatch.setattr(rag_service, "embed_texts", Mock(return_value=[[1, 0]]))
    chat = Mock(return_value={"message": {"content": model_output}})
    monkeypatch.setattr(rag_service, "call_ollama_chat", chat)

    result = rag_service.answer_from_user_pdfs(
        db=Mock(), settings=settings, user_id="test-owner", question="Which flower?"
    )
    assert result["found"] is found
    prompt = json.loads(chat.call_args.kwargs["messages"][1]["content"])
    assert prompt == {
        "question": "Which flower?",
        "evidence": [{"id": 1, "text": "The selected flower was Orchid."}],
    }
    assert result["citations"] == (
        [{"snippet": 1, "filename": "synthetic.pdf", "page": 2, "chunk_index": 0}] if found else []
    )


def test_cosine_handles_unusable_and_large_vectors():
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert cosine_similarity([0], [1]) == 0.0
    assert cosine_similarity([1], [1, 0]) == 0.0
    assert cosine_similarity([1e308, 1e308], [-1e308, -1e308]) == pytest.approx(-1)
