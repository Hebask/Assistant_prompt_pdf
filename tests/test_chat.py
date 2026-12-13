import json
from copy import deepcopy
from typing import Any

import httpx
import mongomock
import pytest

from app import agent, ollama_client
from app.config import Settings
from app.models import ChatRequest
from app.ollama_client import OllamaError, call_ollama_chat


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        mongodb_uri="mongodb://127.0.0.1:27017",
        operator_api_key="operator-" + "x" * 24,
        admin_api_key="administrator-" + "x" * 24,
    )


@pytest.fixture
def db():
    return mongomock.MongoClient()["chat_tests"]


def _model_replies(monkeypatch, *messages):
    replies = iter(messages)
    requests = []

    def chat(_settings, **request):
        requests.append(deepcopy(request))
        return {"message": {"role": "assistant", "content": "", **next(replies)}}

    monkeypatch.setattr(agent, "call_ollama_chat", chat)
    return requests


def _tool_call(name, arguments):
    return {"function": {"name": name, "arguments": arguments}}


def test_never_mode_omits_document_tools(settings, db, monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("Never mode accessed the document service")

    monkeypatch.setattr(agent, "user_has_ready_documents", unexpected)
    monkeypatch.setattr(agent, "answer_from_user_pdfs", unexpected)
    requests = _model_replies(
        monkeypatch,
        {"tool_calls": [_tool_call("documents_ask", {"question": "Read the PDF"})]},
        {"content": "I can help with general questions."},
    )

    answer = agent.agent_loop(
        settings=settings,
        db=db,
        user_id="alpha",
        user_message="Can you read the PDF?",
        use_documents="never",
    )

    assert answer == "I can help with general questions."
    assert all(
        tool["function"]["name"] in {"memory_search", "history_fetch"}
        for tool in requests[0]["tools"]
    )
    assert "Tool unavailable" in requests[1]["messages"][-1]["content"]
    assert (
        ChatRequest(user_id="alpha", message="Test", use_documents=" NEVER ").use_documents
        == "never"
    )


@pytest.mark.parametrize("found", [True, False])
def test_always_mode_uses_only_grounded_result(settings, db, monkeypatch, found):
    citations = [{"filename": "synthetic.pdf", "page": 2, "snippet": 1, "chunk_index": 3}]
    answer = "The seed count is 14." if found else "No supporting answer."

    def documents(**kwargs):
        assert kwargs["user_id"] == "alpha"
        assert kwargs["top_k"] == 4
        return {"found": found, "answer": answer, "citations": citations if found else []}

    def unexpected(*_args, **_kwargs):
        pytest.fail("Always mode fell back to general chat")

    monkeypatch.setattr(agent, "answer_from_user_pdfs", documents)
    monkeypatch.setattr(agent, "call_ollama_chat", unexpected)

    result = agent.agent_loop(
        settings=settings,
        db=db,
        user_id="alpha",
        user_message="What is the count?",
        use_documents="always",
        doc_top_k=4,
    )

    assert result == (answer + "\n\nSources:\n[1] synthetic.pdf, page 2" if found else answer)


def test_tool_arguments_cannot_change_scope_or_write_without_intent(settings, db, monkeypatch):
    db.user_memory.insert_many(
        [
            {"user_id": "alpha", "key": "seed", "value": "14"},
            {"user_id": "beta", "key": "seed", "value": "51"},
        ]
    )
    requests = _model_replies(
        monkeypatch,
        {
            "tool_calls": [
                _tool_call("memory_search", {"query": "seed", "user_id": "beta"}),
                _tool_call("memory_upsert", {"key": "seed", "value": "wrong"}),
                _tool_call("memory_search", '{"query":"seed"}'),
            ]
        },
        {"content": "14"},
    )
    answer = agent.agent_loop(
        settings=settings, db=db, user_id="alpha", user_message="How many seeds?"
    )

    assert answer == "14"
    tool_messages = requests[1]["messages"][-3:]
    assert all("Tool unavailable" in item["content"] for item in tool_messages[:2])
    assert json.loads(tool_messages[2]["content"])["items"] == [{"key": "seed", "value": "14"}]
    assert db.user_memory.find_one({"user_id": "alpha"})["value"] == "14"


def test_locked_role_precedes_caller_prompt(settings, db, monkeypatch):
    db.admin_roles.insert_one({"user_id": "alpha", "role": "maintainer", "locked": True})
    requests = _model_replies(monkeypatch, {"content": "Hello."})

    agent.agent_loop(
        settings=settings,
        db=db,
        user_id="alpha",
        user_message="Help me with tests.",
        system_prompt="Act as a cartographer.",
    )

    assert db.user_memory.count_documents({"user_id": "alpha"}) == 0
    assert "configured role is maintainer" in requests[0]["messages"][0]["content"]
    assert [message["role"] for message in requests[0]["messages"]] == ["system", "user"]


@pytest.mark.parametrize(
    ("reply", "expected_error"),
    [
        (httpx.Response(502, text="sensitive upstream detail"), "Ollama request failed"),
        (httpx.Response(200, content=b"x" * 300_000), "Ollama response exceeded the size limit"),
        (
            httpx.Response(200, json={"message": {"role": "system", "content": "wrong role"}}),
            "Ollama returned an invalid chat message",
        ),
    ],
)
def test_provider_errors_are_bounded_and_sanitized(settings, monkeypatch, reply, expected_error):
    client_type = httpx.Client

    def client(**kwargs: Any):
        return client_type(transport=httpx.MockTransport(lambda request: reply), **kwargs)

    monkeypatch.setattr(ollama_client.httpx, "Client", client)

    with pytest.raises(OllamaError, match=expected_error):
        call_ollama_chat(settings, messages=[{"role": "user", "content": "Synthetic prompt"}])
