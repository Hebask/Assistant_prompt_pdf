import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from .config import Settings

MAX_REPLY_BYTES = 256_000


class OllamaError(RuntimeError):
    """A local model request failed or returned an unusable response."""


def call_ollama_chat(
    settings: "Settings",
    *,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
    output_schema: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": settings.ollama_model,
        "messages": list(messages),
        "stream": False,
        "options": {"num_predict": 512},
    }
    if tools:
        payload["tools"] = list(tools)
    if output_schema is not None:
        payload["format"] = dict(output_schema)
        payload["options"]["temperature"] = 0

    result = post_ollama_json(
        settings, path="/api/chat", payload=payload, max_reply_bytes=MAX_REPLY_BYTES
    )
    message = result.get("message") if isinstance(result, dict) else None
    if (
        not isinstance(message, dict)
        or message.get("role", "assistant") != "assistant"
        or not isinstance(message.get("content"), str)
        or len(message["content"]) > 8_000
    ):
        raise OllamaError("Ollama returned an invalid chat message")
    return {"message": message}


def post_ollama_json(
    settings: "Settings", *, path: str, payload: Mapping[str, Any], max_reply_bytes: int
) -> object:
    endpoint = f"{settings.ollama_url.rstrip('/')}{path}"
    timeout = httpx.Timeout(
        settings.ollama_timeout_seconds, connect=min(5.0, settings.ollama_timeout_seconds)
    )
    try:
        with (
            httpx.Client(timeout=timeout, trust_env=False) as client,
            client.stream("POST", endpoint, json=payload) as response,
        ):
            if response.status_code != 200:
                raise OllamaError("Ollama request failed")
            body = bytearray()
            for chunk in response.iter_bytes():
                if len(body) + len(chunk) > max_reply_bytes:
                    raise OllamaError("Ollama response exceeded the size limit")
                body.extend(chunk)
        return json.loads(body)
    except (httpx.HTTPError, ValueError, RecursionError):
        raise OllamaError("Ollama request failed") from None
