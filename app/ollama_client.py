from typing import Any, Dict, List, Optional
import requests
from fastapi import HTTPException

from .config import OLLAMA_URL, OLLAMA_MODEL


def call_ollama_chat(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
    }
    
    if tools is not None:
        payload["tools"] = tools

    r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=120)
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail=f"Ollama error: {r.text}")
    return r.json()