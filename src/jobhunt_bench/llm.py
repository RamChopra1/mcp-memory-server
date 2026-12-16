"""The model interface the benchmark needs, and a client for OpenAI-compatible endpoints."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Protocol

import httpx

# A memory search the model can call: query in, memory texts out (best first).
Recall = Callable[[str], list[str]]

DEFAULT_BASE_URL = "http://localhost:11434/v1"  # Ollama's OpenAI-compatible endpoint
SYSTEM_PROMPT = (
    "You answer questions about the user's job hunt. You have a tool, recall_memory, that searches "
    "what the user said in earlier sessions. Search it (you may search several times), then answer "
    "with just the answer, no explanation. If memory does not contain the answer, say you do not know."
)
RECALL_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_memory",
        "description": "Search the user's long-term memory. Returns the best matching remembered statements.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look for"}},
            "required": ["query"],
        },
    },
}


class Model(Protocol):
    def answer(self, question: str, recall: Recall) -> str: ...


class OpenAICompatModel:
    """Chat model behind any OpenAI-compatible ``/chat/completions`` endpoint, with a recall tool.

    Settings come from ``LLM_BASE_URL``, ``LLM_API_KEY`` and ``LLM_MODEL``.
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        max_steps: int = 4,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model or os.environ.get("LLM_MODEL", "")
        if not self.model:
            raise ValueError("Set LLM_MODEL (and LLM_BASE_URL / LLM_API_KEY) to use a real model")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "none")
        self.max_steps = max_steps
        self.client = client or httpx.Client(timeout=120.0)

    def answer(self, question: str, recall: Recall) -> str:
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        for _ in range(self.max_steps):
            message = self._chat(messages, with_tools=True)
            calls = message.get("tool_calls") or []
            if not calls:
                return (message.get("content") or "").strip()
            messages.append(message)
            for call in calls:
                query = json.loads(call["function"]["arguments"] or "{}").get("query", "")
                result = "\n".join(f"- {t}" for t in recall(query)) or "(no memories found)"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        # Out of steps: force a plain answer from what has been gathered.
        return (self._chat(messages, with_tools=False).get("content") or "").strip()

    def _chat(self, messages: list[dict], with_tools: bool) -> dict:
        payload: dict = {"model": self.model, "messages": messages, "temperature": 0}
        if with_tools:
            payload["tools"] = [RECALL_TOOL]
        response = self.client.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]
