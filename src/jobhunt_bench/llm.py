"""The model interface the benchmark needs, and a client for OpenAI-compatible endpoints."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import httpx

# A memory search the model can call: query in, memory texts out (best first).
Recall = Callable[[str], list[str]]

DEFAULT_BASE_URL = "http://localhost:11434/v1"  # Ollama's OpenAI-compatible endpoint
SYSTEM_PROMPT = (
    "You answer questions about the user's job hunt. You have a tool, recall_memory, that searches "
    "what the user told you in earlier sessions. Always search before answering; you may search "
    "several times. If the results only tell you which company a question is about (for example "
    "who works where), search again for the fact about that company before answering. The search "
    "results are the user's own statements, so treat them as true. If two results disagree, the "
    "one that says the fact was updated, moved or rescheduled wins. Answer with just what the "
    "question asks for, no explanation: a date for 'when', an amount for 'pay' or 'salary', and "
    "a company name for 'which company' or 'which interview'. Say you do not know only if no "
    "search result contains the answer."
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


@dataclass
class Usage:
    """Totals over the model calls made for one answer. Tokens are None if the server reported none."""

    calls: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    def add(self, usage: object) -> None:
        """Count one call; ``usage`` is the response's ``usage`` object, which may be absent."""
        self.calls += 1
        if not isinstance(usage, dict):
            return
        for field, key in (("prompt_tokens", "prompt_tokens"), ("completion_tokens", "completion_tokens")):
            value = usage.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                setattr(self, field, (getattr(self, field) or 0) + value)


class Model(Protocol):
    """``answer`` is required. Optional attributes: ``name`` (recorded in results; default "fake")
    and ``last_usage`` (a :class:`Usage` for the last answer)."""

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
        self.name = self.model
        self.last_messages: list[dict] = []  # the full exchange for the last question, for debugging
        self.last_usage = Usage()  # token and call totals for the last answer

    def answer(self, question: str, recall: Recall) -> str:
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        self.last_messages = messages
        self.last_usage = Usage()
        for _ in range(self.max_steps):
            message = self._chat(messages, with_tools=True)
            messages.append(message)
            calls = message.get("tool_calls") or []
            if not calls:
                return (message.get("content") or "").strip()
            for call in calls:
                messages.append(self._run_tool(call, recall))
        # Out of steps: force a plain answer from what has been gathered.
        message = self._chat(messages, with_tools=False)
        messages.append(message)
        return (message.get("content") or "").strip()

    @staticmethod
    def _run_tool(call: dict, recall: Recall) -> dict:
        """Run one recall_memory call; the reply says plainly what was searched and found.

        Small local models (llama3.1 8B in the first real run) searched well and then said
        "I do not know" when handed a bare list, so the reply names the query and says
        these are the user's statements.
        """
        arguments = call["function"].get("arguments") or "{}"
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        query = str(arguments.get("query", ""))
        found = recall(query)
        if found:
            lines = "\n".join(f"{i}. {text}" for i, text in enumerate(found, start=1))
            content = f"The user said earlier (best match for {query!r} first):\n{lines}"
        else:
            content = f"No remembered statements match {query!r}."
        return {
            "role": "tool",
            "tool_call_id": call.get("id", ""),
            "name": call["function"].get("name", "recall_memory"),
            "content": content,
        }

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
        body = response.json()
        self.last_usage.add(body.get("usage"))
        return body["choices"][0]["message"]
