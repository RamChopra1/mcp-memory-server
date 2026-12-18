"""The model interface the benchmark needs, and a client for OpenAI-compatible endpoints."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

RETRY_WAITS = (5.0, 15.0, 45.0)  # seconds between attempts after a timeout or server error
# A cap on each reply. Without one, a small model at temperature 0 can repeat itself until the whole
# context window is full (32K tokens on a recent Ollama), which takes longer than any timeout, and a
# retry repeats the same reply. An answer here is one line, so 512 tokens is plenty.
DEFAULT_MAX_TOKENS = 512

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
        retry_waits: tuple[float, ...] = RETRY_WAITS,
    ) -> None:
        self.model = model or os.environ.get("LLM_MODEL", "")
        if not self.model:
            raise ValueError("Set LLM_MODEL (and LLM_BASE_URL / LLM_API_KEY) to use a real model")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "none")
        self.max_steps = max_steps
        # A local server can stall for minutes while it loads a model or serves another client.
        self.client = client or httpx.Client(timeout=float(os.environ.get("LLM_TIMEOUT", "300")))
        self.retry_waits = retry_waits
        self.max_tokens = int(os.environ.get("LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS))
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
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        if with_tools:
            payload["tools"] = [RECALL_TOOL]
        body = self._post_with_retries(f"{self.base_url}/chat/completions", payload)
        self.last_usage.add(body.get("usage"))
        return body["choices"][0]["message"]

    def _post_with_retries(self, url: str, payload: dict) -> dict:
        """POST, retrying timeouts, dropped connections and 5xx errors with growing waits.

        4xx errors (bad model name, bad request) are not retried: waiting will not fix them.
        """
        for attempt, wait in enumerate((*self.retry_waits, None), start=1):
            try:
                response = self.client.post(
                    url, json=payload, headers={"Authorization": f"Bearer {self.api_key}"}
                )
                if response.status_code < 500:
                    response.raise_for_status()
                    return response.json()
                problem = f"HTTP {response.status_code}"
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                problem = f"{type(exc).__name__}: {exc}"
            if wait is None:
                raise RuntimeError(
                    f"{url} failed {attempt} times (last: {problem}). Is the model server running and "
                    "free? Check `ollama ps`; another program using the same Ollama makes requests queue."
                )
            logger.warning("Model call failed (%s); retry %d in %.0fs", problem, attempt, wait)
            time.sleep(wait)
        raise AssertionError("unreachable")

    def check(self) -> None:
        """Fail fast with a clear message if the server is down or the model is not pulled,
        then send one tiny request so the model is loaded before timing starts."""
        try:
            listing = self.client.get(f"{self.base_url}/models", timeout=10.0)
            listing.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Cannot reach {self.base_url} ({exc}). Start Ollama (open the app).") from exc
        names = {m.get("id", "") for m in listing.json().get("data", [])}
        if names and self.model not in names and f"{self.model}:latest" not in names:
            raise RuntimeError(f"Model {self.model!r} is not available; run `ollama pull {self.model}`")
        self._post_with_retries(
            f"{self.base_url}/chat/completions",
            {"model": self.model, "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 2},
        )
