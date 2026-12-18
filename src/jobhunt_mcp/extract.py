"""Optional fact extraction: turn a remembered sentence into (entity, attribute, value) triples.

Triples give ``remember`` a precise supersede key. Without them it falls back to a word-overlap
heuristic. Extraction is best effort: every failure yields no facts and the memory is stored anyway.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, field_validator

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.1"
EXTRACTOR_CHOICES = ("none", "ollama")


class Fact(BaseModel):
    """One claim: ``entity``'s ``attribute`` is ``value``. Entity and attribute are lowercase."""

    entity: str
    attribute: str
    value: str

    @field_validator("entity", "attribute", mode="before")
    @classmethod
    def _normalise(cls, v: Any) -> Any:
        return " ".join(v.lower().split()) if isinstance(v, str) else v

    @field_validator("value", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v

    @property
    def key(self) -> tuple[str, str]:
        return (self.entity, self.attribute)

    def render(self) -> str:
        return f"{self.entity} {self.attribute} = {self.value}"


class Extractor(Protocol):
    """Turns text into facts. ``known`` holds the currently active facts about entities the
    text mentions, so a relative update ("pushed it back a week") can be made absolute."""

    def extract(self, text: str, known: list[Fact]) -> list[Fact]: ...


class NoExtractor:
    def extract(self, text: str, known: list[Fact]) -> list[Fact]:
        return []


SYSTEM_PROMPT = """\
You extract facts from one short note a job seeker made about their job hunt.
Reply with a JSON object: {"facts": [{"entity": ..., "attribute": ..., "value": ...}]}

- entity: the company or person the fact is about, e.g. "acme".
- attribute: a short noun phrase for what is stated, e.g. "application deadline", "interview date",
  "recruiter", "location", "salary". Reuse the exact attribute wording from the known facts when the
  note updates one of them.
- value: the value the note states, e.g. "Dec 9", "$130k", "Priya Nair".
- If the note changes a known fact by a relative amount ("pushed back a week", "two days earlier",
  "raised by $10k"), compute the new absolute value from the known facts and give that.
- Only state what the note says. Do not guess. If the note holds no fact of this kind, or only
  chit-chat, return {"facts": []}.
"""


def build_user_prompt(text: str, known: list[Fact]) -> str:
    lines = [f"- {f.entity} | {f.attribute} = {f.value}" for f in known] or ["(none)"]
    return "Known facts (entity | attribute = value):\n" + "\n".join(lines) + f"\n\nNote: {text}"


def parse_facts(content: str) -> list[Fact]:
    """Facts from a model reply; anything malformed is skipped, never raised."""
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        logger.warning("Extractor reply was not JSON: %.200r", content)
        return []
    items = data.get("facts") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    facts: list[Fact] = []
    for item in items:
        try:
            fact = Fact.model_validate(
                {k: (str(v) if isinstance(v, int | float) else v) for k, v in item.items()}
            )
        except (ValueError, AttributeError):
            continue
        if fact.entity and fact.attribute and fact.value:
            facts.append(fact)
    return facts


class OpenAIChatExtractor:
    """Extraction through an OpenAI-compatible ``/v1/chat/completions`` endpoint (Ollama's too)."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = "none",
        client: httpx.Client | None = None,
        attempts: int = 3,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.client = client or httpx.Client(timeout=float(os.environ.get("LLM_TIMEOUT", "300")))
        self.attempts = attempts
        self.failures = 0  # memories stored without facts because extraction failed

    def extract(self, text: str, known: list[Fact]) -> list[Fact]:
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 1024,  # a fact list is short; a cap stops runaway repetition
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(text, known)},
            ],
        }
        for attempt in range(1, self.attempts + 1):
            try:
                response = self.client.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                return parse_facts(content)
            except (httpx.TimeoutException, httpx.TransportError):
                # A busy server: retry, or the memory silently loses its facts.
                logger.warning("Extraction call timed out (attempt %d of %d)", attempt, self.attempts)
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
                break
        logger.warning("Fact extraction failed; storing the memory without facts", exc_info=True)
        self.failures += 1
        return []


def make_extractor(kind: str | None = None) -> Extractor | None:
    """Build an extractor by name. ``kind`` defaults to ``$JOBHUNT_EXTRACTOR`` or ``none``.

    Returns None for ``none``. ``ollama`` reads ``$EXTRACTOR_MODEL`` (default llama3.1) and
    ``$OLLAMA_BASE_URL``.
    """
    kind = (kind or os.environ.get("JOBHUNT_EXTRACTOR") or "none").strip().lower()
    if kind == "none":
        return None
    if kind == "ollama":
        return OpenAIChatExtractor(
            os.environ.get("EXTRACTOR_MODEL", DEFAULT_MODEL),
            os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL),
        )
    raise ValueError(f"Unknown extractor {kind!r}; choose one of {', '.join(EXTRACTOR_CHOICES)}")
