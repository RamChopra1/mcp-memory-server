"""Run the benchmark: replay each history into a fresh memory, then ask the questions."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel

from jobhunt_mcp.db import connect
from jobhunt_mcp.embedders import Embedder
from jobhunt_mcp.extract import Extractor
from jobhunt_mcp.memory import Memory, MemoryStore, Mode, RecallHit

from .generator import Dataset, History, Question, QuestionType, session_datetime
from .llm import Model

logger = logging.getLogger(__name__)
MODEL_ERROR = "[model error]"

RECALL_K = 5
DEFAULT_RECENCY_DAYS = 180.0


@dataclass(frozen=True)
class Condition:
    """One row of the ablation table: how memory is searched, or no memory at all."""

    name: str
    mode: Mode | None  # None = no memory baseline
    recency_days: float | None = None
    supersede: bool = True
    extract: bool = False  # hand remember() the extractor


CONDITIONS: dict[str, Condition] = {
    c.name: c
    for c in (
        Condition("none", None),
        Condition("keyword", "keyword"),
        Condition("embedding", "embedding"),
        Condition("hybrid", "hybrid"),
        Condition("hybrid-recency", "hybrid", DEFAULT_RECENCY_DAYS),
        Condition("hybrid-no-supersede", "hybrid", supersede=False),
        Condition("hybrid-extract", "hybrid", extract=True),
    )
}


class Search(BaseModel):
    """One memory search the model made while answering, and what came back."""

    query: str
    found: list[str]


class QuestionResult(BaseModel):
    condition: str
    history_id: str
    question_id: str
    type: QuestionType
    recall_at_1: float | None  # None when there is no memory to search
    recall_at_5: float | None
    correct: bool
    prediction: str
    searches: list[Search] | None = None  # None in results saved before searches were recorded
    model: str = "fake"
    latency_ms: float | None = None  # wall time of model.answer, including memory searches
    prompt_tokens: int | None = None  # summed over the model calls for this answer
    completion_tokens: int | None = None
    model_calls: int | None = None


def render_memory(memory: Memory) -> str:
    """What the model sees for a memory: its text, plus extracted facts when there are any."""
    if not memory.facts:
        return memory.text
    facts = "; ".join(f"fact: {f.render()}" for f in memory.facts)
    return f"{memory.text} [{facts}]"


def run_condition(
    dataset: Dataset,
    condition: Condition,
    model: Model,
    embedder: Embedder | None,
    extractor: Extractor | None = None,
    skip: Collection[str] = (),
    on_history: Callable[[list[QuestionResult]], None] | None = None,
) -> list[QuestionResult]:
    """Run every question of every history under one condition.

    ``skip`` holds history ids already done (for resuming); ``on_history`` is called with each
    history's results as soon as they exist, so a crash loses at most one history.
    """
    results: list[QuestionResult] = []
    failed_in_a_row = 0
    for history in dataset.histories:
        if history.id in skip:
            continue
        done = _run_history(history, condition, model, embedder, extractor)
        errors = sum(r.prediction.startswith(MODEL_ERROR) for r in done)
        failed_in_a_row = failed_in_a_row + 1 if done and errors == len(done) else 0
        if failed_in_a_row >= 2:
            raise RuntimeError(
                f"Every model call failed for {failed_in_a_row} histories in a row; stopping. "
                f"Last error: {done[-1].prediction}"
            )
        if errors:
            logger.warning("%s: %d of %d questions hit a model error", history.id, errors, len(done))
        results.extend(done)
        if on_history is not None:
            on_history(done)
    return results


def _run_history(
    history: History,
    condition: Condition,
    model: Model,
    embedder: Embedder | None,
    extractor: Extractor | None,
) -> list[QuestionResult]:
    store = build_store(history, condition, embedder, extractor)
    asked_at = session_datetime(history.question_date, 0)
    return [_run_question(history, q, store, condition, model, asked_at) for q in history.questions]


def build_store(
    history: History,
    condition: Condition,
    embedder: Embedder | None,
    extractor: Extractor | None = None,
) -> MemoryStore:
    """A fresh memory holding everything said in the history (empty for the no-memory baseline).

    The extractor is used only by conditions that ask for it (``hybrid-extract``).
    """
    store = MemoryStore(connect(":memory:"), embedder, extractor=extractor if condition.extract else None)
    if condition.mode is not None:
        for session in history.sessions:
            for index, utterance in enumerate(session.utterances):
                store.remember(
                    utterance.text,
                    source=utterance.id,
                    created_at=session_datetime(session.date, index),
                    supersede=condition.supersede,
                )
    return store


def ask_one(
    history: History,
    question: Question,
    condition: Condition,
    model: Model,
    embedder: Embedder | None,
    extractor: Extractor | None = None,
) -> QuestionResult:
    """Answer a single question, for debugging one case by hand."""
    store = build_store(history, condition, embedder, extractor)
    asked_at = session_datetime(history.question_date, 0)
    return _run_question(history, question, store, condition, model, asked_at)


def _run_question(
    history: History,
    question: Question,
    store: MemoryStore,
    condition: Condition,
    model: Model,
    asked_at: datetime,
) -> QuestionResult:
    def search(query: str, k: int) -> list[RecallHit]:
        assert condition.mode is not None
        return store.recall(query, k, condition.mode, condition.recency_days, now=asked_at)

    recall_1 = recall_5 = None
    if condition.mode is not None:
        retrieved = [hit.memory.source for hit in search(question.question, RECALL_K)]
        recall_1 = _recall_at(question.gold, retrieved, 1)
        recall_5 = _recall_at(question.gold, retrieved, 5)

    searches: list[Search] = []

    def recall(query: str) -> list[str]:
        found = (
            [] if condition.mode is None else [render_memory(hit.memory) for hit in search(query, RECALL_K)]
        )
        searches.append(Search(query=query, found=found))
        return found

    started = time.perf_counter()
    try:
        prediction = model.answer(question.question, recall)
    except RuntimeError as exc:
        # One stuck question (all retries used) is scored wrong and the run goes on; the
        # prediction says why, so `rescore` shows it. run_condition stops if every call fails.
        prediction = f"{MODEL_ERROR} {exc}"
    latency_ms = (time.perf_counter() - started) * 1000
    usage = getattr(model, "last_usage", None)
    return QuestionResult(
        condition=condition.name,
        history_id=history.id,
        question_id=question.id,
        type=question.type,
        recall_at_1=recall_1,
        recall_at_5=recall_5,
        correct=is_correct(prediction, question.answer),
        prediction=prediction,
        searches=searches,
        model=getattr(model, "name", "fake"),
        latency_ms=latency_ms,
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
        model_calls=usage.calls if usage else None,
    )


def _recall_at(gold: list[str], retrieved: list[str], k: int) -> float:
    """Fraction of the gold memories that appear in the top ``k`` retrieved."""
    return len(set(gold) & set(retrieved[:k])) / len(gold)


_MONTH_NAMES = {
    "january": "jan", "february": "feb", "march": "mar", "april": "apr", "june": "jun",
    "july": "jul", "august": "aug", "september": "sep", "sept": "sep", "october": "oct",
    "november": "nov", "december": "dec",
}  # fmt: skip
_MONTHS_ABBR = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = "|".join(_MONTHS_ABBR)


def _canonical_dates(text: str) -> str:
    """Write every date as 'nov 9': full month names, ordinals, '9 November' and ISO dates."""
    text = re.sub(
        r"\b(\d{4})-(\d{2})-(\d{2})\b",
        lambda m: f"{_MONTHS_ABBR[int(m[2]) - 1]} {int(m[3])}" if 1 <= int(m[2]) <= 12 else m[0],
        text,
    )
    text = re.sub(r"\b(" + "|".join(_MONTH_NAMES) + r")\b", lambda m: _MONTH_NAMES[m[1]], text)
    text = re.sub(rf"\b({_MONTH})\.", r"\1", text)
    text = re.sub(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({_MONTH})\b", r"\2 \1", text)
    text = re.sub(rf"\b({_MONTH}) 0?(\d{{1,2}})(?:st|nd|rd|th)\b", r"\1 \2", text)
    return re.sub(rf"\b({_MONTH}) 0(\d)\b", r"\1 \2", text)


def _canonical_money(text: str) -> str:
    """Write amounts in thousands as '$130k': '$130,000', '130K', '$130 thousand'."""
    text = re.sub(r"\$?\b(\d{2,3})[, ]?000\b(?:\.00)?", r"$\1k", text)
    text = re.sub(r"\$?\b(\d{2,3}) ?(?:k|thousand)\b", r"$\1k", text)
    return text.replace("$$", "$")


def _normalise(text: str) -> str:
    text = _canonical_money(_canonical_dates(text.lower()))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9$ ]", " ", text)).strip()


def is_correct(prediction: str, answer: str) -> bool:
    """The gold answer appears in the prediction.

    Case and punctuation are ignored, and dates and amounts are compared in one canonical
    form, so 'November 9th' matches 'Nov 9' and '$130,000' matches '$130k'. Real models
    rarely copy the stored wording; without this, a right answer was scored wrong.
    """
    pattern = r"(?<![a-z0-9$])" + re.escape(_normalise(answer)) + r"(?![a-z0-9])"
    return re.search(pattern, _normalise(prediction)) is not None
