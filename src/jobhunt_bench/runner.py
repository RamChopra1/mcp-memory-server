"""Run the benchmark: replay each history into a fresh memory, then ask the questions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel

from jobhunt_mcp.db import connect
from jobhunt_mcp.embedders import Embedder
from jobhunt_mcp.memory import MemoryStore, Mode, RecallHit

from .generator import Dataset, History, Question, QuestionType, session_datetime
from .llm import Model

RECALL_K = 5
DEFAULT_RECENCY_DAYS = 180.0


@dataclass(frozen=True)
class Condition:
    """One row of the ablation table: how memory is searched, or no memory at all."""

    name: str
    mode: Mode | None  # None = no memory baseline
    recency_days: float | None = None
    supersede: bool = True


CONDITIONS: dict[str, Condition] = {
    c.name: c
    for c in (
        Condition("none", None),
        Condition("keyword", "keyword"),
        Condition("embedding", "embedding"),
        Condition("hybrid", "hybrid"),
        Condition("hybrid-recency", "hybrid", DEFAULT_RECENCY_DAYS),
        Condition("hybrid-no-supersede", "hybrid", supersede=False),
    )
}


class QuestionResult(BaseModel):
    condition: str
    history_id: str
    question_id: str
    type: QuestionType
    recall_at_1: float | None  # None when there is no memory to search
    recall_at_5: float | None
    correct: bool
    prediction: str


def run_condition(
    dataset: Dataset,
    condition: Condition,
    model: Model,
    embedder: Embedder | None,
) -> list[QuestionResult]:
    """Run every question of every history under one condition."""
    results: list[QuestionResult] = []
    for history in dataset.histories:
        results.extend(_run_history(history, condition, model, embedder))
    return results


def _run_history(
    history: History, condition: Condition, model: Model, embedder: Embedder | None
) -> list[QuestionResult]:
    store = MemoryStore(connect(":memory:"), embedder)
    if condition.mode is not None:
        for session in history.sessions:
            for index, utterance in enumerate(session.utterances):
                store.remember(
                    utterance.text,
                    source=utterance.id,
                    created_at=session_datetime(session.date, index),
                    supersede=condition.supersede,
                )
    asked_at = session_datetime(history.question_date, 0)
    return [_run_question(history, q, store, condition, model, asked_at) for q in history.questions]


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

    def recall(query: str) -> list[str]:
        if condition.mode is None:
            return []
        return [hit.memory.text for hit in search(query, RECALL_K)]

    prediction = model.answer(question.question, recall)
    return QuestionResult(
        condition=condition.name,
        history_id=history.id,
        question_id=question.id,
        type=question.type,
        recall_at_1=recall_1,
        recall_at_5=recall_5,
        correct=is_correct(prediction, question.answer),
        prediction=prediction,
    )


def _recall_at(gold: list[str], retrieved: list[str], k: int) -> float:
    """Fraction of the gold memories that appear in the top ``k`` retrieved."""
    return len(set(gold) & set(retrieved[:k])) / len(gold)


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9$ ]", "", text.lower()).strip()


def is_correct(prediction: str, answer: str) -> bool:
    """The gold answer appears in the prediction (case and punctuation ignored)."""
    pattern = r"(?<![a-z0-9$])" + re.escape(_normalise(answer)) + r"(?![a-z0-9])"
    return re.search(pattern, _normalise(prediction)) is not None
