"""Ranking primitives: text tokenising, BM25, cosine, reciprocal rank fusion, recency.

Everything here is a pure function over ids and scores so it can be unit-tested
without a database.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

RRF_K = 60

_WORD = re.compile(r"[a-z0-9]+")
_MONTHS = {
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
    "january",
    "february",
    "march",
    "april",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
}
# Words that carry no subject: function words plus the verbs that announce a change.
_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "to",
    "of",
    "on",
    "in",
    "at",
    "for",
    "by",
    "and",
    "or",
    "my",
    "i",
    "me",
    "it",
    "its",
    "s",
    "has",
    "have",
    "had",
    "will",
    "now",
    "new",
    "update",
    "updated",
    "moved",
    "changed",
    "rescheduled",
    "actually",
    "with",
    "that",
    "this",
    "from",
    "as",
    "about",
}


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def subject_words(text: str) -> set[str]:
    """Words that identify what a memory is *about*: no stopwords, months or numbers."""
    return {w for w in tokenize(text) if w not in _STOPWORDS and w not in _MONTHS and not w.isdigit()}


def same_subject(a: str, b: str, threshold: float = 0.8) -> bool:
    """Heuristic: do two memories talk about the same thing (so one may replace the other)?

    True when they share at least two subject words and the overlap coefficient
    (shared / size of the smaller set) reaches ``threshold``.
    """
    wa, wb = subject_words(a), subject_words(b)
    shared = wa & wb
    if len(shared) < 2:
        return False
    return len(shared) / min(len(wa), len(wb)) >= threshold


def fts_match_query(query: str) -> str:
    """Turn free text into a safe FTS5 query: quoted tokens joined with OR."""
    tokens = tokenize(query)
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens))


def bm25_rank(
    query: str, documents: dict[int, str], k1: float = 1.2, b: float = 0.75
) -> list[tuple[int, float]]:
    """Pure-Python BM25. Used when SQLite has no FTS5. Returns (id, score), best first."""
    docs = {doc_id: tokenize(text) for doc_id, text in documents.items()}
    if not docs:
        return []
    avg_len = sum(len(t) for t in docs.values()) / len(docs) or 1.0
    doc_freq: Counter[str] = Counter()
    for tokens in docs.values():
        doc_freq.update(set(tokens))
    query_terms = set(tokenize(query))
    scored = []
    for doc_id, tokens in docs.items():
        counts = Counter(tokens)
        score = 0.0
        for term in query_terms:
            tf = counts.get(term, 0)
            if not tf:
                continue
            idf = math.log(1 + (len(docs) - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(tokens) / avg_len))
        if score > 0:
            scored.append((doc_id, score))
    return sorted(scored, key=lambda item: (-item[1], item[0]))


def cosine_rank(query: np.ndarray, ids: Sequence[int], matrix: np.ndarray) -> list[tuple[int, float]]:
    """Rank rows of ``matrix`` by cosine similarity to ``query`` (all L2-normalised)."""
    if len(ids) == 0:
        return []
    sims = matrix @ query
    order = sorted(range(len(ids)), key=lambda i: (-sims[i], ids[i]))
    return [(ids[i], float(sims[i])) for i in order]


def rrf(rankings: Iterable[Sequence[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank), rank from 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def recency_weight(age_days: float, recency_days: float | None) -> float:
    """exp(-age / recency_days); 1.0 when recency is off. Older memories weigh less."""
    if recency_days is None:
        return 1.0
    return math.exp(-max(age_days, 0.0) / recency_days)


def top_ids(scores: dict[int, float], k: int) -> list[tuple[int, float]]:
    """Highest ``k`` (id, score) pairs; ties break on the lower id for determinism."""
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
