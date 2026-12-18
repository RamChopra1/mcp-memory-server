"""Long-term memory: remember, recall, forget, with supersede-on-conflict."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Sequence
from datetime import datetime
from typing import Literal

import numpy as np
from pydantic import BaseModel

from . import retrieval
from .db import has_fts
from .embedders import Embedder
from .extract import Extractor, Fact
from .grounding import ground
from .jobs import Clock, utc_now

logger = logging.getLogger(__name__)

Mode = Literal["keyword", "embedding", "hybrid"]
MODES: tuple[str, ...] = ("keyword", "embedding", "hybrid")
# Each ranker contributes this many times k candidates before fusion.
CANDIDATE_FACTOR = 4
MIN_CANDIDATES = 20


class Memory(BaseModel):
    id: int
    text: str
    tags: list[str]
    source: str
    subject: str | None = None
    created_at: str
    updated_at: str
    superseded_by: int | None = None
    facts: list[Fact] = []


class RecallHit(BaseModel):
    memory: Memory
    score: float


class RememberResult(BaseModel):
    memory: Memory
    superseded_ids: list[int]


def _row_to_memory(row: sqlite3.Row) -> Memory:
    data = dict(row)
    data["tags"] = json.loads(data["tags"])
    return Memory(**data)


def _clean_tags(tags: Sequence[str] | None) -> list[str]:
    return sorted({t.strip().lower() for t in tags or () if t.strip()})


class MemoryStore:
    """Memories in SQLite, searchable by BM25 keywords, embeddings, or both fused.

    ``embedder`` is optional; without it only keyword mode works. ``extractor`` is optional too:
    with it, ``remember`` pulls (entity, attribute, value) facts out of the text and supersedes
    on that key instead of the word-overlap heuristic.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        embedder: Embedder | None = None,
        clock: Clock = utc_now,
        extractor: Extractor | None = None,
    ) -> None:
        self.conn = conn
        self.embedder = embedder
        self.clock = clock
        self.extractor = extractor
        self.use_fts = has_fts(conn)

    # -- writing ------------------------------------------------------------------

    def remember(
        self,
        text: str,
        tags: Sequence[str] | None = None,
        source: str = "user",
        subject: str | None = None,
        created_at: datetime | None = None,
        supersede: bool = True,
    ) -> RememberResult:
        """Store a memory, hiding older memories it replaces.

        With ``subject``, every active memory with the same subject is replaced.
        Without one, active memories judged to be about the same thing by
        :func:`retrieval.same_subject` are replaced. Replaced memories stay in the
        database (``superseded_by`` points at the new one) but drop out of recall.
        With an extractor, memories holding a fact with the same (entity, attribute) as one
        extracted from ``text`` are replaced instead; the heuristic is the fallback when
        no facts come out. An explicit ``subject`` always wins.
        """
        text = text.strip()
        if not text:
            raise ValueError("text must not be empty")
        subject = subject.strip().lower() if subject and subject.strip() else None
        stamp = (created_at or self.clock()).isoformat(timespec="seconds")
        tag_list = _clean_tags(tags)

        facts = self._extract_facts(text)
        if not supersede:
            old_ids = []
        elif subject or not facts:
            old_ids = self._find_conflicts(text, subject)
        else:
            old_ids = self._find_fact_conflicts(facts)
        cursor = self.conn.execute(
            "INSERT INTO memories (text, tags, source, subject, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (text, json.dumps(tag_list), source, subject, stamp, stamp),
        )
        new_id = int(cursor.lastrowid or 0)
        if self.use_fts:
            self.conn.execute(
                "INSERT INTO memories_fts (rowid, text, tags) VALUES (?, ?, ?)",
                (new_id, text, " ".join(tag_list)),
            )
        self.conn.executemany(
            "INSERT INTO facts (memory_id, entity, attribute, value) VALUES (?, ?, ?, ?)",
            [(new_id, f.entity, f.attribute, f.value) for f in facts],
        )
        if old_ids:
            marks = ", ".join("?" for _ in old_ids)
            self.conn.execute(
                f"UPDATE memories SET superseded_by = ?, updated_at = ? WHERE id IN ({marks})",
                (new_id, stamp, *old_ids),
            )
        self.conn.commit()
        self._store_vectors([new_id], tolerate_errors=True)
        return RememberResult(memory=self.get(new_id), superseded_ids=old_ids)

    def forget(self, memory_id: int) -> Memory:
        """Delete a memory for good.

        Memories it had superseded take its place in the chain: they become active again
        if it was active, or point at its replacement if it had been superseded itself.
        """
        memory = self.get(memory_id)
        self.conn.execute(
            "UPDATE memories SET superseded_by = ? WHERE superseded_by = ?",
            (memory.superseded_by, memory_id),
        )
        if self.use_fts:
            self.conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (memory_id,))
        self.conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self.conn.commit()
        return memory

    def _extract_facts(self, text: str) -> list[Fact]:
        """Facts from the extractor, one per (entity, attribute); [] on any failure."""
        if self.extractor is None:
            return []
        known = self._known_facts(text)
        try:
            found = self.extractor.extract(text, known)
        except Exception:
            logger.warning("Fact extraction failed; storing the memory without facts", exc_info=True)
            return []
        found = ground(text, found, known)  # drop invented facts, redo date math in code
        return list({f.key: f for f in found}.values())

    def _known_facts(self, text: str) -> list[Fact]:
        """Active facts about every entity that the text mentions."""
        lowered = text.lower()
        rows = self.conn.execute(
            "SELECT f.entity, f.attribute, f.value FROM facts f JOIN memories m ON m.id = f.memory_id"
            " WHERE m.superseded_by IS NULL ORDER BY m.id"
        )
        words = set(retrieval.tokenize(lowered))
        return [Fact(**dict(row)) for row in rows if set(retrieval.tokenize(row["entity"])) <= words]

    def _find_fact_conflicts(self, facts: list[Fact]) -> list[int]:
        """Active memories whose facts are all restated by ``facts``.

        A memory that also holds a fact the new text does not mention ("Acme: deadline Dec 2,
        interview Dec 5" followed by a deadline change) stays active, so the interview date is
        not lost.
        """
        new_keys = {f.key for f in facts}
        marks = " OR ".join("(f.entity = ? AND f.attribute = ?)" for _ in new_keys)
        rows = self.conn.execute(
            "SELECT DISTINCT m.id FROM facts f JOIN memories m ON m.id = f.memory_id"
            f" WHERE m.superseded_by IS NULL AND ({marks})",
            [part for key in new_keys for part in key],
        ).fetchall()
        candidates = [row["id"] for row in rows]
        old_keys: dict[int, set[tuple[str, str]]] = {i: set() for i in candidates}
        if candidates:
            id_marks = ", ".join("?" for _ in candidates)
            for row in self.conn.execute(
                f"SELECT memory_id, entity, attribute FROM facts WHERE memory_id IN ({id_marks})", candidates
            ):
                old_keys[row["memory_id"]].add((row["entity"], row["attribute"]))
        return sorted(i for i, keys in old_keys.items() if keys <= new_keys)

    def _find_conflicts(self, text: str, subject: str | None) -> list[int]:
        if subject:
            rows = self.conn.execute(
                "SELECT id FROM memories WHERE superseded_by IS NULL AND subject = ?", (subject,)
            )
            return [row["id"] for row in rows]
        rows = self.conn.execute("SELECT id, text FROM memories WHERE superseded_by IS NULL")
        return [row["id"] for row in rows if retrieval.same_subject(text, row["text"])]

    # -- reading ------------------------------------------------------------------

    def get(self, memory_id: int) -> Memory:
        row = self.conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if row is None:
            raise ValueError(f"No memory with id {memory_id}")
        return self._with_facts([_row_to_memory(row)])[0]

    def list_memories(
        self, tag: str | None = None, include_superseded: bool = False, limit: int = 100
    ) -> list[Memory]:
        """Newest first."""
        where, params = self._filters(tag, include_superseded)
        rows = self.conn.execute(
            f"SELECT * FROM memories m WHERE {where} ORDER BY m.created_at DESC, m.id DESC LIMIT ?",
            (*params, limit),
        )
        return self._with_facts([_row_to_memory(row) for row in rows])

    def recall(
        self,
        query: str,
        k: int = 5,
        mode: Mode | None = None,
        recency_days: float | None = None,
        tag: str | None = None,
        include_superseded: bool = False,
        now: datetime | None = None,
    ) -> list[RecallHit]:
        """Return the ``k`` best memories for ``query``.

        ``mode`` defaults to hybrid when an embedder is configured, else keyword.
        ``recency_days`` multiplies each score by exp(-age_days / recency_days).
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        if not query.strip():
            raise ValueError("query must not be empty")
        mode = mode or ("hybrid" if self.embedder else "keyword")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}; got {mode!r}")
        if mode != "keyword" and self.embedder is None:
            raise ValueError(
                f"mode {mode!r} needs an embedder, but none is configured "
                "(set JOBHUNT_EMBEDDER=ollama|sentence-transformers); use mode 'keyword'"
            )
        if recency_days is not None and recency_days <= 0:
            raise ValueError("recency_days must be positive")

        where, params = self._filters(tag, include_superseded)
        pool = max(k * CANDIDATE_FACTOR, MIN_CANDIDATES)
        keyword = self._keyword_ranking(query, where, params, pool) if mode != "embedding" else []
        embedding = self._embedding_ranking(query, where, params, pool) if mode != "keyword" else []

        if mode == "keyword":
            scores = dict(keyword)
        elif mode == "embedding":
            scores = dict(embedding)
        else:
            scores = retrieval.rrf([[i for i, _ in keyword], [i for i, _ in embedding]])

        memories = {m.id: m for m in self._fetch(list(scores))}
        if recency_days is not None:
            now = now or self.clock()
            for memory_id in scores:
                age = (now - datetime.fromisoformat(memories[memory_id].created_at)).total_seconds()
                scores[memory_id] *= retrieval.recency_weight(age / 86400, recency_days)
        return [
            RecallHit(memory=memories[memory_id], score=score)
            for memory_id, score in retrieval.top_ids(scores, k)
        ]

    # -- internals ----------------------------------------------------------------

    @staticmethod
    def _filters(tag: str | None, include_superseded: bool) -> tuple[str, list[str]]:
        clauses, params = ["1 = 1"], []
        if not include_superseded:
            clauses.append("m.superseded_by IS NULL")
        if tag:
            clauses.append("EXISTS (SELECT 1 FROM json_each(m.tags) WHERE value = ?)")
            params.append(tag.strip().lower())
        return " AND ".join(clauses), params

    def _keyword_ranking(
        self, query: str, where: str, params: list[str], limit: int
    ) -> list[tuple[int, float]]:
        if self.use_fts:
            match = retrieval.fts_match_query(query)
            if not match:
                return []
            rows = self.conn.execute(
                "SELECT m.id, -bm25(memories_fts) AS score FROM memories_fts"
                " JOIN memories m ON m.id = memories_fts.rowid"
                f" WHERE memories_fts MATCH ? AND {where} ORDER BY score DESC, m.id LIMIT ?",
                (match, *params, limit),
            )
            return [(row["id"], row["score"]) for row in rows]
        rows = self.conn.execute(f"SELECT m.id, m.text FROM memories m WHERE {where}", params)
        return retrieval.bm25_rank(query, {row["id"]: row["text"] for row in rows})[:limit]

    def _embedding_ranking(
        self, query: str, where: str, params: list[str], limit: int
    ) -> list[tuple[int, float]]:
        assert self.embedder is not None
        ids = [r["id"] for r in self.conn.execute(f"SELECT m.id FROM memories m WHERE {where}", params)]
        if not ids:
            return []
        self._store_vectors(ids)  # backfill anything written before this embedder was set up
        marks = ", ".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT memory_id, vector FROM memory_vectors WHERE embedder = ? AND memory_id IN ({marks})"
            " ORDER BY memory_id",
            (self.embedder.name, *ids),
        ).fetchall()
        if not rows:
            return []
        matrix = np.vstack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])
        query_vector = self.embedder.embed([query])[0]
        ranked = retrieval.cosine_rank(query_vector, [row["memory_id"] for row in rows], matrix)
        return ranked[:limit]

    def _store_vectors(self, ids: Sequence[int], tolerate_errors: bool = False) -> None:
        """Embed any of ``ids`` that lack a vector for the current embedder."""
        if self.embedder is None or not ids:
            return
        marks = ", ".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT id, text FROM memories WHERE id IN ({marks}) AND id NOT IN"
            " (SELECT memory_id FROM memory_vectors WHERE embedder = ?)",
            (*ids, self.embedder.name),
        ).fetchall()
        if not rows:
            return
        try:
            vectors = self.embedder.embed([row["text"] for row in rows])
        except Exception:
            # A down embedding server must not lose a memory; it is embedded on a later recall.
            if not tolerate_errors:
                raise
            logger.warning("Embedding failed; memory stored without a vector", exc_info=True)
            return
        self.conn.executemany(
            "INSERT OR REPLACE INTO memory_vectors (memory_id, embedder, vector) VALUES (?, ?, ?)",
            [
                (row["id"], self.embedder.name, np.asarray(vec, dtype=np.float32).tobytes())
                for row, vec in zip(rows, vectors, strict=True)
            ],
        )
        self.conn.commit()

    def _fetch(self, ids: list[int]) -> list[Memory]:
        if not ids:
            return []
        marks = ", ".join("?" for _ in ids)
        rows = self.conn.execute(f"SELECT * FROM memories WHERE id IN ({marks})", ids)
        return self._with_facts([_row_to_memory(row) for row in rows])

    def _with_facts(self, memories: list[Memory]) -> list[Memory]:
        if not memories:
            return memories
        by_id = {m.id: m for m in memories}
        marks = ", ".join("?" for _ in by_id)
        rows = self.conn.execute(
            f"SELECT memory_id, entity, attribute, value FROM facts WHERE memory_id IN ({marks})"
            " ORDER BY rowid",
            list(by_id),
        )
        for row in rows:
            by_id[row["memory_id"]].facts.append(
                Fact(**{k: row[k] for k in ("entity", "attribute", "value")})
            )
        return memories
