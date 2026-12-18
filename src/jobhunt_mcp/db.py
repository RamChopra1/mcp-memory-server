"""SQLite connection and schema. One file holds postings, contacts and memories."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = "~/.jobhunt-mcp/jobhunt.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS postings (
    id          INTEGER PRIMARY KEY,
    company     TEXT NOT NULL,
    role        TEXT NOT NULL,
    link        TEXT,
    location    TEXT,
    deadline    TEXT,            -- ISO date
    status      TEXT NOT NULL DEFAULT 'saved',
    notes       TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS contacts (
    id           INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    company      TEXT,
    how_met      TEXT,
    last_contact TEXT,           -- ISO date
    notes        TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id            INTEGER PRIMARY KEY,
    text          TEXT NOT NULL,
    tags          TEXT NOT NULL DEFAULT '[]',   -- JSON list
    source        TEXT NOT NULL DEFAULT 'user',
    subject       TEXT,                         -- optional explicit conflict key
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    superseded_by INTEGER REFERENCES memories(id)
);

-- float32 vectors, one per (memory, embedder) so switching embedders never mixes spaces
CREATE TABLE IF NOT EXISTS memory_vectors (
    memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    embedder  TEXT NOT NULL,
    vector    BLOB NOT NULL,
    PRIMARY KEY (memory_id, embedder)
);

-- (entity, attribute, value) triples an extractor pulled out of a memory; the supersede key
CREATE TABLE IF NOT EXISTS facts (
    memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    entity    TEXT NOT NULL,
    attribute TEXT NOT NULL,
    value     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS facts_key ON facts (entity, attribute);
CREATE INDEX IF NOT EXISTS facts_memory ON facts (memory_id);

-- the user's resume (posting_id NULL) and versions tailored to one posting
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY,
    posting_id  INTEGER REFERENCES postings(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL,   -- 'resume' or 'cover_letter'
    text        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_descriptions (
    posting_id  INTEGER PRIMARY KEY REFERENCES postings(id) ON DELETE CASCADE,
    text        TEXT NOT NULL,
    source      TEXT NOT NULL,   -- 'greenhouse', 'lever', 'ashby' or 'user'
    updated_at  TEXT NOT NULL
);
"""

FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(text, tags, tokenize = "porter unicode61");
"""


def fts5_available(conn: sqlite3.Connection) -> bool:
    """True if this SQLite build was compiled with FTS5."""
    options = {row[0] for row in conn.execute("PRAGMA compile_options")}
    return "ENABLE_FTS5" in options


def connect(path: str | os.PathLike[str] = ":memory:") -> sqlite3.Connection:
    """Open (and create if needed) the database. ``:memory:`` gives a throwaway one."""
    if str(path) != ":memory:":
        resolved = Path(path).expanduser()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        path = resolved
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    if fts5_available(conn):
        conn.executescript(FTS_SCHEMA)
    conn.commit()
    return conn


def has_fts(conn: sqlite3.Connection) -> bool:
    """True if the FTS table exists (FTS5 available and schema created)."""
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'memories_fts'").fetchone()
    return row is not None
