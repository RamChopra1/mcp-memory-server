"""The user's resume, job descriptions, and documents tailored to one posting.

The server does not write resumes itself: the client's model does, using the base resume and the
job description this module hands it. What the server adds is storage, files on disk, and a check
that the tailored text claims nothing the base resume does not (numbers, tools, names). A small
model asked to "match the job" will happily add the job's skills to the resume; that check is the
same idea as grounding extracted facts in ``grounding.py``.
"""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .jobs import Clock, Posting, utc_now

Kind = Literal["resume", "cover_letter"]
DEFAULT_FILES_DIR = "~/.jobhunt-mcp/applications"

# Capitalised words that are normal sentence words, not claims.
_COMMON = {
    "i", "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "my", "our", "we", "as", "is", "am", "be", "dear", "hiring", "manager", "team", "sincerely",
    "thank", "thanks", "regards", "best", "summary", "experience", "education", "skills",
    "projects", "work", "about", "me", "contact", "objective", "profile", "certifications",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "january", "february", "march", "april", "june", "july", "august", "september", "october",
    "november", "december", "present", "current", "remote",
}  # fmt: skip


class Document(BaseModel):
    id: int
    posting_id: int | None
    kind: Kind
    text: str
    created_at: str


class JobDescription(BaseModel):
    posting_id: int
    text: str
    source: str


def read_resume_file(path: str) -> str:
    """Text of a resume file: .pdf, .md or .txt."""
    file = Path(path).expanduser()
    if not file.is_file():
        raise ValueError(f"No file at {file}")
    if file.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        text = "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    elif file.suffix.lower() in {".md", ".txt", ".markdown"}:
        text = file.read_text(encoding="utf-8")
    else:
        raise ValueError(f"Use a .pdf, .md or .txt resume (got {file.suffix or 'no extension'})")
    if not text.strip():
        raise ValueError(f"No text found in {file.name}; if it is a scanned PDF, paste the text instead")
    return text.strip()


def _claims(text: str) -> set[str]:
    """Numbers and names in ``text``: tokens with a digit, and capitalised words that do not start
    a line or sentence (where any word is capitalised)."""
    found: set[str] = set()
    for line in text.splitlines():
        for sentence in re.split(r"(?<=[.!?:;])\s+", line):
            words = re.findall(r"[\w$%+#.]*\w[%+#]*|\$[\d.,]+[kKmM]?", sentence.lstrip("-*•# \t"))
            for i, word in enumerate(words):
                word = word.strip(".")
                has_digit = any(ch.isdigit() for ch in word)
                is_name = i > 0 and any(ch.isupper() for ch in word) and word.lower() not in _COMMON
                if has_digit or is_name:
                    found.add(word.lower())
    return found


def unsupported_claims(base: str, tailored: str) -> list[str]:
    """Numbers and names in ``tailored`` that appear nowhere in ``base``, sorted."""
    base_words = set(re.findall(r"[\w$%+#.]+", base.lower())) | {w.strip(".") for w in base.lower().split()}
    base_lower = base.lower()
    return sorted(c for c in _claims(tailored) if c not in base_words and c not in base_lower)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "x"


class ResumeStore:
    def __init__(
        self,
        conn: sqlite3.Connection,
        clock: Clock = utc_now,
        files_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.conn = conn
        self.clock = clock
        self.files_dir = Path(
            files_dir or os.environ.get("JOBHUNT_FILES_DIR", DEFAULT_FILES_DIR)
        ).expanduser()

    def _now(self) -> str:
        return self.clock().isoformat(timespec="seconds")

    def _add(self, posting_id: int | None, kind: Kind, text: str) -> Document:
        if not text.strip():
            raise ValueError("text is empty")
        now = self._now()
        cursor = self.conn.execute(
            "INSERT INTO documents (posting_id, kind, text, created_at) VALUES (?, ?, ?, ?)",
            (posting_id, kind, text.strip(), now),
        )
        self.conn.commit()
        return Document(
            id=cursor.lastrowid, posting_id=posting_id, kind=kind, text=text.strip(), created_at=now
        )

    def save_base(self, text: str) -> Document:
        return self._add(None, "resume", text)

    def base(self) -> Document | None:
        row = self.conn.execute(
            "SELECT * FROM documents WHERE posting_id IS NULL AND kind = 'resume' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return Document(**row) if row else None

    def latest(self, posting_id: int, kind: Kind) -> Document | None:
        row = self.conn.execute(
            "SELECT * FROM documents WHERE posting_id = ? AND kind = ? ORDER BY id DESC LIMIT 1",
            (posting_id, kind),
        ).fetchone()
        return Document(**row) if row else None

    def save_for_posting(self, posting: Posting, kind: Kind, text: str) -> tuple[Document, Path]:
        """Store a tailored document and write it to ``files_dir`` as markdown."""
        document = self._add(posting.id, kind, text)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        name = f"{posting.id}-{_slug(posting.company)}-{_slug(posting.role)}-{kind.replace('_', '-')}.md"
        path = self.files_dir / name
        path.write_text(document.text + "\n", encoding="utf-8")
        return document, path

    def set_description(self, posting_id: int, text: str, source: str) -> JobDescription:
        if not text.strip():
            raise ValueError("text is empty")
        self.conn.execute(
            "INSERT INTO job_descriptions (posting_id, text, source, updated_at) VALUES (?, ?, ?, ?)"
            " ON CONFLICT (posting_id) DO UPDATE SET text = excluded.text, source = excluded.source,"
            " updated_at = excluded.updated_at",
            (posting_id, text.strip(), source, self._now()),
        )
        self.conn.commit()
        return JobDescription(posting_id=posting_id, text=text.strip(), source=source)

    def description(self, posting_id: int) -> JobDescription | None:
        row = self.conn.execute(
            "SELECT posting_id, text, source FROM job_descriptions WHERE posting_id = ?", (posting_id,)
        ).fetchone()
        return JobDescription(**row) if row else None
