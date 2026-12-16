"""Job postings and contacts: plain CRUD over SQLite."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Literal, get_args

from pydantic import BaseModel

Status = Literal["saved", "applied", "interviewing", "offer", "rejected", "withdrawn"]
STATUSES: tuple[str, ...] = get_args(Status)
# Statuses where a deadline no longer matters.
CLOSED_STATUSES = ("offer", "rejected", "withdrawn")

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(UTC)


class Posting(BaseModel):
    id: int
    company: str
    role: str
    link: str | None = None
    location: str | None = None
    deadline: str | None = None
    status: Status = "saved"
    notes: str = ""
    created_at: str
    updated_at: str


class Contact(BaseModel):
    id: int
    name: str
    company: str | None = None
    how_met: str | None = None
    last_contact: str | None = None
    notes: str = ""
    created_at: str
    updated_at: str


def parse_date(value: str, field: str) -> str:
    """Validate an ISO date (YYYY-MM-DD) and return it normalised."""
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        raise ValueError(f"{field} must be an ISO date like 2026-01-20, got {value!r}") from None


def _require(value: str, field: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError(f"{field} must not be empty")
    return value


class JobStore:
    """Postings and contacts. Time comes from an injectable clock so tests are deterministic."""

    def __init__(self, conn: sqlite3.Connection, clock: Clock = utc_now) -> None:
        self.conn = conn
        self.clock = clock

    def _now(self) -> str:
        return self.clock().isoformat(timespec="seconds")

    # -- postings -----------------------------------------------------------------

    def add_posting(
        self,
        company: str,
        role: str,
        link: str | None = None,
        location: str | None = None,
        deadline: str | None = None,
        status: Status = "saved",
        notes: str = "",
    ) -> Posting:
        self._check_status(status)
        now = self._now()
        cursor = self.conn.execute(
            "INSERT INTO postings (company, role, link, location, deadline, status, notes,"
            " created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                _require(company, "company"),
                _require(role, "role"),
                link,
                location,
                parse_date(deadline, "deadline") if deadline else None,
                status,
                notes,
                now,
                now,
            ),
        )
        self.conn.commit()
        return self.get_posting(int(cursor.lastrowid or 0))

    def get_posting(self, posting_id: int) -> Posting:
        row = self.conn.execute("SELECT * FROM postings WHERE id = ?", (posting_id,)).fetchone()
        if row is None:
            raise ValueError(f"No posting with id {posting_id}")
        return Posting(**row)

    def update_posting(self, posting_id: int, **changes: str | None) -> Posting:
        """Update the given fields. A value of None leaves a field unchanged."""
        self.get_posting(posting_id)  # raises if missing
        allowed = {"company", "role", "link", "location", "deadline", "status", "notes"}
        fields = {k: v for k, v in changes.items() if v is not None}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unknown posting fields: {sorted(unknown)}")
        if "status" in fields:
            self._check_status(fields["status"])
        if "deadline" in fields:
            fields["deadline"] = parse_date(fields["deadline"], "deadline")
        for required in ("company", "role"):
            if required in fields:
                fields[required] = _require(fields[required], required)
        if fields:
            fields["updated_at"] = self._now()
            assignments = ", ".join(f"{name} = ?" for name in fields)
            self.conn.execute(
                f"UPDATE postings SET {assignments} WHERE id = ?",
                (*fields.values(), posting_id),
            )
            self.conn.commit()
        return self.get_posting(posting_id)

    def list_postings(self, status: str | None = None, company: str | None = None) -> list[Posting]:
        clauses, params = [], []
        if status:
            self._check_status(status)
            clauses.append("status = ?")
            params.append(status)
        if company:
            clauses.append("company LIKE ? COLLATE NOCASE")
            params.append(f"%{company}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"SELECT * FROM postings {where} ORDER BY id",
            params,
        )
        return [Posting(**row) for row in rows]

    def search_postings(self, query: str) -> list[Posting]:
        """Case-insensitive substring match over company, role, location and notes."""
        like = f"%{_require(query, 'query')}%"
        rows = self.conn.execute(
            "SELECT * FROM postings WHERE company LIKE ? OR role LIKE ? OR location LIKE ?"
            " OR notes LIKE ? ORDER BY id",
            (like, like, like, like),
        )
        return [Posting(**row) for row in rows]

    def upcoming_deadlines(self, within_days: int = 14) -> list[Posting]:
        """Open postings whose deadline falls from today through ``within_days`` days ahead."""
        today = self.clock().date()
        last = today + timedelta(days=within_days)
        placeholders = ", ".join("?" for _ in CLOSED_STATUSES)
        rows = self.conn.execute(
            "SELECT * FROM postings WHERE deadline IS NOT NULL AND deadline BETWEEN ? AND ?"
            f" AND status NOT IN ({placeholders}) ORDER BY deadline, id",
            (today.isoformat(), last.isoformat(), *CLOSED_STATUSES),
        )
        return [Posting(**row) for row in rows]

    # -- contacts -----------------------------------------------------------------

    def add_contact(
        self,
        name: str,
        company: str | None = None,
        how_met: str | None = None,
        last_contact: str | None = None,
        notes: str = "",
    ) -> Contact:
        now = self._now()
        cursor = self.conn.execute(
            "INSERT INTO contacts (name, company, how_met, last_contact, notes, created_at,"
            " updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                _require(name, "name"),
                company,
                how_met,
                parse_date(last_contact, "last_contact") if last_contact else None,
                notes,
                now,
                now,
            ),
        )
        self.conn.commit()
        return self.get_contact(int(cursor.lastrowid or 0))

    def get_contact(self, contact_id: int) -> Contact:
        row = self.conn.execute("SELECT * FROM contacts WHERE id = ?", (contact_id,)).fetchone()
        if row is None:
            raise ValueError(f"No contact with id {contact_id}")
        return Contact(**row)

    def update_contact(self, contact_id: int, **changes: str | None) -> Contact:
        """Update the given fields. A value of None leaves a field unchanged."""
        self.get_contact(contact_id)
        allowed = {"name", "company", "how_met", "last_contact", "notes"}
        fields = {k: v for k, v in changes.items() if v is not None}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unknown contact fields: {sorted(unknown)}")
        if "last_contact" in fields:
            fields["last_contact"] = parse_date(fields["last_contact"], "last_contact")
        if "name" in fields:
            fields["name"] = _require(fields["name"], "name")
        if fields:
            fields["updated_at"] = self._now()
            assignments = ", ".join(f"{name} = ?" for name in fields)
            self.conn.execute(
                f"UPDATE contacts SET {assignments} WHERE id = ?",
                (*fields.values(), contact_id),
            )
            self.conn.commit()
        return self.get_contact(contact_id)

    def list_contacts(self, company: str | None = None) -> list[Contact]:
        if company:
            rows = self.conn.execute(
                "SELECT * FROM contacts WHERE company LIKE ? COLLATE NOCASE ORDER BY id",
                (f"%{company}%",),
            )
        else:
            rows = self.conn.execute("SELECT * FROM contacts ORDER BY id")
        return [Contact(**row) for row in rows]

    @staticmethod
    def _check_status(status: str | None) -> None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}; got {status!r}")
