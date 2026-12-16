from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from jobhunt_mcp.db import connect
from jobhunt_mcp.embedders import FakeEmbedder
from jobhunt_mcp.jobs import JobStore
from jobhunt_mcp.memory import MemoryStore

NOW = datetime(2026, 12, 16, 9, 0, tzinfo=UTC)


class FakeClock:
    """A settable clock: ``clock()`` returns the current fake time."""

    def __init__(self, now: datetime = NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += timedelta(**delta)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def conn():
    connection = connect(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def jobs(conn, clock) -> JobStore:
    return JobStore(conn, clock)


@pytest.fixture
def memory(conn, clock) -> MemoryStore:
    """Keyword-only memory."""
    return MemoryStore(conn, None, clock)


@pytest.fixture
def memory_with_embeddings(conn, clock) -> MemoryStore:
    return MemoryStore(conn, FakeEmbedder(), clock)
