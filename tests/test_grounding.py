"""Grounding checks, built from failures seen in the first real llama3.1 extraction run."""

from __future__ import annotations

from datetime import UTC, datetime

from jobhunt_mcp.db import connect
from jobhunt_mcp.extract import Fact
from jobhunt_mcp.grounding import ground, relative_shift
from jobhunt_mcp.memory import MemoryStore


def f(entity, attribute, value):
    return Fact(entity=entity, attribute=attribute, value=value)


def test_invented_facts_for_a_note_with_no_facts_are_dropped():
    text = "Need to research Orbitpath before the next step."
    invented = [
        f("orbitpath", "recruiter", "Mei Tanaka"),
        f("orbitpath", "salary", "130k"),
        f("orbitpath", "application deadline", "two days earlier than May 29"),
        f("orbitpath", "location", "Denver"),
    ]
    assert ground(text, invented, known=[], year=2026) == []


def test_stated_facts_are_kept_in_any_date_spelling():
    facts = [f("acme", "application deadline", "Dec 9"), f("acme", "salary", "$130k")]
    text = "Acme's application deadline is December 9th and it pays $130k."
    assert ground(text, facts, [], year=2026) == facts


def test_fact_about_an_entity_the_note_does_not_name_is_dropped():
    text = "My recruiter at Terraly is Aisha Kowalski."
    assert ground(text, [f("fluxpath", "recruiter", "Aisha Kowalski")], [], year=2026) == []


def test_relative_change_is_computed_in_code_not_by_the_model():
    known = [f("fluxly", "interview date", "Jun 11")]
    wrong_math = [f("fluxly", "interview date", "Jun 5")]
    text = "The Fluxly interview got moved up four days."
    assert ground(text, wrong_math, known, year=2026) == [f("fluxly", "interview date", "Jun 7")]


def test_relative_change_keeps_the_known_attribute_wording():
    known = [f("acme", "application deadline", "Nov 28")]
    text = "Acme pushed the application deadline back a week."
    assert ground(text, [f("acme", "deadline", "later")], known, year=2026) == [
        f("acme", "application deadline", "Dec 5")
    ]


def test_relative_shift_directions():
    assert relative_shift("pushed back a week") == 7
    assert relative_shift("got pushed out by ten days") == 10
    assert relative_shift("gave me three more days on the deadline") == 3
    assert relative_shift("wants to see me two days sooner than planned") == -2
    assert relative_shift("now closes a week earlier") == -7
    assert relative_shift("moved to Dec 9") is None


class Canned:
    def __init__(self, table):
        self.table = table

    def extract(self, text, known):
        return self.table.get(text, [])


def test_invented_facts_no_longer_hide_the_real_note():
    real = "The Orbitpath role pays $145k."
    filler = "Need to research Orbitpath before the next step."
    table = {real: [f("orbitpath", "salary", "$145k")], filler: [f("orbitpath", "salary", "$130k")]}
    clock = lambda: datetime(2026, 12, 15, tzinfo=UTC)  # noqa: E731
    store = MemoryStore(connect(":memory:"), None, clock, Canned(table))
    kept = store.remember(real).memory
    result = store.remember(filler)
    assert result.superseded_ids == [] and result.memory.facts == []
    assert store.get(kept.id).superseded_by is None
