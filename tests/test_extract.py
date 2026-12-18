from __future__ import annotations

import json

import httpx
import pytest

from jobhunt_bench.fake_extractor import FakeExtractor
from jobhunt_bench.fake_llm import FakeModel
from jobhunt_bench.generator import ATTRIBUTES, generate
from jobhunt_bench.runner import CONDITIONS, render_memory, run_condition
from jobhunt_mcp.db import connect
from jobhunt_mcp.embedders import FakeEmbedder
from jobhunt_mcp.extract import (
    Fact,
    NoExtractor,
    OpenAIChatExtractor,
    make_extractor,
    parse_facts,
)
from jobhunt_mcp.memory import MemoryStore


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _reply(facts) -> httpx.Response:
    content = json.dumps({"facts": facts})
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


class TableExtractor:
    """Returns canned facts per text, records what ``known`` it was given."""

    def __init__(self, table):
        self.table = table
        self.seen_known: list[list[Fact]] = []

    def extract(self, text, known):
        self.seen_known.append(known)
        return self.table.get(text, [])


def test_fact_normalises_entity_and_attribute():
    fact = Fact(entity="  Acme ", attribute="Application  Deadline", value=" Dec 9 ")
    assert (fact.entity, fact.attribute, fact.value) == ("acme", "application deadline", "Dec 9")


def test_ollama_extractor_sends_json_mode_request_and_parses_facts():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return _reply([{"entity": "Acme", "attribute": "Deadline", "value": "Dec 9"}])

    extractor = OpenAIChatExtractor("m", "http://x:1/", client=_client(handler))
    known = [Fact(entity="acme", attribute="deadline", value="Dec 2")]
    facts = extractor.extract("Acme pushed it back a week", known)
    assert facts == [Fact(entity="acme", attribute="deadline", value="Dec 9")]
    assert seen["url"] == "http://x:1/v1/chat/completions"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert "acme | deadline = Dec 2" in seen["body"]["messages"][1]["content"]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="boom"),
        httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]}),
        httpx.Response(200, json={"oops": 1}),
        httpx.Response(200, text="<html>"),
    ],
)
def test_ollama_extractor_returns_nothing_on_bad_replies(response):
    extractor = OpenAIChatExtractor(client=_client(lambda request: response))
    assert extractor.extract("anything", []) == []


def test_ollama_extractor_survives_connection_errors():
    def handler(request):
        raise httpx.ConnectError("down")

    assert OpenAIChatExtractor(client=_client(handler)).extract("x", []) == []


def test_parse_facts_skips_malformed_items():
    content = json.dumps(
        {
            "facts": [
                {"entity": "a", "attribute": "b", "value": 5},
                {"entity": "a"},
                "junk",
                {"entity": "", "attribute": "b", "value": "c"},
            ]
        }
    )
    assert parse_facts(content) == [Fact(entity="a", attribute="b", value="5")]
    assert parse_facts('{"facts": "no"}') == []


def test_make_extractor_reads_env(monkeypatch):
    monkeypatch.delenv("JOBHUNT_EXTRACTOR", raising=False)
    assert make_extractor() is None
    monkeypatch.setenv("JOBHUNT_EXTRACTOR", "ollama")
    monkeypatch.setenv("EXTRACTOR_MODEL", "qwen3")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://h:9")
    extractor = make_extractor()
    assert isinstance(extractor, OpenAIChatExtractor)
    assert (extractor.model, extractor.base_url) == ("qwen3", "http://h:9")
    with pytest.raises(ValueError):
        make_extractor("bogus")


def test_no_extractor_extracts_nothing():
    assert NoExtractor().extract("Acme deadline is Dec 9", []) == []


def acme(value, attribute="deadline"):
    return Fact(entity="acme", attribute=attribute, value=value)


def test_remember_supersedes_on_fact_key_even_with_unrelated_wording(conn, clock):
    table = {
        "Acme deadline is Dec 2": [acme("Dec 2")],
        "Quick reminder: the Acme thing slipped to Dec 9": [acme("Dec 9")],
        "Acme interview is Jan 5": [acme("Jan 5", "interview")],
    }
    store = MemoryStore(conn, None, clock, TableExtractor(table))
    first = store.remember("Acme deadline is Dec 2").memory
    other = store.remember("Acme interview is Jan 5").memory
    result = store.remember("Quick reminder: the Acme thing slipped to Dec 9")
    assert result.superseded_ids == [first.id]
    assert result.memory.facts == [acme("Dec 9")]
    assert store.get(first.id).superseded_by == result.memory.id
    assert store.get(other.id).superseded_by is None
    assert [h.memory.facts for h in store.recall("acme")] != []


def test_extractor_is_given_known_facts_for_mentioned_entities_only(conn, clock):
    table = {"Acme deadline is Dec 2": [acme("Dec 2")]}
    extractor = TableExtractor(table)
    store = MemoryStore(conn, None, clock, extractor)
    store.remember("Acme deadline is Dec 2")
    store.remember("Globex said hi")
    store.remember("Acme pushed it back")
    assert extractor.seen_known == [[], [], [acme("Dec 2")]]


def test_explicit_subject_wins_over_facts(conn, clock):
    table = {"b": [acme("Dec 9")], "a": [acme("Dec 2")]}
    store = MemoryStore(conn, None, clock, TableExtractor(table))
    a = store.remember("a", subject="topic one").memory
    b = store.remember("b", subject="topic two").memory
    assert store.get(a.id).superseded_by is None  # same fact key, different subject: subject wins
    c = store.remember("c", subject="topic one")
    assert c.superseded_ids == [a.id]
    assert store.get(b.id).superseded_by is None


def test_without_facts_the_v1_heuristic_still_applies(conn, clock):
    store = MemoryStore(conn, None, clock, TableExtractor({}))
    store.remember("Acme application deadline is Dec 2")
    result = store.remember("Update: Acme application deadline moved to Dec 9")
    assert len(result.superseded_ids) == 1


def test_supersede_false_keeps_facts_but_replaces_nothing(conn, clock):
    x, y = "Acme deadline is Dec 2", "Acme deadline is Dec 9"
    store = MemoryStore(conn, None, clock, TableExtractor({x: [acme("Dec 2")], y: [acme("Dec 9")]}))
    store.remember(x)
    result = store.remember(y, supersede=False)
    assert result.superseded_ids == [] and result.memory.facts == [acme("Dec 9")]


def test_extractor_crash_never_loses_the_memory(conn, clock):
    class Broken:
        def extract(self, text, known):
            raise RuntimeError("model exploded")

    store = MemoryStore(conn, None, clock, Broken())
    result = store.remember("Acme deadline is Dec 2")
    assert result.memory.facts == [] and store.get(result.memory.id).text == "Acme deadline is Dec 2"


def test_facts_are_deleted_with_their_memory(conn, clock):
    store = MemoryStore(conn, None, clock, TableExtractor({"x": [acme("Dec 2")]}))
    memory = store.remember("x").memory
    store.forget(memory.id)
    assert conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0


def test_facts_table_is_added_to_an_existing_v1_database(tmp_path):
    path = tmp_path / "old.db"
    conn = connect(path)
    conn.execute("DROP TABLE facts")
    conn.commit()
    conn.close()
    conn = connect(path)  # reopen: schema is re-applied
    store = MemoryStore(conn)
    assert store.remember("hello").memory.facts == []
    assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'facts_key'").fetchone()


# -- fake extractor and benchmark condition ---------------------------------------------------


def test_fake_extractor_reads_every_generator_template():
    extractor = FakeExtractor()
    for key, attribute in ATTRIBUTES.items():
        value = {"deadline": "Dec 2", "interview": "Dec 2", "recruiter": "Priya Nair", "salary": "$130k"}.get(
            key, "Berlin"
        )
        for template in (attribute.fact, attribute.update):
            if template:
                facts = extractor.extract(template.format(co="Acme", v=value), [])
                assert facts == [Fact(entity="acme", attribute=attribute.phrase, value=value)], template


def test_fake_extractor_resolves_relative_updates_from_known_facts():
    extractor = FakeExtractor()
    known = [Fact(entity="acme", attribute="application deadline", value="Dec 2")]
    assert extractor.extract("Acme pushed the application deadline back a week.", known) == [
        Fact(entity="acme", attribute="application deadline", value="Dec 9")
    ]
    assert extractor.extract("Acme moved the application deadline up two days.", known)[0].value == "Nov 30"
    assert extractor.extract("Acme gave me three more days on the deadline.", known)[0].value == "Dec 5"
    assert extractor.extract("Acme pushed the application deadline back a week.", []) == []


def test_fake_extractor_covers_every_hard_template():
    from jobhunt_bench.generator import RELATIVE_UPDATES, _amount

    extractor = FakeExtractor()
    for key, updates in RELATIVE_UPDATES.items():
        phrase = ATTRIBUTES[key].phrase
        known = [Fact(entity="acme", attribute=phrase, value="Dec 15")]
        for update in updates:
            for days in update.amounts:
                text = update.template.format(co="Acme", amt=_amount(update, days))
                facts = extractor.extract(text, known)
                expected = f"Dec {15 + update.sign * days}"
                assert facts == [Fact(entity="acme", attribute=phrase, value=expected)], text
        for template in ATTRIBUTES[key].update_variants:
            facts = extractor.extract(template.format(co="Acme", v="Dec 3"), known)
            assert facts == [Fact(entity="acme", attribute=phrase, value="Dec 3")], template


def test_fake_extractor_ignores_unknown_phrasing():
    assert FakeExtractor().extract("Had a nice coffee with a friend", []) == []


def test_render_memory_appends_facts():
    store = MemoryStore(connect(":memory:"), None, extractor=FakeExtractor())
    memory = store.remember("Acme's application deadline is Dec 9.").memory
    assert render_memory(memory) == (
        "Acme's application deadline is Dec 9. [fact: acme application deadline = Dec 9]"
    )


def test_hybrid_extract_condition_runs_and_answers_updated_questions():
    dataset = generate(4, seed=3)
    results = run_condition(
        dataset, CONDITIONS["hybrid-extract"], FakeModel(), FakeEmbedder(), FakeExtractor()
    )
    updated = [r for r in results if r.type == "updated"]
    assert updated and all(r.correct for r in updated)


class _ListExtractor:
    """Returns facts from a lookup table, for exact superseding tests."""

    def __init__(self, table: dict[str, list[Fact]]) -> None:
        self.table = table

    def extract(self, text: str, known: list[Fact]) -> list[Fact]:
        return self.table.get(text, [])


def test_partial_restatement_does_not_hide_other_facts():
    both = "Acme: deadline Dec 2, interview Dec 5."
    moved = "Acme deadline is now Dec 9."
    extractor = _ListExtractor(
        {
            both: [Fact(entity="Acme", attribute="deadline", value="Dec 2"),
                   Fact(entity="Acme", attribute="interview", value="Dec 5")],
            moved: [Fact(entity="Acme", attribute="deadline", value="Dec 9")],
        }
    )  # fmt: skip
    store = MemoryStore(connect(":memory:"), None, extractor=extractor)
    first = store.remember(both).memory
    result = store.remember(moved)
    assert result.superseded_ids == []  # the interview date would otherwise be lost
    assert store.get(first.id).superseded_by is None
