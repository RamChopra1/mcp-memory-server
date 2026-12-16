import math
from datetime import timedelta

import pytest

from jobhunt_mcp.memory import MemoryStore


def texts(hits):
    return [h.memory.text for h in hits]


# -- remember / list / forget ------------------------------------------------------


def test_remember_stores_metadata(memory, clock):
    result = memory.remember("Prefers remote roles", tags=["Prefs", " remote ", "prefs"], source="chat")
    m = result.memory
    assert (m.id, m.text, m.source) == (1, "Prefers remote roles", "chat")
    assert m.tags == ["prefs", "remote"]  # normalised, deduplicated, sorted
    assert m.created_at == m.updated_at == "2026-12-16T09:00:00+00:00"
    assert result.superseded_ids == []


def test_remember_rejects_empty_text(memory):
    with pytest.raises(ValueError, match="empty"):
        memory.remember("   ")


def test_list_memories_newest_first_with_tag_filter(memory, clock):
    memory.remember("first", tags=["a"])
    clock.advance(hours=1)
    memory.remember("second", tags=["b"])
    clock.advance(hours=1)
    memory.remember("third", tags=["a", "b"])
    assert [m.text for m in memory.list_memories()] == ["third", "second", "first"]
    assert [m.text for m in memory.list_memories(tag="a")] == ["third", "first"]
    assert [m.text for m in memory.list_memories(tag="A")] == ["third", "first"]
    assert memory.list_memories(tag="zzz") == []


def test_forget_deletes_memory_and_its_search_entry(memory):
    memory.remember("Acme recruiter is Priya Nair")
    memory.remember("Globex recruiter is Sam Lee")
    forgotten = memory.forget(1)
    assert forgotten.text == "Acme recruiter is Priya Nair"
    assert [m.id for m in memory.list_memories()] == [2]
    assert memory.recall("Priya") == []
    with pytest.raises(ValueError, match="No memory with id 1"):
        memory.forget(1)


def test_forget_the_update_revives_the_old_fact(memory):
    memory.remember("Acme deadline is Jan 15")
    memory.remember("Acme deadline moved to Jan 20")
    assert texts(memory.recall("acme deadline")) == ["Acme deadline moved to Jan 20"]
    memory.forget(2)
    assert texts(memory.recall("acme deadline")) == ["Acme deadline is Jan 15"]


def test_forget_a_middle_fact_keeps_the_newest_one_current(memory):
    memory.remember("Acme deadline is Jan 15", subject="acme deadline")
    memory.remember("Acme deadline is Jan 20", subject="acme deadline")
    memory.remember("Acme deadline is Jan 25", subject="acme deadline")
    memory.forget(2)
    assert texts(memory.recall("acme deadline")) == ["Acme deadline is Jan 25"]
    assert memory.get(1).superseded_by == 3


# -- conflict handling -------------------------------------------------------------


def test_new_fact_supersedes_old_one_on_the_same_subject(memory, clock):
    first = memory.remember("Acme application deadline is Jan 15").memory
    clock.advance(days=3)
    result = memory.remember("Acme deadline moved to Jan 20")
    assert result.superseded_ids == [first.id]
    assert memory.get(first.id).superseded_by == result.memory.id
    # hidden by default, kept for history
    assert texts(memory.recall("acme deadline")) == ["Acme deadline moved to Jan 20"]
    assert [m.id for m in memory.list_memories()] == [result.memory.id]
    assert [m.id for m in memory.list_memories(include_superseded=True)] == [2, 1]
    hits = memory.recall("acme deadline", include_superseded=True)
    assert {h.memory.id for h in hits} == {1, 2}


def test_unrelated_memories_are_not_superseded(memory):
    memory.remember("Acme application deadline is Jan 15")
    result = memory.remember("Globex application deadline is Jan 15")
    assert result.superseded_ids == []
    result = memory.remember("I should email Acme about my application")
    assert result.superseded_ids == []
    assert len(memory.list_memories()) == 3


def test_explicit_subject_overrides_the_heuristic(memory):
    memory.remember("Favourite city: Toronto", subject="Home City")
    result = memory.remember("Moving to Berlin in March", subject="home city")
    assert result.superseded_ids == [1]
    other = memory.remember("Moving to Berlin in March too", subject="other")
    assert other.superseded_ids == []


def test_supersede_can_be_disabled(memory):
    memory.remember("Acme application deadline is Jan 15")
    result = memory.remember("Acme deadline moved to Jan 20", supersede=False)
    assert result.superseded_ids == []
    assert len(memory.recall("acme deadline")) == 2


def test_a_chain_of_updates_keeps_only_the_latest_active(memory):
    for day in (15, 20, 25):
        memory.remember(f"Acme deadline is Jan {day}")
    assert texts(memory.recall("acme deadline")) == ["Acme deadline is Jan 25"]
    assert len(memory.list_memories(include_superseded=True)) == 3


# -- retrieval modes ---------------------------------------------------------------


@pytest.fixture
def seeded(memory_with_embeddings):
    store = memory_with_embeddings
    for text in [
        "Acme recruiter is Priya Nair",
        "Globex interview is on Dec 3",
        "Initech role pays $130k",
        "Went for a long walk to clear my head",
    ]:
        store.remember(text, tags=["job"] if "role" in text else [])
    return store


def test_keyword_mode_uses_bm25(seeded):
    hits = seeded.recall("who is the Acme recruiter", mode="keyword")
    assert hits[0].memory.text == "Acme recruiter is Priya Nair"
    assert hits[0].score > 0
    assert seeded.recall("zebra", mode="keyword") == []


def test_keyword_mode_stems_words(seeded):
    assert texts(seeded.recall("interviews", mode="keyword")) == ["Globex interview is on Dec 3"]


def test_embedding_mode_ranks_by_cosine(seeded):
    hits = seeded.recall("Globex interview date", mode="embedding", k=2)
    assert hits[0].memory.text == "Globex interview is on Dec 3"
    assert hits[0].score >= hits[1].score


def test_hybrid_mode_fuses_both_rankings(seeded):
    hybrid = seeded.recall("Acme recruiter", mode="hybrid", k=3)
    assert hybrid[0].memory.text == "Acme recruiter is Priya Nair"
    keyword = seeded.recall("Acme recruiter", mode="keyword", k=3)
    embedding = seeded.recall("Acme recruiter", mode="embedding", k=3)
    # top memory is first in both lists, so its fused score is 2 / (60 + 1)
    assert hybrid[0].score == pytest.approx(2 / 61)
    assert keyword[0].memory.id == embedding[0].memory.id == hybrid[0].memory.id


def test_default_mode_is_hybrid_with_embedder_and_keyword_without(memory, seeded):
    memory.remember("Acme recruiter is Priya Nair")
    assert memory.recall("recruiter")[0].score > 0.1  # raw BM25 score, not an RRF score
    assert seeded.recall("Acme recruiter")[0].score == pytest.approx(2 / 61)


def test_embedding_modes_need_an_embedder(memory):
    memory.remember("anything")
    for mode in ("embedding", "hybrid"):
        with pytest.raises(ValueError, match="needs an embedder"):
            memory.recall("anything", mode=mode)


def test_recall_validates_arguments(memory):
    with pytest.raises(ValueError, match="k must"):
        memory.recall("x", k=0)
    with pytest.raises(ValueError, match="query"):
        memory.recall(" ")
    with pytest.raises(ValueError, match="mode must"):
        memory.recall("x", mode="magic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="recency_days"):
        memory.recall("x", recency_days=0)


def test_recall_filters_by_tag_and_respects_k(seeded):
    assert texts(seeded.recall("role pays", tag="job", mode="keyword")) == ["Initech role pays $130k"]
    assert len(seeded.recall("is", k=2, mode="embedding")) == 2


def test_fts_free_fallback_matches_fts_ranking(conn, clock):
    store = MemoryStore(conn, None, clock)
    for text in ["Acme recruiter is Priya Nair", "Globex recruiter is Sam Lee", "walk in the park"]:
        store.remember(text)
    with_fts = texts(store.recall("Acme recruiter", mode="keyword"))
    store.use_fts = False  # as if SQLite had no FTS5
    assert texts(store.recall("Acme recruiter", mode="keyword")) == with_fts
    assert store.recall("nothing matches") == []


def test_embeddings_are_backfilled_when_an_embedder_is_added_later(conn, clock):
    from jobhunt_mcp.embedders import FakeEmbedder

    MemoryStore(conn, None, clock).remember("Acme recruiter is Priya Nair")
    store = MemoryStore(conn, FakeEmbedder(), clock)
    assert store.recall("Priya", mode="embedding")[0].memory.text == "Acme recruiter is Priya Nair"
    count = conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0]
    assert count == 1


def test_remember_survives_a_failing_embedder(conn, clock):
    class Down:
        name = "down"

        def embed(self, texts):
            raise ConnectionError("embedding server is down")

    store = MemoryStore(conn, Down(), clock)
    store.remember("still stored")
    assert [m.text for m in store.list_memories()] == ["still stored"]
    assert texts(store.recall("stored", mode="keyword")) == ["still stored"]
    with pytest.raises(ConnectionError):
        store.recall("stored", mode="embedding")


# -- recency -----------------------------------------------------------------------


def test_recency_scales_scores_by_exp_of_negative_age(memory, clock):
    memory.remember("Acme note about hiring")  # 30 days old at recall time
    clock.advance(days=30)
    base = memory.recall("acme hiring")[0].score
    weighted = memory.recall("acme hiring", recency_days=30)[0].score
    assert weighted == pytest.approx(base * math.exp(-1))


def test_recency_can_reorder_results(memory, clock):
    memory.remember("Acme hiring", subject="old")  # the better text match, but old
    clock.advance(days=90)
    memory.remember("Acme is hiring again, said the recruiter during the long call yesterday", subject="new")
    plain = texts(memory.recall("acme hiring"))
    recent = texts(memory.recall("acme hiring", recency_days=7))
    assert plain[0] == "Acme hiring"
    assert recent[0].startswith("Acme is hiring again")


def test_recency_uses_the_supplied_now(memory):
    memory.remember("Acme hiring")
    later = memory.clock() + timedelta(days=10)
    base = memory.recall("acme")[0].score
    assert memory.recall("acme", recency_days=10, now=later)[0].score == pytest.approx(base * math.exp(-1))
