import math

import numpy as np
import pytest

from jobhunt_mcp import retrieval


def test_rrf_scores_match_the_formula():
    scores = retrieval.rrf([[1, 2, 3], [3, 1]], k=60)
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[2] == pytest.approx(1 / 62)
    assert scores[3] == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_rewards_agreement_between_rankers():
    # 7 is second in both lists; 1 and 2 are each first in only one.
    scores = retrieval.rrf([[1, 7, 3], [2, 7, 4]])
    assert max(scores, key=scores.__getitem__) == 7


def test_rrf_handles_empty_rankings():
    assert retrieval.rrf([[], []]) == {}
    assert retrieval.rrf([[5], []]) == {5: pytest.approx(1 / 61)}


def test_recency_weight_math():
    assert retrieval.recency_weight(0, 30) == 1.0
    assert retrieval.recency_weight(30, 30) == pytest.approx(math.exp(-1))
    assert retrieval.recency_weight(60, 30) == pytest.approx(math.exp(-2))
    assert retrieval.recency_weight(-5, 30) == 1.0  # future-dated items are not boosted
    assert retrieval.recency_weight(1000, None) == 1.0


def test_top_ids_breaks_ties_on_lower_id():
    assert retrieval.top_ids({3: 1.0, 1: 1.0, 2: 0.5}, 2) == [(1, 1.0), (3, 1.0)]


def test_cosine_rank_orders_by_similarity():
    matrix = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    ranked = retrieval.cosine_rank(np.array([0, 1], dtype=np.float32), [10, 20, 30], matrix)
    assert [i for i, _ in ranked] == [20, 30, 10]
    assert ranked[0][1] == pytest.approx(1.0)
    assert retrieval.cosine_rank(np.array([1, 0], dtype=np.float32), [], np.empty((0, 2))) == []


def test_bm25_prefers_rare_terms_and_shorter_documents():
    docs = {
        1: "acme interview on monday",
        2: "acme acme acme deadline",
        3: "globex deadline friday and many other words here",
    }
    ranked = retrieval.bm25_rank("deadline", docs)
    assert [i for i, _ in ranked] == [2, 3]  # doc 1 has no match
    assert retrieval.bm25_rank("unknownterm", docs) == []
    assert retrieval.bm25_rank("anything", {}) == []


def test_fts_match_query_quotes_tokens_and_drops_punctuation():
    assert retrieval.fts_match_query('Acme\'s "deadline"?') == '"acme" OR "s" OR "deadline"'
    assert retrieval.fts_match_query("AND OR NOT") == '"and" OR "or" OR "not"'
    assert retrieval.fts_match_query("???") == ""


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("Acme application deadline is Jan 15", "Acme deadline moved to Jan 20", True),
        ("My Acme interview is on Dec 3", "The Acme interview was rescheduled to Dec 9", True),
        ("Acme application deadline is Jan 15", "I should email Acme about my application", False),
        ("Acme Labs application deadline is Jan 15", "Globex Labs application deadline is Jan 15", False),
        ("Acme pays 120k", "Globex pays 120k", False),
    ],
)
def test_same_subject(a, b, expected):
    assert retrieval.same_subject(a, b) is expected
