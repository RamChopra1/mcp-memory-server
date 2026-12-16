import httpx
import numpy as np
import pytest

from jobhunt_mcp import embedders
from jobhunt_mcp.embedders import FakeEmbedder, OllamaEmbedder, make_embedder


def test_fake_embedder_is_deterministic_and_normalised():
    e = FakeEmbedder()
    a = e.embed(["Acme interview on Monday", "something else"])
    assert a.shape == (2, 256)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert np.array_equal(a, FakeEmbedder().embed(["Acme interview on Monday", "something else"]))


def test_fake_embedder_puts_similar_texts_closer():
    e = FakeEmbedder()
    q, close, far = e.embed(
        ["acme deadline", "Acme application deadline is Jan 15", "my laptop battery is dying"]
    )
    assert q @ close > q @ far


def test_ollama_embedder_posts_to_api_embed(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen.update(url=url, json=json)
        return httpx.Response(
            200, json={"embeddings": [[3.0, 4.0], [0.0, 2.0]]}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    out = OllamaEmbedder("nomic-embed-text", "http://localhost:11434/").embed(["a", "b"])
    assert seen["url"] == "http://localhost:11434/api/embed"
    assert seen["json"] == {"model": "nomic-embed-text", "input": ["a", "b"]}
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 1.0]], atol=1e-6)


def test_make_embedder(monkeypatch):
    assert make_embedder("none") is None
    assert isinstance(make_embedder("fake"), FakeEmbedder)
    monkeypatch.setenv("JOBHUNT_EMBEDDER", "ollama")
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "mxbai-embed-large")
    embedder = make_embedder()
    assert isinstance(embedder, OllamaEmbedder)
    assert embedder.name == "ollama:mxbai-embed-large"
    with pytest.raises(ValueError, match="Unknown embedder"):
        make_embedder("word2vec")


def test_sentence_transformers_missing_gives_clear_error(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", None)
    with pytest.raises(RuntimeError, match="sentence-transformers is not installed"):
        embedders.SentenceTransformerEmbedder()
