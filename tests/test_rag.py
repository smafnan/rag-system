"""Tests for the RAG pipeline: chunking, retrieval, the relevance gate, and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag import (
    VectorStore,
    chunk_corpus,
    chunk_document,
    evaluate,
    get_embedder,
)

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def corpus():
    return json.loads((DATA / "corpus.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def eval_set():
    return json.loads((DATA / "eval.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def store(corpus):
    chunks = chunk_corpus(corpus, chunk_size=60, overlap=15)
    return VectorStore(get_embedder("tfidf", ngram_range=(1, 2))).index(chunks)


# --- chunking -------------------------------------------------------------- #

def test_chunk_overlap_and_ids():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_document("d", "D", text, chunk_size=40, overlap=10)
    assert len(chunks) >= 2
    assert all(c.doc_id == "d" for c in chunks)
    assert chunks[0].chunk_id != chunks[1].chunk_id
    # Overlap: last 10 words of chunk 0 reappear at the start of chunk 1.
    w0 = chunks[0].text.split()
    w1 = chunks[1].text.split()
    assert w0[-10:] == w1[:10]


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_document("d", "D", "a b c", chunk_size=10, overlap=10)


def test_short_doc_single_chunk():
    chunks = chunk_document("d", "D", "only a few words here", chunk_size=60)
    assert len(chunks) == 1


# --- retrieval ------------------------------------------------------------- #

def test_retrieves_relevant_document(store):
    hits = store.search("Which planet is closest to the Sun?", top_k=3)
    assert hits
    assert hits[0].chunk.doc_id == "mercury"
    assert hits[0].score > 0


def test_scores_are_sorted_descending(store):
    hits = store.search("rings of Saturn", top_k=5)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_relevance_gate_filters_low_scores(store):
    # A query unrelated to the corpus should return nothing above a high gate.
    hits = store.search("how to bake sourdough bread", top_k=5, min_score=0.5)
    assert hits == []


def test_relevance_gate_keeps_strong_match(store):
    hits = store.search("Great Red Spot storm on Jupiter", top_k=3, min_score=0.05)
    assert any(h.chunk.doc_id == "jupiter" for h in hits)


# --- evaluation metrics ---------------------------------------------------- #

def test_metrics_in_valid_range(store, eval_set):
    res = evaluate(store, eval_set, k=3)
    for v in (res.recall_at_k, res.mrr_at_k, res.hit_at_1, res.precision_at_k):
        assert 0.0 <= v <= 1.0
    assert res.n_questions == len(eval_set)


def test_recall_is_strong_on_this_corpus(store, eval_set):
    res = evaluate(store, eval_set, k=3)
    # The bigram TF-IDF retriever should answer the large majority correctly.
    assert res.recall_at_k >= 0.8


def test_recall_monotonic_in_k(store, eval_set):
    r1 = evaluate(store, eval_set, k=1).recall_at_k
    r3 = evaluate(store, eval_set, k=3).recall_at_k
    r5 = evaluate(store, eval_set, k=5).recall_at_k
    assert r1 <= r3 <= r5  # more slots can only help recall


def test_perfect_retrieval_gives_recall_one():
    # A trivially separable corpus -> recall must be 1.0.
    docs = [
        {"id": "a", "title": "A", "text": "apples oranges bananas fruit"},
        {"id": "b", "title": "B", "text": "cars trucks engines vehicles"},
    ]
    store = VectorStore(get_embedder("tfidf")).index(chunk_corpus(docs))
    eval_set = [
        {"question": "fruit apples", "relevant": ["a"]},
        {"question": "vehicles trucks", "relevant": ["b"]},
    ]
    assert evaluate(store, eval_set, k=1).recall_at_k == 1.0


def test_failures_are_recorded():
    docs = [{"id": "a", "title": "A", "text": "completely unrelated content here"}]
    store = VectorStore(get_embedder("tfidf")).index(chunk_corpus(docs))
    res = evaluate(store, [{"question": "a", "relevant": ["nonexistent"]}], k=1)
    assert len(res.failures) == 1
    assert res.failures[0]["expected"] == ["nonexistent"]
