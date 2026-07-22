"""Tests for the FastAPI backend (api.py): search, recall, info, and CORS.

Runs fully offline: the lexical (TF-IDF) store is built eagerly at import time
from the vendored corpus, and the semantic retriever is only exercised if the
optional `sentence-transformers` extra happens to be installed.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api import _semantic_available, app

client = TestClient(app)


def test_info():
    r = client.get("/api/info")
    assert r.status_code == 200
    body = r.json()
    assert body["documents"] > 0
    assert body["chunks"] > 0
    assert body["semantic_available"] == _semantic_available


def test_search_lexical_finds_relevant_chunk():
    r = client.post(
        "/api/search",
        json={"query": "Which planet is closest to the Sun?", "retriever": "lexical", "k": 3},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert any(hit["doc_id"] == "mercury" for hit in body["results"])


def test_search_defaults_to_lexical():
    r = client.post("/api/search", json={"query": "rings of Saturn"})
    body = r.json()
    assert body["ok"] is True
    assert any(hit["doc_id"] == "saturn" for hit in body["results"])


@pytest.mark.skipif(_semantic_available, reason="sentence-transformers is installed in this env")
def test_search_semantic_reports_unavailable_without_extra():
    r = client.post("/api/search", json={"query": "test", "retriever": "semantic"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert "semantic" in body["error"].lower()


def test_recall_endpoint_reports_lexical():
    r = client.get("/api/recall")
    assert r.status_code == 200
    body = r.json()
    assert "lexical" in body
    assert 0.0 <= body["lexical"] <= 1.0
    assert ("semantic" in body) == _semantic_available


def test_cors_allows_default_dev_origin():
    r = client.options(
        "/api/info",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_rejects_unlisted_origin():
    r = client.options(
        "/api/info",
        headers={
            "Origin": "http://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in r.headers
