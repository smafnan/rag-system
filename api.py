"""FastAPI backend for the RAG Search web UI.

Lets you search the knowledge base and flip between the lexical (TF-IDF) and
semantic retrievers to see the difference live, plus a recall comparison from the
labelled eval set. Serves the built React frontend.

Run:  uvicorn api:app --reload  →  http://localhost:8000
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag import VectorStore, chunk_corpus, evaluate, get_embedder

ROOT = Path(__file__).resolve().parent

# Allowed origins for the web UI, comma-separated via ALLOWED_ORIGINS. Defaults
# to the Vite dev server and the FastAPI-served build, so local dev works with
# no env set.
_DEFAULT_ORIGINS = "http://localhost:5173,http://localhost:8000"
_allowed_origins = [
    o.strip()
    for o in os.environ.get("ALLOWED_ORIGINS", _DEFAULT_ORIGINS).split(",")
    if o.strip()
]

app = FastAPI(title="RAG Search API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=_allowed_origins, allow_methods=["*"],
                   allow_headers=["*"])

_corpus = json.loads((ROOT / "data" / "corpus.json").read_text(encoding="utf-8"))
_eval = json.loads((ROOT / "data" / "eval.json").read_text(encoding="utf-8"))
_chunks = chunk_corpus(_corpus)

# Build the lexical store eagerly; the semantic one lazily (it downloads a model).
_stores: dict[str, VectorStore] = {
    "lexical": VectorStore(get_embedder("tfidf", ngram_range=(1, 2))).index(_chunks),
}
_semantic_available = True
try:
    import sentence_transformers  # noqa: F401
except Exception:
    _semantic_available = False


def _get_store(name: str) -> VectorStore | None:
    if name == "semantic":
        if not _semantic_available:
            return None
        if "semantic" not in _stores:
            _stores["semantic"] = VectorStore(
                get_embedder("sentence-transformer")).index(_chunks)
        return _stores["semantic"]
    return _stores["lexical"]


class SearchRequest(BaseModel):
    query: str
    retriever: str = "lexical"
    k: int = 5
    min_score: float = 0.05


@app.get("/api/info")
def info():
    return {"documents": len(_corpus), "chunks": len(_chunks),
            "semantic_available": _semantic_available}


@app.post("/api/search")
def search(req: SearchRequest):
    store = _get_store(req.retriever)
    if store is None:
        return {"ok": False,
                "error": "Semantic retriever needs the 'semantic' extra "
                         "(pip install -e \".[semantic]\")."}
    hits = store.search(req.query, top_k=req.k, min_score=req.min_score)
    return {"ok": True, "results": [
        {"doc_id": h.chunk.doc_id, "title": h.chunk.title,
         "text": h.chunk.text, "score": round(h.score, 3)} for h in hits]}


@app.get("/api/recall")
def recall():
    """Recall@3 of each retriever on the labelled eval set — the headline story."""
    out = {}
    for name in (["lexical"] + (["semantic"] if _semantic_available else [])):
        out[name] = round(evaluate(_get_store(name), _eval, k=3).recall_at_k, 3)
    return out


_dist = ROOT / "web" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=str(_dist), html=True), name="web")
