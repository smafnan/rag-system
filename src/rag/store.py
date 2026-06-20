"""An in-memory vector store + retriever.

Small enough to be exact (brute-force cosine over all chunks) — which is the
right choice for a corpus this size and keeps the retrieval logic transparent.
The same interface (``add``, ``search``) is what a production vector DB exposes;
swapping in FAISS/Chroma later would not change the calling code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chunking import Chunk


@dataclass
class Retrieved:
    """A search hit: the chunk plus its similarity score."""
    chunk: Chunk
    score: float


class VectorStore:
    """Holds chunk vectors and answers nearest-neighbour queries."""

    def __init__(self, embedder) -> None:
        self.embedder = embedder
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None  # (n_chunks, dim), L2-normalised

    def index(self, chunks: list[Chunk]) -> "VectorStore":
        """Fit the embedder on the chunk texts and store their vectors."""
        texts = [c.text for c in chunks]
        self.embedder.fit(texts)
        self._chunks = list(chunks)
        self._matrix = self.embedder.embed(texts)
        return self

    def search(
        self, query: str, top_k: int = 5, min_score: float = 0.0
    ) -> list[Retrieved]:
        """Return the top-k chunks by cosine similarity, above ``min_score``.

        ``min_score`` is the **relevance gate**: hits below it are dropped, so a
        query with no good match returns nothing rather than a misleading
        best-of-bad result.
        """
        if self._matrix is None:
            raise RuntimeError("Call index before search.")
        q = self.embedder.embed([query])[0]          # normalised query vector
        scores = self._matrix @ q                    # cosine sim (dot of unit vecs)
        order = np.argsort(scores)[::-1][:top_k]
        hits = [
            Retrieved(chunk=self._chunks[i], score=float(scores[i]))
            for i in order
            if scores[i] >= min_score
        ]
        return hits

    def __len__(self) -> int:
        return len(self._chunks)
